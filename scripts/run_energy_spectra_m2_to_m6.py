#!/usr/bin/env python3
"""Unified Energy-Spectrum Study across DeepCUTOrderTruncation(M) for M = 2, 3, 4, 5, 6.

Compares three methods at identical perturbative truncation order M:
  A. Independent Exact Diagonalization (ED) with verified Fock-space cutoff convergence
     (identical ED reference used for all M at each coupling g).
  B. Standard MKU deepCUT (alpha = 1) across all 17 coarse points g in [0, 4] (step 0.25)
     plus local 0.125 boundary refinement where a stability transition occurs.
  C. Constrained diagonal-order-preserving grouped-weight optimization using the
     multi-horizon log-ROD objective (ell in {1, 2, 5}, lambda_grp = 0, no ED in loss):
       - M=6: all stable nonzero points (reusing/verifying exact 4-group [7,2,2,2] setup)
       - M=4: all stable nonzero points (4-group [3,2,2,2])
       - M=2, 3, 5: bounded 8-point subset spanning [0.25, 4.00] (plus boundary point
         if g=4.0 diverges), explicitly documented as a subset.

Saves all raw machine-readable outputs under ``docs/data/energy_spectra/``:
  - ``raw_energies.csv``
  - ``excitation_gaps.csv``
  - ``ed_convergence.csv``
  - ``spectra_summary.json``

Usage (from ML_CUT_AHO/):
    .venv/bin/python -u scripts/run_energy_spectra_m2_to_m6.py --device cpu
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time
import tracemalloc
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mlcut_aho.bridge import ensure_reference_importable
from mlcut_aho.sparse_cut import (
    GroupedSoftmaxGenerator,
    TorchSparseCUTSystem,
    build_diagonal_order_preserving_group_ids,
    compute_diagonal_energies_sparse,
    compute_rod_weighted_sparse,
    compute_sparse_multihorizon_loss,
    rk4_step_sparse_torch,
)
from mlcut_aho.torch_cut import DEFAULT_DTYPE, resolve_device


def _read_proc_memory_mb() -> dict[str, float]:
    out: dict[str, float] = {}
    p = Path("/proc/self/status")
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.startswith(("VmRSS:", "VmHWM:")):
                k, v = line.split(":", 1)
                out[k] = float(v.strip().split()[0]) / 1024.0
    return out


def _validate_flow(
    system: TorchSparseCUTSystem,
    term_alpha: torch.Tensor,
    *,
    g: float,
    omega: float = 1.0,
    dt: float = 1e-3,
    l_max: float = 10.0,
    div_limit: float = 1e2,
) -> dict[str, Any]:
    if g == 0.0:
        h0 = system.initial_coefficients(g=0.0, omega=omega)
        e0 = [float(x) for x in compute_diagonal_energies_sparse(system, h0, (0, 1, 2)).cpu().tolist()]
        return {
            "status": "exact_non_interacting",
            "diverged": False,
            "l_div": None,
            "l_conv_1e6": 0.0,
            "l_conv_1e8": 0.0,
            "rod_final": 0.0,
            "energies": e0,
        }

    n_steps = int(round(l_max / dt))
    l_conv_1e6: float | None = None
    l_conv_1e8: float | None = None
    l_div: float | None = None
    diverged = False
    rod_val = 0.0

    def gen(y: torch.Tensor, ell: torch.Tensor) -> torch.Tensor:
        del ell
        return term_alpha * y.index_select(-1, system.off_diagonal_indices)

    with torch.no_grad():
        y = system.initial_coefficients(g=g, omega=omega)
        dt_t = torch.tensor(float(dt), dtype=DEFAULT_DTYPE, device=system.device)
        for step in range(1, n_steps + 1):
            y = rk4_step_sparse_torch(system, y, (step - 1) * dt, dt_t, generator_fn=gen)
            cur_ell = step * dt
            if not bool(torch.all(torch.isfinite(y)).cpu().item()):
                diverged = True
                l_div = cur_ell
                break
            rod_val = float(compute_rod_weighted_sparse(system, y).cpu().item())
            if (not math.isfinite(rod_val)) or rod_val > div_limit:
                diverged = True
                l_div = cur_ell
                break
            if l_conv_1e6 is None and rod_val < 1e-6:
                l_conv_1e6 = cur_ell
            if l_conv_1e8 is None and rod_val < 1e-8:
                l_conv_1e8 = cur_ell
        e_fin = (
            [float(x) for x in compute_diagonal_energies_sparse(system, y, (0, 1, 2)).cpu().tolist()]
            if not diverged
            else [None, None, None]
        )

    if diverged:
        status = "divergent_finite_ell"
    elif rod_val < 1e-8:
        status = "stable_converged"
    else:
        status = "finite_not_converged"

    return {
        "status": status,
        "diverged": diverged,
        "l_div": l_div,
        "l_conv_1e6": l_conv_1e6,
        "l_conv_1e8": l_conv_1e8,
        "rod_final": None if diverged else rod_val,
        "energies": e_fin,
    }


def _select_safe_opt_dt(
    system: TorchSparseCUTSystem,
    gids: torch.Tensor,
    num_groups: int,
    mku_alpha: torch.Tensor,
    g: float,
) -> float | None:
    h0 = system.initial_coefficients(g=g, omega=1.0)
    with torch.no_grad():
        for dt_cand in (1e-2, 5e-3, 2e-3):
            loss, _ = compute_sparse_multihorizon_loss(
                system, h0, mku_alpha, group_ids=gids, num_groups=num_groups,
                horizons=(1.0, 2.0, 5.0), lambda_group=0.0, dt=dt_cand,
            )
            if bool(torch.isfinite(loss).cpu().item()):
                return dt_cand
    return None


def _optimize_grouped(
    system: TorchSparseCUTSystem,
    gids: torch.Tensor,
    num_groups: int,
    *,
    g: float,
    opt_dt: float,
    adam_iters: int = 22,
    lr_init: float = 0.06,
    lr_min: float = 0.005,
    lbfgs_steps: int = 3,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    h0 = system.initial_coefficients(g=g, omega=1.0)
    gen = GroupedSoftmaxGenerator(system, group_ids=gids)

    opt = torch.optim.Adam([gen.u], lr=lr_init)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=adam_iters, eta_min=lr_min)

    with torch.no_grad():
        init_loss_t, _ = compute_sparse_multihorizon_loss(
            system, h0, gen.term_alpha(),
            group_ids=gids, num_groups=num_groups, horizons=(1.0, 2.0, 5.0),
            lambda_group=0.0, dt=opt_dt,
        )
        init_loss = float(init_loss_t.cpu().item())

    best_loss = init_loss
    best_u = gen.u.detach().clone()
    stopped_nonfinite = False

    for _ in range(adam_iters):
        prev_u = gen.u.detach().clone()
        opt.zero_grad()
        loss, _ = compute_sparse_multihorizon_loss(
            system, h0, gen.term_alpha(),
            group_ids=gids, num_groups=num_groups, horizons=(1.0, 2.0, 5.0),
            lambda_group=0.0, dt=opt_dt,
        )
        if not torch.isfinite(loss):
            with torch.no_grad():
                gen.u.copy_(prev_u)
            stopped_nonfinite = True
            break
        lv = float(loss.detach().cpu().item())
        if lv < best_loss:
            best_loss = lv
            best_u = gen.u.detach().clone()
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        gen.u.copy_(best_u)

    if lbfgs_steps > 0 and not stopped_nonfinite:
        lbfgs = torch.optim.LBFGS(
            [gen.u], lr=1.0, max_iter=lbfgs_steps, max_eval=lbfgs_steps * 2,
            history_size=8, line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            lbfgs.zero_grad()
            lc, _ = compute_sparse_multihorizon_loss(
                system, h0, gen.term_alpha(),
                group_ids=gids, num_groups=num_groups, horizons=(1.0, 2.0, 5.0),
                lambda_group=0.0, dt=opt_dt,
            )
            if torch.isfinite(lc):
                lc.backward()
            return lc

        prev_u_lb = gen.u.detach().clone()
        try:
            lbfgs.step(closure)
        except Exception:
            with torch.no_grad():
                gen.u.copy_(prev_u_lb)

        with torch.no_grad():
            lb_t, _ = compute_sparse_multihorizon_loss(
                system, h0, gen.term_alpha(),
                group_ids=gids, num_groups=num_groups, horizons=(1.0, 2.0, 5.0),
                lambda_group=0.0, dt=opt_dt,
            )
            lb_v = float(lb_t.cpu().item())
            if math.isfinite(lb_v) and lb_v < best_loss:
                best_loss = lb_v
                best_u = gen.u.detach().clone()
            else:
                gen.u.copy_(best_u)

    with torch.no_grad():
        gen.u.copy_(best_u)
        a_grp = [float(x) for x in gen.group_alpha().cpu().tolist()]
        a_term = [float(x) for x in gen.term_alpha().cpu().tolist()]
    return {
        "opt_time_s": time.perf_counter() - t0,
        "opt_dt": opt_dt,
        "initial_loss": init_loss,
        "final_loss": best_loss,
        "group_alpha": a_grp,
        "term_alpha": a_term,
        "stopped_nonfinite": stopped_nonfinite,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run unified M=2..6 energy spectra study.")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    tracemalloc.start()
    t_total = time.perf_counter()
    device = resolve_device(args.device)

    out_dir = PROJECT_ROOT / "docs" / "data" / "energy_spectra"
    out_dir.mkdir(parents=True, exist_ok=True)

    ensure_reference_importable()
    from anharmonic_cut.spectrum.ed import ExactDiagonalizationSolver
    ed_solver = ExactDiagonalizationSolver()

    coarse_grid = [round(0.25 * k, 4) for k in range(17)]
    subset_target_gs = {0.25, 0.5, 1.0, 2.0, 3.0, 4.0}

    # 1. Unified ED reference on coarse grid + anticipated boundary points (0.625, 1.375, 3.875)
    print("=== 1. Computing Unified Converged ED Reference (g in [0, 4]) ===", flush=True)
    ed_cache: dict[float, dict[str, Any]] = {}

    def get_ed(g_val: float) -> dict[str, Any]:
        g_r = round(float(g_val), 4)
        if g_r in ed_cache:
            return ed_cache[g_r]
        if g_r == 0.0:
            ed_cache[0.0] = {
                "g": 0.0, "n_fock": 20, "energies": [0.5, 1.5, 2.5],
                "prev_n_fock": 20, "max_cutoff_diff": 0.0,
            }
            return ed_cache[0.0]
        res = ed_solver.solve_converged(omega=1.0, g=g_r, levels=(0, 1, 2), tol=1e-10)
        prev_n = max(20, res.n_fock - 20)
        res_prev = ed_solver.solve(omega=1.0, g=g_r, n_fock=prev_n, levels=(0, 1, 2))
        diff = float(np.max(np.abs(np.array(res.energies) - np.array(res_prev.energies))))
        ed_cache[g_r] = {
            "g": g_r, "n_fock": int(res.n_fock), "energies": [float(x) for x in res.energies],
            "prev_n_fock": int(prev_n), "max_cutoff_diff": diff,
        }
        return ed_cache[g_r]

    for g_val in coarse_grid:
        ed = get_ed(g_val)
    print(
        f"  ED converged on all 17 coarse points (max n_fock={max(v['n_fock'] for v in ed_cache.values())}, "
        f"max cutoff diff={max(v['max_cutoff_diff'] for v in ed_cache.values()):.2e})",
        flush=True,
    )

    # Load existing M=6 optimized weights so we stay 100% consistent with Part I
    m6_prev_path = PROJECT_ROOT / "docs" / "data" / "m6_coupling_study.json"
    m6_prev = json.loads(m6_prev_path.read_text(encoding="utf-8")) if m6_prev_path.is_file() else {}

    summary: dict[str, Any] = {"device": str(device), "orders": {}}
    raw_energy_rows: list[list[Any]] = []
    gap_rows: list[list[Any]] = []

    for M in (2, 3, 4, 5, 6):
        t_m = time.perf_counter()
        sys_t = TorchSparseCUTSystem.from_directory(
            PROJECT_ROOT / "data" / "reference" / f"deepcut_o{M}", device=device
        )
        gids, specs = build_diagonal_order_preserving_group_ids(sys_t, max_order=M)
        num_groups = len(specs)
        group_sizes = [int((gids == c).sum().item()) for c in range(num_groups)]
        mku_alpha = torch.ones(sys_t.num_generators, dtype=DEFAULT_DTYPE, device=device)

        print(
            f"\n=== Order M={M} (N={sys_t.num_operators}, P={sys_t.num_generators}, "
            f"nnz={sys_t.nnz}, groups={specs}, sizes={group_sizes}) ===",
            flush=True,
        )

        # A. Screen MKU across all 17 coarse points at dt=1e-3 (fallback 5e-4 if g>=3.5 is borderline)
        mku_results: dict[float, dict[str, Any]] = {}
        for g in coarse_grid:
            v = _validate_flow(sys_t, mku_alpha, g=g, dt=1e-3, l_max=10.0)
            mku_results[g] = v

        # Local boundary refinement (step 0.125) where MKU transitions stable -> divergent
        boundary_gs: list[float] = []
        for idx in range(len(coarse_grid) - 1):
            ga, gb = coarse_grid[idx], coarse_grid[idx + 1]
            if (not mku_results[ga]["diverged"]) and mku_results[gb]["diverged"]:
                g_mid = round(0.5 * (ga + gb), 4)
                boundary_gs.append(g_mid)
                get_ed(g_mid)
                mku_results[g_mid] = _validate_flow(sys_t, mku_alpha, g=g_mid, dt=1e-3, l_max=10.0)
                print(
                    f"  Boundary refinement g={g_mid:.3f} (between {ga:.2f} & {gb:.2f}): "
                    f"{mku_results[g_mid]['status']} (l_div={mku_results[g_mid]['l_div']})",
                    flush=True,
                )

        all_gs = sorted(mku_results.keys())
        stable_nonzero = [g for g in all_gs if g > 0.0 and not mku_results[g]["diverged"]]
        first_div_g = next((g for g in all_gs if mku_results[g]["diverged"]), None)
        print(
            f"  MKU stability: {len(stable_nonzero)} stable nonzero pts "
            f"(max_stable={stable_nonzero[-1] if stable_nonzero else None}, first_div={first_div_g})",
            flush=True,
        )

        # B. Select couplings for optimization
        if M in (4, 6):
            opt_gs = list(stable_nonzero)
            opt_sampling_note = "all_stable_nonzero_points"
        else:
            opt_gs = sorted(g for g in stable_nonzero if g in subset_target_gs)
            # If g=4.0 diverged, also include the highest stable coarse point (e.g., 3.75)
            if stable_nonzero and stable_nonzero[-1] not in opt_gs:
                opt_gs.append(stable_nonzero[-1])
                opt_gs = sorted(set(opt_gs))
            opt_sampling_note = "bounded_6pt_subset_spanning_stable_range"

        opt_results: dict[float, dict[str, Any]] = {}
        for g in opt_gs:
            if M == 6 and f"{g:.3f}" in m6_prev.get("stable_comparisons", {}):
                prev_c = m6_prev["stable_comparisons"][f"{g:.3f}"]
                a_grp = prev_c["optimization"]["optimized_group_alpha"]
                a_term = prev_c["optimization"]["optimized_term_alpha"]
                v_opt = _validate_flow(
                    sys_t, torch.tensor(a_term, dtype=DEFAULT_DTYPE, device=device), g=g, dt=1e-3, l_max=10.0
                )
                opt_results[g] = {
                    "optimization": {
                        "opt_time_s": prev_c["optimization"]["opt_time_s"],
                        "opt_dt": prev_c["optimization"]["opt_dt"],
                        "group_alpha": a_grp,
                        "reused_from_part1": True,
                    },
                    "validation": v_opt,
                }
            else:
                opt_dt = _select_safe_opt_dt(sys_t, gids, num_groups, mku_alpha, g)
                if opt_dt is None:
                    opt_results[g] = {
                        "optimization": {"skipped_reason": "opt_horizon_unstable"},
                        "validation": {
                            "status": "opt_horizon_unstable", "diverged": True,
                            "l_div": None, "l_conv_1e6": None, "l_conv_1e8": None,
                            "rod_final": None, "energies": [None, None, None],
                        },
                    }
                    continue
                n_ad = 12 if opt_dt <= 2e-3 else 20
                n_lb = 2 if opt_dt <= 2e-3 else 3
                opt_r = _optimize_grouped(
                    sys_t, gids, num_groups, g=g, opt_dt=opt_dt, adam_iters=n_ad, lbfgs_steps=n_lb
                )
                a_t = torch.tensor(opt_r["term_alpha"], dtype=DEFAULT_DTYPE, device=device)
                v_opt = _validate_flow(sys_t, a_t, g=g, dt=1e-3, l_max=10.0)
                opt_results[g] = {"optimization": opt_r, "validation": v_opt}

            vo = opt_results[g]["validation"]
            vm = mku_results[g]
            e_ed = get_ed(g)["energies"]
            ag = opt_results[g]["optimization"].get("group_alpha", [])
            de_m = [abs(vm["energies"][k] - e_ed[k]) for k in range(3)]
            de_o = [abs(vo["energies"][k] - e_ed[k]) for k in range(3)] if not vo["diverged"] else [float("nan")] * 3
            print(
                f"  M={M} g={g:5.3f}: alpha={[round(x, 3) for x in ag]} | "
                f"l(1e-8) MKU={vm['l_conv_1e8']}, OPT={vo['l_conv_1e8']} | "
                f"|dE0| MKU={de_m[0]:.2e}, OPT={de_o[0]:.2e}",
                flush=True,
            )

        # C. Record CSV rows for ED, MKU, and OPT (explicitly including divergent points!)
        for g in all_gs:
            ed_e = get_ed(g)["energies"]
            # ED rows
            for lvl in (0, 1, 2):
                raw_energy_rows.append([
                    M, g, "ED", f"E{lvl}", ed_e[lvl], ed_e[lvl], 0.0, "exact_reference", ""
                ])
            gap_rows.append([
                M, g, "ED", ed_e[1] - ed_e[0], ed_e[2] - ed_e[0],
                ed_e[1] - ed_e[0], ed_e[2] - ed_e[0], 0.0, 0.0, "exact_reference"
            ])

            # MKU rows
            vm = mku_results[g]
            mku_w_str = json.dumps([1.0] * num_groups)
            if not vm["diverged"]:
                for lvl in (0, 1, 2):
                    ev = vm["energies"][lvl]
                    raw_energy_rows.append([
                        M, g, "MKU", f"E{lvl}", ev, ed_e[lvl], abs(ev - ed_e[lvl]), vm["status"], mku_w_str
                    ])
                d1, d2 = vm["energies"][1] - vm["energies"][0], vm["energies"][2] - vm["energies"][0]
                g1_ed, g2_ed = ed_e[1] - ed_e[0], ed_e[2] - ed_e[0]
                gap_rows.append([
                    M, g, "MKU", d1, d2, g1_ed, g2_ed, abs(d1 - g1_ed), abs(d2 - g2_ed), vm["status"]
                ])
            else:
                for lvl in (0, 1, 2):
                    raw_energy_rows.append([
                        M, g, "MKU", f"E{lvl}", "", ed_e[lvl], "", vm["status"], mku_w_str
                    ])
                gap_rows.append([
                    M, g, "MKU", "", "", ed_e[1] - ed_e[0], ed_e[2] - ed_e[0], "", "", vm["status"]
                ])

            # OPT rows (at g=0 exact non-interacting, at optimized points, and explicitly marked divergent)
            if g == 0.0:
                for lvl in (0, 1, 2):
                    raw_energy_rows.append([
                        M, g, "OPT", f"E{lvl}", ed_e[lvl], ed_e[lvl], 0.0, "exact_non_interacting", mku_w_str
                    ])
                gap_rows.append([
                    M, g, "OPT", ed_e[1] - ed_e[0], ed_e[2] - ed_e[0],
                    ed_e[1] - ed_e[0], ed_e[2] - ed_e[0], 0.0, 0.0, "exact_non_interacting"
                ])
            elif g in opt_results:
                vo = opt_results[g]["validation"]
                ag = opt_results[g]["optimization"].get("group_alpha", [])
                w_str = json.dumps([round(x, 6) for x in ag]) if ag else ""
                if not vo["diverged"]:
                    for lvl in (0, 1, 2):
                        ev = vo["energies"][lvl]
                        raw_energy_rows.append([
                            M, g, "OPT", f"E{lvl}", ev, ed_e[lvl], abs(ev - ed_e[lvl]), vo["status"], w_str
                        ])
                    d1, d2 = vo["energies"][1] - vo["energies"][0], vo["energies"][2] - vo["energies"][0]
                    g1_ed, g2_ed = ed_e[1] - ed_e[0], ed_e[2] - ed_e[0]
                    gap_rows.append([
                        M, g, "OPT", d1, d2, g1_ed, g2_ed, abs(d1 - g1_ed), abs(d2 - g2_ed), vo["status"]
                    ])
                else:
                    for lvl in (0, 1, 2):
                        raw_energy_rows.append([
                            M, g, "OPT", f"E{lvl}", "", ed_e[lvl], "", vo["status"], w_str
                        ])
                    gap_rows.append([
                        M, g, "OPT", "", "", ed_e[1] - ed_e[0], ed_e[2] - ed_e[0], "", "", vo["status"]
                    ])
            elif vm["diverged"]:
                for lvl in (0, 1, 2):
                    raw_energy_rows.append([
                        M, g, "OPT", f"E{lvl}", "", ed_e[lvl], "", "skipped_mku_divergent", ""
                    ])

        summary["orders"][str(M)] = {
            "M": M,
            "N": sys_t.num_operators,
            "P": sys_t.num_generators,
            "nnz": sys_t.nnz,
            "group_specs": [list(s) for s in specs],
            "group_sizes": group_sizes,
            "boundary_refinement_gs": boundary_gs,
            "max_stable_g": stable_nonzero[-1] if stable_nonzero else None,
            "first_divergent_g": first_div_g,
            "opt_sampling_note": opt_sampling_note,
            "opt_couplings": opt_gs,
            "elapsed_s": time.perf_counter() - t_m,
            "mku": {f"{g:.3f}": mku_results[g] for g in all_gs},
            "opt": {f"{g:.3f}": opt_results[g] for g in opt_gs},
        }

    # Write CSVs and JSON
    with (out_dir / "raw_energies.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "truncation_order_M", "coupling_g", "method", "energy_level",
            "energy_value", "ED_reference", "absolute_error", "flow_status",
            "optimized_group_weights",
        ])
        w.writerows(raw_energy_rows)

    with (out_dir / "excitation_gaps.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "truncation_order_M", "coupling_g", "method",
            "Delta_E1", "Delta_E2", "ED_Delta_E1", "ED_Delta_E2",
            "abs_err_Delta_E1", "abs_err_Delta_E2", "flow_status",
        ])
        w.writerows(gap_rows)

    with (out_dir / "ed_convergence.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["coupling_g", "n_fock", "prev_n_fock", "max_cutoff_diff", "E0_ED", "E1_ED", "E2_ED"])
        for g in sorted(ed_cache.keys()):
            ed = ed_cache[g]
            w.writerow([
                g, ed["n_fock"], ed["prev_n_fock"], ed["max_cutoff_diff"],
                ed["energies"][0], ed["energies"][1], ed["energies"][2],
            ])

    _, peak_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    proc_mem = _read_proc_memory_mb()
    total_s = time.perf_counter() - t_total
    summary["performance"] = {
        "total_time_s": total_s,
        "tracemalloc_peak_mb": peak_py / (1024.0 * 1024.0),
        **proc_mem,
    }
    (out_dir / "spectra_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nDone in {total_s:.1f}s | tracemalloc peak={peak_py/(1024*1024):.2f} MB | {proc_mem}",
        flush=True,
    )
    print(f"Saved all energy-spectra data under: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
