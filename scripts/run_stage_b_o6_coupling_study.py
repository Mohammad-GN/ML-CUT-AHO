#!/usr/bin/env python3
"""Part I: Final M=6 coupling-dependence, stability screening, and weight-transfer study.

Preserves all earlier M=4 and M=6 scripts/results untouched. Writes all new raw
machine-readable outputs to ``docs/data/``:
  - ``docs/data/m6_coupling_study.json``       (full structured results + trajectories)
  - ``docs/data/m6_stability_grid.csv``        (all 17 coarse + local boundary points)
  - ``docs/data/m6_stable_comparison.csv``     (MKU vs direct OPT vs transferred alpha*(0.5))
  - ``docs/data/plot_trajectories.json``       (dense ROD(l), per-group(l), and g=1.0 div curves
                                                for both M=4 and M=6, used by figure generator)

Usage (from ML_CUT_AHO/):
    .venv/bin/python -u scripts/run_stage_b_o6_coupling_study.py --device cpu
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
from typing import Any, Sequence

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
    build_omin_group_ids,
    compute_diagonal_energies_sparse,
    compute_per_group_residuals_sparse,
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


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _integrate_and_measure(
    system: TorchSparseCUTSystem,
    term_alpha: torch.Tensor,
    gids: torch.Tensor,
    *,
    num_groups: int,
    g: float,
    omega: float = 1.0,
    dt: float = 1e-3,
    l_max: float = 10.0,
    div_limit: float = 1e2,
    sample_stride: int = 50,
) -> dict[str, Any]:
    n_steps = int(round(l_max / dt))
    ckpt_ells = (0.0, 1.0, 2.0, 5.0, 10.0)
    ckpt_steps = {int(round(e / dt)): e for e in ckpt_ells}
    grp_steps = {int(round(e / dt)): e for e in (1.0, 2.0, 5.0, 10.0)}

    def gen(y: torch.Tensor, ell: torch.Tensor) -> torch.Tensor:
        del ell
        return term_alpha * y.index_select(-1, system.off_diagonal_indices)

    rod_ckpts: dict[str, float] = {}
    per_group_ckpts: dict[str, list[float]] = {}
    sample_ell: list[float] = []
    sample_rod: list[float] = []
    sample_per_group: list[list[float]] = []

    l_conv_1e6: float | None = None
    l_conv_1e8: float | None = None
    l_div: float | None = None
    max_abs_h_seen = 0.0
    finite = True
    diverged = False

    with torch.no_grad():
        y = system.initial_coefficients(g=g, omega=omega)
        dt_t = torch.tensor(float(dt), dtype=DEFAULT_DTYPE, device=system.device)
        rod0 = float(compute_rod_weighted_sparse(system, y).cpu().item())
        rod_ckpts["0.0"] = rod0
        max_abs_h_seen = max(max_abs_h_seen, float(torch.max(torch.abs(y)).cpu().item()))
        pg0 = [
            float(x)
            for x in compute_per_group_residuals_sparse(
                system, y, group_ids=gids, num_groups=num_groups
            ).cpu().tolist()
        ]
        sample_ell.append(0.0)
        sample_rod.append(rod0)
        sample_per_group.append(pg0)

        for step in range(1, n_steps + 1):
            y = rk4_step_sparse_torch(system, y, (step - 1) * dt, dt_t, generator_fn=gen)
            cur_ell = step * dt
            if not bool(torch.all(torch.isfinite(y)).cpu().item()):
                finite = False
                diverged = True
                l_div = cur_ell
                break
            mh = float(torch.max(torch.abs(y)).cpu().item())
            if mh > max_abs_h_seen:
                max_abs_h_seen = mh
            rod_val = float(compute_rod_weighted_sparse(system, y).cpu().item())
            if (not math.isfinite(rod_val)) or rod_val > div_limit:
                diverged = True
                l_div = cur_ell
                break
            if l_conv_1e6 is None and rod_val < 1e-6:
                l_conv_1e6 = cur_ell
            if l_conv_1e8 is None and rod_val < 1e-8:
                l_conv_1e8 = cur_ell
            if step in ckpt_steps:
                rod_ckpts[str(ckpt_steps[step])] = rod_val
            if step in grp_steps:
                per_group_ckpts[str(grp_steps[step])] = [
                    float(x)
                    for x in compute_per_group_residuals_sparse(
                        system, y, group_ids=gids, num_groups=num_groups
                    ).cpu().tolist()
                ]
            if sample_stride > 0 and (step % sample_stride == 0 or step == n_steps):
                sample_ell.append(cur_ell)
                sample_rod.append(rod_val)
                sample_per_group.append(
                    [
                        float(x)
                        for x in compute_per_group_residuals_sparse(
                            system, y, group_ids=gids, num_groups=num_groups
                        ).cpu().tolist()
                    ]
                )

        e_fin = [
            float(x) for x in compute_diagonal_energies_sparse(system, y, (0, 1, 2)).cpu().tolist()
        ]

    if diverged:
        status = "divergent_finite_ell"
    elif g == 0.0 or (rod_ckpts.get("10.0", 1.0) < 1e-8):
        status = "stable_converged"
    else:
        status = "finite_not_converged"

    return {
        "dt": dt,
        "l_max": l_max,
        "status": status,
        "finite": finite,
        "diverged": diverged,
        "l_div": l_div,
        "max_abs_h_seen": max_abs_h_seen,
        "rod_checkpoints": rod_ckpts,
        "per_group_checkpoints": per_group_ckpts,
        "l_conv_1e6": l_conv_1e6,
        "l_conv_1e8": l_conv_1e8,
        "final_energies": e_fin,
        "sample_ell": sample_ell,
        "sample_rod": sample_rod,
        "sample_per_group": sample_per_group,
    }


def _optimize_m6_4group(
    system: TorchSparseCUTSystem,
    gids: torch.Tensor,
    *,
    g: float,
    initial_u: Sequence[float] | None = None,
    horizons: tuple[float, ...] = (1.0, 2.0, 5.0),
    opt_dt: float = 1e-2,
    adam_iters: int = 30,
    lr_init: float = 0.06,
    lr_min: float = 0.005,
    lbfgs_steps: int = 4,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    h0 = system.initial_coefficients(g=g, omega=1.0)
    gen = GroupedSoftmaxGenerator(system, group_ids=gids, initial_u=initial_u)

    opt = torch.optim.Adam([gen.u], lr=lr_init)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=adam_iters, eta_min=lr_min)

    with torch.no_grad():
        init_loss_t, _ = compute_sparse_multihorizon_loss(
            system, h0, gen.term_alpha(),
            group_ids=gids, num_groups=4, horizons=horizons,
            lambda_group=0.0, dt=opt_dt,
        )
        init_loss = float(init_loss_t.cpu().item())

    best_loss = init_loss
    best_u = gen.u.detach().clone()
    adam_history: list[float] = [init_loss]
    stopped_nonfinite = False

    for _ in range(1, adam_iters + 1):
        prev_u = gen.u.detach().clone()
        opt.zero_grad()
        loss, _ = compute_sparse_multihorizon_loss(
            system, h0, gen.term_alpha(),
            group_ids=gids, num_groups=4, horizons=horizons,
            lambda_group=0.0, dt=opt_dt,
        )
        if not torch.isfinite(loss):
            with torch.no_grad():
                gen.u.copy_(prev_u)
            stopped_nonfinite = True
            break
        lv = float(loss.detach().cpu().item())
        adam_history.append(lv)
        if lv < best_loss:
            best_loss = lv
            best_u = gen.u.detach().clone()
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        gen.u.copy_(best_u)
    adam_best_loss = best_loss
    adam_last_5_range = float(max(adam_history[-5:]) - min(adam_history[-5:]))

    if lbfgs_steps > 0 and not stopped_nonfinite:
        lbfgs = torch.optim.LBFGS(
            [gen.u],
            lr=1.0,
            max_iter=lbfgs_steps,
            max_eval=lbfgs_steps * 2,
            history_size=10,
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            lbfgs.zero_grad()
            loss_c, _ = compute_sparse_multihorizon_loss(
                system, h0, gen.term_alpha(),
                group_ids=gids, num_groups=4, horizons=horizons,
                lambda_group=0.0, dt=opt_dt,
            )
            if torch.isfinite(loss_c):
                loss_c.backward()
            return loss_c

        prev_u_lb = gen.u.detach().clone()
        try:
            lbfgs.step(closure)
        except Exception:
            with torch.no_grad():
                gen.u.copy_(prev_u_lb)

        with torch.no_grad():
            lb_loss_t, _ = compute_sparse_multihorizon_loss(
                system, h0, gen.term_alpha(),
                group_ids=gids, num_groups=4, horizons=horizons,
                lambda_group=0.0, dt=opt_dt,
            )
            lb_loss = float(lb_loss_t.cpu().item())
            if math.isfinite(lb_loss) and lb_loss < best_loss:
                best_loss = lb_loss
                best_u = gen.u.detach().clone()
            else:
                gen.u.copy_(best_u)

    with torch.no_grad():
        gen.u.copy_(best_u)
        alpha_c = [float(x) for x in gen.group_alpha().cpu().tolist()]
        alpha_p = gen.term_alpha().detach()
        u_fin = [float(x) for x in gen.u.cpu().tolist()]
    opt_time = time.perf_counter() - t0

    return {
        "opt_time_s": opt_time,
        "opt_dt": opt_dt,
        "initial_u": [0.0, 0.0, 0.0] if initial_u is None else [float(x) for x in initial_u],
        "final_u": u_fin,
        "optimized_group_alpha": alpha_c,
        "optimized_term_alpha": [float(x) for x in alpha_p.cpu().tolist()],
        "term_weighted_mean_alpha": float(torch.mean(alpha_p).cpu().item()),
        "initial_loss": init_loss,
        "adam_best_loss": adam_best_loss,
        "final_loss": best_loss,
        "adam_last_5_loss_range": adam_last_5_range,
        "stopped_nonfinite": stopped_nonfinite,
    }


def _record_g1_div_curves(
    sys_m6: TorchSparseCUTSystem,
    mku_alpha_p: torch.Tensor,
) -> dict[str, Any]:
    """Record dense ROD(l) and max|h(l)| curves at g=1.0 for dt in {2e-3, 1e-3, 5e-4, 2.5e-4}."""
    curves: dict[str, Any] = {}
    for dt_d in (2e-3, 1e-3, 5e-4, 2.5e-4):
        n_st = int(round(0.25 / dt_d))
        ells: list[float] = [0.0]
        rods: list[float] = []
        maxh: list[float] = []
        l_div_1e2: float | None = None
        l_div_1e6: float | None = None
        with torch.no_grad():
            y = sys_m6.initial_coefficients(g=1.0, omega=1.0)
            rods.append(float(compute_rod_weighted_sparse(sys_m6, y).cpu().item()))
            maxh.append(float(torch.max(torch.abs(y)).cpu().item()))
            dt_t = torch.tensor(dt_d, dtype=DEFAULT_DTYPE, device=sys_m6.device)
            for s in range(1, n_st + 1):
                y = rk4_step_sparse_torch(
                    sys_m6, y, (s - 1) * dt_d, dt_t,
                    generator_fn=lambda st, l: mku_alpha_p * st.index_select(-1, sys_m6.off_diagonal_indices),
                )
                cur_ell = s * dt_d
                if not bool(torch.all(torch.isfinite(y)).cpu().item()):
                    if l_div_1e2 is None:
                        l_div_1e2 = cur_ell
                    if l_div_1e6 is None:
                        l_div_1e6 = cur_ell
                    break
                rv = float(compute_rod_weighted_sparse(sys_m6, y).cpu().item())
                mh = float(torch.max(torch.abs(y)).cpu().item())
                ells.append(cur_ell)
                rods.append(rv)
                maxh.append(mh)
                if l_div_1e2 is None and rv > 1e2:
                    l_div_1e2 = cur_ell
                if l_div_1e6 is None and rv > 1e6:
                    l_div_1e6 = cur_ell
                if rv > 1e7:
                    break
        curves[str(dt_d)] = {
            "dt": dt_d,
            "l_div_1e2": l_div_1e2,
            "l_div_1e6": l_div_1e6,
            "ell": ells,
            "rod": rods,
            "max_abs_h": maxh,
        }
    return curves


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Part I M=6 coupling-dependence study.")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    tracemalloc.start()
    t_total = time.perf_counter()

    device = resolve_device(args.device)
    data_dir = PROJECT_ROOT / "docs" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    sys_m6 = TorchSparseCUTSystem.from_directory(
        PROJECT_ROOT / "data" / "reference" / "deepcut_o6", device=device
    )
    gids_m6, group_specs_m6 = build_diagonal_order_preserving_group_ids(sys_m6, max_order=6)
    mku_m6 = torch.ones(sys_m6.num_generators, dtype=DEFAULT_DTYPE, device=device)

    sys_m4 = TorchSparseCUTSystem.from_directory(
        PROJECT_ROOT / "data" / "reference" / "deepcut_o4", device=device
    )
    gids_m4, _ = build_omin_group_ids(sys_m4)
    mku_m4 = torch.ones(sys_m4.num_generators, dtype=DEFAULT_DTYPE, device=device)

    ensure_reference_importable()
    from anharmonic_cut.spectrum.ed import ExactDiagonalizationSolver

    ed_solver = ExactDiagonalizationSolver()

    # 1. Coarse 17-point MKU stability screening on g in [0, 4] step 0.25
    coarse_grid = [round(0.25 * k, 4) for k in range(17)]
    print("=== 1. M=6 Standard MKU Stability Screening (17 Coarse Points, g in [0, 4]) ===", flush=True)
    screening: dict[str, dict[str, Any]] = {}
    for g in coarse_grid:
        if g == 0.0:
            h0 = sys_m6.initial_coefficients(g=0.0, omega=1.0)
            e0 = [float(x) for x in compute_diagonal_energies_sparse(sys_m6, h0, (0, 1, 2)).cpu().tolist()]
            screening["0.000"] = {
                "g": 0.0,
                "grid_type": "coarse",
                "status": "exact_non_interacting",
                "diverged": False,
                "l_div": None,
                "l_conv_1e6": 0.0,
                "l_conv_1e8": 0.0,
                "rod_0": 0.0,
                "rod_1": 0.0,
                "rod_5": 0.0,
                "rod_10": 0.0,
                "max_abs_h_seen": float(torch.max(torch.abs(h0)).cpu().item()),
                "final_energies": e0,
            }
            print(f"  g=0.000 [coarse]: exact_non_interacting | E={e0}", flush=True)
            continue

        res = _integrate_and_measure(
            sys_m6, mku_m6, gids_m6, num_groups=4, g=g, dt=1e-3, l_max=10.0, div_limit=1e2, sample_stride=200
        )
        key = f"{g:.3f}"
        screening[key] = {
            "g": g,
            "grid_type": "coarse",
            "status": res["status"],
            "diverged": res["diverged"],
            "l_div": res["l_div"],
            "l_conv_1e6": res["l_conv_1e6"],
            "l_conv_1e8": res["l_conv_1e8"],
            "rod_0": res["rod_checkpoints"].get("0.0"),
            "rod_1": res["rod_checkpoints"].get("1.0"),
            "rod_5": res["rod_checkpoints"].get("5.0"),
            "rod_10": res["rod_checkpoints"].get("10.0"),
            "max_abs_h_seen": res["max_abs_h_seen"],
            "final_energies": res["final_energies"],
        }
        print(
            f"  g={g:5.3f} [coarse]: {res['status']:22s} | l_div={res['l_div']} | "
            f"l(1e-6)={res['l_conv_1e6']} | l(1e-8)={res['l_conv_1e8']}",
            flush=True,
        )

    # 2. Local boundary refinement (step 0.125 ONLY around transition)
    boundary_points: list[float] = []
    for idx in range(len(coarse_grid) - 1):
        g_a, g_b = coarse_grid[idx], coarse_grid[idx + 1]
        st_a = screening[f"{g_a:.3f}"]["diverged"]
        st_b = screening[f"{g_b:.3f}"]["diverged"]
        if (not st_a) and st_b:
            g_mid = round(0.5 * (g_a + g_b), 4)
            boundary_points.append(g_mid)
            print(f"\n=== 2. Local Boundary Refinement at g={g_mid:.3f} (between {g_a:.2f} and {g_b:.2f}) ===", flush=True)
            res_mid = _integrate_and_measure(
                sys_m6, mku_m6, gids_m6, num_groups=4, g=g_mid, dt=1e-3, l_max=10.0, div_limit=1e2, sample_stride=200
            )
            screening[f"{g_mid:.3f}"] = {
                "g": g_mid,
                "grid_type": "boundary_refinement",
                "status": res_mid["status"],
                "diverged": res_mid["diverged"],
                "l_div": res_mid["l_div"],
                "l_conv_1e6": res_mid["l_conv_1e6"],
                "l_conv_1e8": res_mid["l_conv_1e8"],
                "rod_0": res_mid["rod_checkpoints"].get("0.0"),
                "rod_1": res_mid["rod_checkpoints"].get("1.0"),
                "rod_5": res_mid["rod_checkpoints"].get("5.0"),
                "rod_10": res_mid["rod_checkpoints"].get("10.0"),
                "max_abs_h_seen": res_mid["max_abs_h_seen"],
                "final_energies": res_mid["final_energies"],
            }
            print(
                f"  g={g_mid:5.3f} [refine]: {res_mid['status']:22s} | l_div={res_mid['l_div']} | "
                f"l(1e-6)={res_mid['l_conv_1e6']} | l(1e-8)={res_mid['l_conv_1e8']}",
                flush=True,
            )

    # Identify all stable nonzero couplings for direct optimization & transfer
    stable_nonzero = sorted(
        row["g"]
        for row in screening.values()
        if row["g"] > 0.0 and (not row["diverged"]) and row["rod_5"] is not None
    )
    print(f"\nStable nonzero couplings for optimization & transfer: {stable_nonzero}", flush=True)

    # 3. Direct 4-group multi-horizon optimization at every stable nonzero coupling
    print("\n=== 3. Direct 4-Group Multi-Horizon Optimization at Stable Couplings ===", flush=True)
    opt_results: dict[str, dict[str, Any]] = {}
    ed_refs: dict[str, dict[str, Any]] = {}

    for g in stable_nonzero:
        key = f"{g:.3f}"
        # ED convergence check
        ed_res = ed_solver.solve_converged(omega=1.0, g=g, levels=(0, 1, 2), tol=1e-10)
        ed_prev = ed_solver.solve(omega=1.0, g=g, n_fock=max(20, ed_res.n_fock - 20), levels=(0, 1, 2))
        ed_conv_diff = float(np.max(np.abs(np.array(ed_res.energies) - np.array(ed_prev.energies))))
        ed_refs[key] = {
            "g": g,
            "n_fock": ed_res.n_fock,
            "energies": [float(x) for x in ed_res.energies],
            "cutoff_convergence_max_diff": ed_conv_diff,
        }

        # Check safe opt_dt (1e-2, fallback 5e-3 if non-finite)
        opt_dt = 1e-2
        with torch.no_grad():
            h0 = sys_m6.initial_coefficients(g=g, omega=1.0)
            chk, _ = compute_sparse_multihorizon_loss(
                sys_m6, h0, mku_m6, group_ids=gids_m6, num_groups=4,
                horizons=(1.0, 2.0, 5.0), lambda_group=0.0, dt=opt_dt,
            )
            if not torch.isfinite(chk):
                opt_dt = 5e-3

        opt_r = _optimize_m6_4group(sys_m6, gids_m6, g=g, opt_dt=opt_dt)
        opt_results[key] = opt_r
        print(
            f"  g={g:5.3f} ({opt_r['opt_time_s']:.1f}s, dt_opt={opt_dt}): loss {opt_r['initial_loss']:.4f} -> "
            f"{opt_r['final_loss']:.4f} | alpha={[round(x, 4) for x in opt_r['optimized_group_alpha']]} | "
            f"ED n_fock={ed_res.n_fock} (conv={ed_conv_diff:.2e})",
            flush=True,
        )

    # 4. Weight transfer + full ell=10 validation for MKU, direct OPT, and transferred alpha*(0.50)
    print("\n=== 4. Full Validation: MKU vs Direct OPT vs Transferred alpha*(0.50) ===", flush=True)
    alpha_ref_050 = torch.tensor(
        opt_results["0.500"]["optimized_term_alpha"], dtype=DEFAULT_DTYPE, device=device
    )
    comparisons: dict[str, dict[str, Any]] = {}
    m6_dense_trajs: dict[str, dict[str, Any]] = {}

    for g in stable_nonzero:
        key = f"{g:.3f}"
        e_ed = np.array(ed_refs[key]["energies"], dtype=np.float64)
        alpha_direct = torch.tensor(
            opt_results[key]["optimized_term_alpha"], dtype=DEFAULT_DTYPE, device=device
        )

        v_mku = _integrate_and_measure(
            sys_m6, mku_m6, gids_m6, num_groups=4, g=g, dt=1e-3, l_max=10.0, sample_stride=50
        )
        v_dir = _integrate_and_measure(
            sys_m6, alpha_direct, gids_m6, num_groups=4, g=g, dt=1e-3, l_max=10.0, sample_stride=50
        )
        v_trn = _integrate_and_measure(
            sys_m6, alpha_ref_050, gids_m6, num_groups=4, g=g, dt=1e-3, l_max=10.0, sample_stride=50
        )
        for v in (v_mku, v_dir, v_trn):
            v["abs_energy_errors_vs_ed"] = [
                float(x) for x in np.abs(np.array(v["final_energies"]) - e_ed)
            ]

        # Save dense trajectories separately to keep main summary JSON clean
        m6_dense_trajs[key] = {
            "mku": {"ell": v_mku.pop("sample_ell"), "rod": v_mku.pop("sample_rod"), "per_group": v_mku.pop("sample_per_group")},
            "direct_opt": {"ell": v_dir.pop("sample_ell"), "rod": v_dir.pop("sample_rod"), "per_group": v_dir.pop("sample_per_group")},
            "transferred_050": {"ell": v_trn.pop("sample_ell"), "rod": v_trn.pop("sample_rod"), "per_group": v_trn.pop("sample_per_group")},
        }

        comparisons[key] = {
            "g": g,
            "ed": ed_refs[key],
            "optimization": opt_results[key],
            "mku": v_mku,
            "direct_opt": v_dir,
            "transferred_050": v_trn,
        }
        print(
            f"  g={g:5.3f}: l(1e-8) MKU={v_mku['l_conv_1e8']}, DIR={v_dir['l_conv_1e8']}, TRN={v_trn['l_conv_1e8']} | "
            f"|dE0| MKU={v_mku['abs_energy_errors_vs_ed'][0]:.2e}, DIR={v_dir['abs_energy_errors_vs_ed'][0]:.2e}, "
            f"TRN={v_trn['abs_energy_errors_vs_ed'][0]:.2e}",
            flush=True,
        )

    # 5. Simple linear interpolation check (if >= 3 stable nonzero couplings)
    interp_check: dict[str, Any] = {"performed": False}
    if len(stable_nonzero) >= 3:
        g_lo, g_mid, g_hi = stable_nonzero[0], stable_nonzero[1], stable_nonzero[2]
        w_hi = (g_mid - g_lo) / (g_hi - g_lo)
        a_lo = np.array(opt_results[f"{g_lo:.3f}"]["optimized_group_alpha"])
        a_hi = np.array(opt_results[f"{g_hi:.3f}"]["optimized_group_alpha"])
        a_lin = (1.0 - w_hi) * a_lo + w_hi * a_hi
        # Exact term-weighted mean-1 preservation: linear combo of mean-1 vectors is already mean-1!
        term_lin = np.array([a_lin[0]] * 7 + [a_lin[1]] * 2 + [a_lin[2]] * 2 + [a_lin[3]] * 2)
        v_lin = _integrate_and_measure(
            sys_m6,
            torch.tensor(term_lin, dtype=DEFAULT_DTYPE, device=device),
            gids_m6,
            num_groups=4,
            g=g_mid,
            dt=1e-3,
            l_max=10.0,
            sample_stride=0,
        )
        v_lin.pop("sample_ell"); v_lin.pop("sample_rod"); v_lin.pop("sample_per_group")
        e_ed_mid = np.array(ed_refs[f"{g_mid:.3f}"]["energies"], dtype=np.float64)
        v_lin["abs_energy_errors_vs_ed"] = [
            float(x) for x in np.abs(np.array(v_lin["final_energies"]) - e_ed_mid)
        ]
        a_dir_mid = np.array(opt_results[f"{g_mid:.3f}"]["optimized_group_alpha"])
        interp_check = {
            "performed": True,
            "g_lo": g_lo,
            "g_target": g_mid,
            "g_hi": g_hi,
            "interpolated_group_alpha": [float(x) for x in a_lin],
            "direct_group_alpha": [float(x) for x in a_dir_mid],
            "max_abs_alpha_diff": float(np.max(np.abs(a_lin - a_dir_mid))),
            "validation": v_lin,
        }
        print(
            f"\n=== 5. Linear Interpolation Check at g={g_mid:.3f} (from {g_lo:.3f} & {g_hi:.3f}) ===\n"
            f"  max|d_alpha|={interp_check['max_abs_alpha_diff']:.4e} | "
            f"l(1e-8) INTERP={v_lin['l_conv_1e8']} vs DIR={comparisons[f'{g_mid:.3f}']['direct_opt']['l_conv_1e8']}",
            flush=True,
        )

    # 6. Representative alt-init check & step-size halving check at g=0.50
    print("\n=== 6. Representative Robustness Checks at g=0.50 ===", flush=True)
    alt_u0 = [0.20, -0.15, 0.10]
    alt_opt_05 = _optimize_m6_4group(sys_m6, gids_m6, g=0.5, initial_u=alt_u0, opt_dt=1e-2)
    alt_alpha_diff = float(
        np.max(
            np.abs(
                np.array(alt_opt_05["optimized_group_alpha"])
                - np.array(opt_results["0.500"]["optimized_group_alpha"])
            )
        )
    )
    val_05_5e4 = _integrate_and_measure(
        sys_m6, alpha_ref_050, gids_m6, num_groups=4, g=0.5, dt=5e-4, l_max=10.0, sample_stride=0
    )
    val_05_5e4.pop("sample_ell"); val_05_5e4.pop("sample_rod"); val_05_5e4.pop("sample_per_group")
    v_05_1e3 = comparisons["0.500"]["direct_opt"]
    max_de_step_05 = float(
        np.max(np.abs(np.array(v_05_1e3["final_energies"]) - np.array(val_05_5e4["final_energies"])))
    )
    print(
        f"  Alt-init u={alt_u0}: alpha={[round(x, 4) for x in alt_opt_05['optimized_group_alpha']]} "
        f"(max|d_alpha|={alt_alpha_diff:.4e})",
        flush=True,
    )
    print(
        f"  Step-halving (dt=5e-4): l(1e-6)={val_05_5e4['l_conv_1e6']}, l(1e-8)={val_05_5e4['l_conv_1e8']} | "
        f"max|dE_step|={max_de_step_05:.3e}",
        flush=True,
    )

    # 7. Record dense M=4 trajectories (for Figure 1) + M=6 g=1.0 divergence curves (for Figure 6)
    print("\n=== 7. Recording Dense Plot Trajectories (M=4 & M=6 g=1.0 Divergence) ===", flush=True)
    prev_m4_short = json.loads(
        (PROJECT_ROOT / "docs" / "stage_b_o4_omin_results.json").read_text(encoding="utf-8")
    )
    prev_m4_rob = json.loads(
        (PROJECT_ROOT / "docs" / "stage_b_o4_mh_robustness_results.json").read_text(encoding="utf-8")
    )
    m4_short_a05 = torch.tensor(
        prev_m4_short["experiments"]["0.5"]["optimized_term_alpha"], dtype=DEFAULT_DTYPE, device=device
    )
    m4_mh_a05 = torch.tensor(
        prev_m4_rob["lambda_sensitivity_g05"]["0.0"]["optimization"]["optimized_term_alpha"],
        dtype=DEFAULT_DTYPE,
        device=device,
    )
    m4_dense: dict[str, Any] = {}
    for tag, a_vec in (("mku", mku_m4), ("short_l1", m4_short_a05), ("multi_l125", m4_mh_a05)):
        vm4 = _integrate_and_measure(
            sys_m4, a_vec, gids_m4, num_groups=4, g=0.5, dt=1e-3, l_max=10.0, sample_stride=50
        )
        m4_dense[tag] = {
            "ell": vm4["sample_ell"],
            "rod": vm4["sample_rod"],
            "per_group": vm4["sample_per_group"],
        }

    g1_div_curves = _record_g1_div_curves(sys_m6, mku_m6)

    _, peak_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    proc_mem = _read_proc_memory_mb()
    total_s = time.perf_counter() - t_total

    # Save master study JSON
    master = {
        "device": str(device),
        "max_order": 6,
        "group_specs": [list(s) for s in group_specs_m6],
        "group_sizes": [7, 2, 2, 2],
        "coarse_grid": coarse_grid,
        "boundary_refinement_points": boundary_points,
        "stable_nonzero_couplings": stable_nonzero,
        "screening": screening,
        "stable_comparisons": comparisons,
        "linear_interpolation_check": interp_check,
        "robustness_g05": {
            "alt_init_opt": alt_opt_05,
            "max_abs_alpha_diff_vs_mku_init": alt_alpha_diff,
            "step_halving_dt_5e4": val_05_5e4,
            "max_abs_energy_diff_step_halving": max_de_step_05,
        },
        "performance": {
            "total_time_s": total_s,
            "tracemalloc_peak_mb": peak_py / (1024.0 * 1024.0),
            **proc_mem,
        },
    }
    _save_json(data_dir / "m6_coupling_study.json", master)

    # Save plot trajectories JSON
    _save_json(
        data_dir / "plot_trajectories.json",
        {
            "m4_g05": m4_dense,
            "m6_stable": m6_dense_trajs,
            "m6_g1_divergence_curves": g1_div_curves,
        },
    )

    # Save CSV 1: full stability grid
    sorted_screen = sorted(screening.values(), key=lambda r: r["g"])
    with (data_dir / "m6_stability_grid.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "g", "grid_type", "status", "diverged", "l_div",
            "l_conv_1e6", "l_conv_1e8", "rod_0", "rod_1", "rod_5", "rod_10", "max_abs_h_seen"
        ])
        for r in sorted_screen:
            w.writerow([
                r["g"], r["grid_type"], r["status"], r["diverged"], r["l_div"],
                r["l_conv_1e6"], r["l_conv_1e8"], r["rod_0"], r["rod_1"], r["rod_5"], r["rod_10"],
                r["max_abs_h_seen"],
            ])

    # Save CSV 2: stable comparison table
    with (data_dir / "m6_stable_comparison.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "g", "method", "alpha_O123", "alpha_O4", "alpha_O5", "alpha_O6",
            "rod_1", "rod_2", "rod_5", "rod_10", "l_conv_1e6", "l_conv_1e8",
            "dE0_vs_ED", "dE1_vs_ED", "dE2_vs_ED", "ed_n_fock"
        ])
        a05_grp = opt_results["0.500"]["optimized_group_alpha"]
        for g in stable_nonzero:
            key = f"{g:.3f}"
            c = comparisons[key]
            for m_tag, a_grp in (
                ("mku", [1.0, 1.0, 1.0, 1.0]),
                ("direct_opt", c["optimization"]["optimized_group_alpha"]),
                ("transferred_050", a05_grp),
            ):
                v = c[m_tag]
                rc = v["rod_checkpoints"]
                de = v["abs_energy_errors_vs_ed"]
                w.writerow([
                    g, m_tag, a_grp[0], a_grp[1], a_grp[2], a_grp[3],
                    rc.get("1.0"), rc.get("2.0"), rc.get("5.0"), rc.get("10.0"),
                    v["l_conv_1e6"], v["l_conv_1e8"], de[0], de[1], de[2], c["ed"]["n_fock"],
                ])

    print(
        f"\nDone in {total_s:.1f}s | tracemalloc peak={peak_py/(1024*1024):.2f} MB | {proc_mem}",
        flush=True,
    )
    print(f"Saved raw outputs under: {data_dir}", flush=True)


if __name__ == "__main__":
    main()
