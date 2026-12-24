#!/usr/bin/env python3
"""Resumable, self-contained M=2..6 DeepCUT energy-spectrum runner for Kaggle (CPU or CUDA).

Zero dependency on ``anharmonic_cut``: uses the bundled sparse tensors under
``reference_data/deepcut_o{2..6}/`` and precomputed converged ED reference
``reference_data/ed_reference.json`` (with a standalone NumPy Fock-space ``eigvalsh``
fallback for any extra coupling point).

Checkpointing & Resumability:
  - Every completed ``(M, g, method)`` result is written atomically to:
        <output_dir>/checkpoints/M{M}_g{g:.3f}_{method}.json
  - Existing valid checkpoints are detected and reused without overwriting.
  - ``<output_dir>/manifest.json`` is updated after every checkpoint with
    completed/pending task lists so interrupted Kaggle sessions resume cleanly.
  - Final CSV/JSON tables are assembled under ``<output_dir>/``:
        raw_energies.csv, excitation_gaps.csv, ed_convergence.csv, spectra_summary.json

Usage:
    python run_resumable_energy_spectra.py --device auto
    python run_resumable_energy_spectra.py --device cpu --output-dir /kaggle/working/energy_spectra_out
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
import tracemalloc
from typing import Any, Sequence

import numpy as np
import torch

BUNDLE_DIR = Path(__file__).resolve().parent
if str(BUNDLE_DIR) not in sys.path:
    sys.path.insert(0, str(BUNDLE_DIR))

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


def _default_output_dir() -> Path:
    kaggle_working = Path("/kaggle/working")
    if kaggle_working.is_dir():
        return kaggle_working / "energy_spectra_out"
    return BUNDLE_DIR / "energy_spectra_out"


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _load_checkpoint(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _standalone_ed_fock(g: float, omega: float = 1.0, tol: float = 1e-10) -> dict[str, Any]:
    """Standalone NumPy Fock-space ED fallback (matches H = 0.5 p^2 + 0.5 w^2 x^2 + g x^4)."""
    if g == 0.0:
        return {
            "g": 0.0, "n_fock": 20, "prev_n_fock": 20, "max_cutoff_diff": 0.0,
            "energies": [0.5 * omega, 1.5 * omega, 2.5 * omega],
        }

    def solve_n(n_dim: int) -> np.ndarray:
        idx = np.arange(n_dim - 1, dtype=np.float64)
        off = np.sqrt((idx + 1.0) / (2.0 * omega))
        x = np.diag(off, 1) + np.diag(off, -1)
        x2 = x @ x
        x4 = x2 @ x2
        h0 = np.diag(omega * (np.arange(n_dim, dtype=np.float64) + 0.5))
        evals = np.linalg.eigvalsh(h0 + g * x4)
        return evals[:3]

    prev_n = 40
    prev_e = solve_n(prev_n)
    for n_dim in range(60, 260, 20):
        cur_e = solve_n(n_dim)
        diff = float(np.max(np.abs(cur_e - prev_e)))
        if diff < tol:
            return {
                "g": float(g), "n_fock": n_dim, "prev_n_fock": prev_n,
                "max_cutoff_diff": diff, "energies": [float(v) for v in cur_e],
            }
        prev_n, prev_e = n_dim, cur_e
    raise RuntimeError(f"Standalone ED did not converge to tol={tol} at g={g}.")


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
            "status": "exact_non_interacting", "diverged": False, "l_div": None,
            "l_conv_1e6": 0.0, "l_conv_1e8": 0.0, "rod_final": 0.0, "energies": e0,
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
        "status": status, "diverged": diverged, "l_div": l_div,
        "l_conv_1e6": l_conv_1e6, "l_conv_1e8": l_conv_1e8,
        "rod_final": None if diverged else rod_val, "energies": e_fin,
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
    adam_iters: int = 30,
    lr_init: float = 0.06,
    lr_min: float = 0.005,
    lbfgs_steps: int = 4,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    h0 = system.initial_coefficients(g=g, omega=1.0)
    gen = GroupedSoftmaxGenerator(system, group_ids=gids)
    opt = torch.optim.Adam([gen.u], lr=lr_init)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=adam_iters, eta_min=lr_min)

    with torch.no_grad():
        init_t, _ = compute_sparse_multihorizon_loss(
            system, h0, gen.term_alpha(), group_ids=gids, num_groups=num_groups,
            horizons=(1.0, 2.0, 5.0), lambda_group=0.0, dt=opt_dt,
        )
        init_loss = float(init_t.cpu().item())

    best_loss = init_loss
    best_u = gen.u.detach().clone()
    stopped_nonfinite = False

    for _ in range(adam_iters):
        prev_u = gen.u.detach().clone()
        opt.zero_grad()
        loss, _ = compute_sparse_multihorizon_loss(
            system, h0, gen.term_alpha(), group_ids=gids, num_groups=num_groups,
            horizons=(1.0, 2.0, 5.0), lambda_group=0.0, dt=opt_dt,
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
                system, h0, gen.term_alpha(), group_ids=gids, num_groups=num_groups,
                horizons=(1.0, 2.0, 5.0), lambda_group=0.0, dt=opt_dt,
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
                system, h0, gen.term_alpha(), group_ids=gids, num_groups=num_groups,
                horizons=(1.0, 2.0, 5.0), lambda_group=0.0, dt=opt_dt,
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


def _update_manifest(
    manifest_path: Path,
    *,
    device: str,
    completed: list[str],
    pending: list[str],
    extra: dict[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "status": "complete" if not pending else "in_progress",
        "counts": {
            "completed": len(completed),
            "pending": len(pending),
            "total": len(completed) + len(pending),
        },
        "completed_tasks": completed,
        "pending_tasks": pending,
    }
    if extra:
        payload.update(extra)
    _atomic_write_json(manifest_path, payload)


def run_study(
    *,
    device_str: str = "auto",
    output_dir: Path | None = None,
    orders: Sequence[int] = (2, 3, 4, 5, 6),
    couplings: Sequence[float] | None = None,
    reuse_m6_seed: bool = True,
    resume_from: Sequence[Path] | None = None,
) -> dict[str, Any]:
    tracemalloc.start()
    t_total = time.perf_counter()

    device = resolve_device(device_str)
    out_dir = _default_output_dir() if output_dir is None else Path(output_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    ref_dir = BUNDLE_DIR / "reference_data"

    # Seed checkpoints from any read-only prior output directories without overwriting
    if resume_from:
        seeded = 0
        for src_root in resume_from:
            src_p = Path(src_root)
            if not src_p.is_dir():
                continue
            for cf in sorted(src_p.rglob("M*_g*_*.json")):
                dst = ckpt_dir / cf.name
                if not dst.is_file() and _load_checkpoint(cf) is not None:
                    dst.write_text(cf.read_text(encoding="utf-8"), encoding="utf-8")
                    seeded += 1
        if seeded:
            print(f"[RESUME-SEED] Imported {seeded} verified checkpoints from prior outputs.", flush=True)

    # Load precomputed ED reference (zero dependency on anharmonic_cut)
    ed_ref_map: dict[str, dict[str, Any]] = json.loads(
        (ref_dir / "ed_reference.json").read_text(encoding="utf-8")
    )

    def get_ed(g_val: float) -> dict[str, Any]:
        key = f"{g_val:.3f}"
        if key not in ed_ref_map:
            ed_ref_map[key] = _standalone_ed_fock(g_val, omega=1.0, tol=1e-10)
        return ed_ref_map[key]

    m6_seed_path = ref_dir / "m6_part1_seed.json"
    m6_seed = json.loads(m6_seed_path.read_text(encoding="utf-8")) if (reuse_m6_seed and m6_seed_path.is_file()) else {}

    coarse_grid = (
        [round(0.25 * k, 4) for k in range(17)]
        if couplings is None
        else [round(float(x), 4) for x in couplings]
    )

    # Track completed and pending tasks across all orders
    completed_tasks: list[str] = []
    pending_tasks: list[str] = []

    # Pre-register initial coarse MKU tasks in pending list
    for M in orders:
        for g in coarse_grid:
            tid = f"M{M}_g{g:.3f}_MKU"
            if (ckpt_dir / f"{tid}.json").is_file():
                completed_tasks.append(tid)
            else:
                pending_tasks.append(tid)
    _update_manifest(manifest_path, device=str(device), completed=completed_tasks, pending=pending_tasks)

    summary: dict[str, Any] = {"device": str(device), "orders": {}}
    raw_energy_rows: list[list[Any]] = []
    gap_rows: list[list[Any]] = []

    for M in orders:
        sys_t = TorchSparseCUTSystem.from_directory(ref_dir / f"deepcut_o{M}", device=device)
        gids, specs = build_diagonal_order_preserving_group_ids(sys_t, max_order=M)
        num_groups = len(specs)
        group_sizes = [int((gids == c).sum().item()) for c in range(num_groups)]
        mku_alpha = torch.ones(sys_t.num_generators, dtype=DEFAULT_DTYPE, device=device)

        print(f"\n=== Order M={M} (N={sys_t.num_operators}, P={sys_t.num_generators}, nnz={sys_t.nnz}, groups={specs}) ===", flush=True)

        # 1. MKU screening across coarse_grid (resumable per point)
        mku_results: dict[float, dict[str, Any]] = {}
        for g in coarse_grid:
            tid = f"M{M}_g{g:.3f}_MKU"
            cpath = ckpt_dir / f"{tid}.json"
            cached = _load_checkpoint(cpath)
            if cached is not None:
                mku_results[g] = cached
            else:
                res = _validate_flow(sys_t, mku_alpha, g=g, dt=1e-3, l_max=10.0)
                _atomic_write_json(cpath, res)
                mku_results[g] = res
                if tid in pending_tasks:
                    pending_tasks.remove(tid)
                if tid not in completed_tasks:
                    completed_tasks.append(tid)
                _update_manifest(manifest_path, device=str(device), completed=completed_tasks, pending=pending_tasks)

        # 2. Local 0.125 boundary refinement (only when coarse grid has >= 2 points)
        boundary_gs: list[float] = []
        for idx in range(len(coarse_grid) - 1):
            ga, gb = coarse_grid[idx], coarse_grid[idx + 1]
            if abs((gb - ga) - 0.25) < 1e-6 and (not mku_results[ga]["diverged"]) and mku_results[gb]["diverged"]:
                g_mid = round(0.5 * (ga + gb), 4)
                boundary_gs.append(g_mid)
                get_ed(g_mid)
                tid = f"M{M}_g{g_mid:.3f}_MKU"
                cpath = ckpt_dir / f"{tid}.json"
                cached = _load_checkpoint(cpath)
                if cached is not None:
                    mku_results[g_mid] = cached
                else:
                    res_m = _validate_flow(sys_t, mku_alpha, g=g_mid, dt=1e-3, l_max=10.0)
                    _atomic_write_json(cpath, res_m)
                    mku_results[g_mid] = res_m
                if tid not in completed_tasks:
                    completed_tasks.append(tid)
                _update_manifest(manifest_path, device=str(device), completed=completed_tasks, pending=pending_tasks)

        all_gs = sorted(mku_results.keys())
        stable_nonzero = [g for g in all_gs if g > 0.0 and not mku_results[g]["diverged"]]

        # Register OPT tasks for all stable nonzero points
        for g in stable_nonzero:
            tid = f"M{M}_g{g:.3f}_OPT"
            if (ckpt_dir / f"{tid}.json").is_file():
                if tid not in completed_tasks:
                    completed_tasks.append(tid)
            elif tid not in pending_tasks:
                pending_tasks.append(tid)
        _update_manifest(manifest_path, device=str(device), completed=completed_tasks, pending=pending_tasks)

        # 3. Resumable OPT execution across all stable nonzero points
        opt_results: dict[float, dict[str, Any]] = {}
        for g in stable_nonzero:
            tid = f"M{M}_g{g:.3f}_OPT"
            cpath = ckpt_dir / f"{tid}.json"
            cached = _load_checkpoint(cpath)
            if cached is not None:
                opt_results[g] = cached
                print(f"  [RESUME] {tid} loaded from checkpoint", flush=True)
                continue

            g_key = f"{g:.3f}"
            if M == 6 and g_key in m6_seed:
                sd = m6_seed[g_key]
                a_t = torch.tensor(sd["term_alpha"], dtype=DEFAULT_DTYPE, device=device)
                v_opt = _validate_flow(sys_t, a_t, g=g, dt=1e-3, l_max=10.0)
                rec = {
                    "optimization": {
                        "opt_time_s": sd["opt_time_s"], "opt_dt": sd["opt_dt"],
                        "group_alpha": sd["group_alpha"], "reused_from_m6_seed": True,
                    },
                    "validation": v_opt,
                }
            else:
                opt_dt = _select_safe_opt_dt(sys_t, gids, num_groups, mku_alpha, g)
                if opt_dt is None:
                    rec = {
                        "optimization": {"skipped_reason": "opt_horizon_unstable"},
                        "validation": {
                            "status": "opt_horizon_unstable", "diverged": True,
                            "l_div": None, "l_conv_1e6": None, "l_conv_1e8": None,
                            "rod_final": None, "energies": [None, None, None],
                        },
                    }
                else:
                    n_ad = 18 if opt_dt <= 2e-3 else 30
                    n_lb = 2 if opt_dt <= 2e-3 else 4
                    opt_r = _optimize_grouped(
                        sys_t, gids, num_groups, g=g, opt_dt=opt_dt,
                        adam_iters=n_ad, lbfgs_steps=n_lb,
                    )
                    a_t = torch.tensor(opt_r["term_alpha"], dtype=DEFAULT_DTYPE, device=device)
                    v_opt = _validate_flow(sys_t, a_t, g=g, dt=1e-3, l_max=10.0)
                    rec = {"optimization": opt_r, "validation": v_opt}

            _atomic_write_json(cpath, rec)
            opt_results[g] = rec
            if tid in pending_tasks:
                pending_tasks.remove(tid)
            if tid not in completed_tasks:
                completed_tasks.append(tid)
            _update_manifest(manifest_path, device=str(device), completed=completed_tasks, pending=pending_tasks)

            vo = rec["validation"]
            vm = mku_results[g]
            e_ed = get_ed(g)["energies"]
            de_m = abs(vm["energies"][0] - e_ed[0])
            de_o = abs(vo["energies"][0] - e_ed[0]) if not vo["diverged"] else float("nan")
            print(
                f"  [DONE] {tid}: alpha={[round(x, 3) for x in rec['optimization'].get('group_alpha', [])]} | "
                f"l(1e-8) MKU={vm['l_conv_1e8']}, OPT={vo['l_conv_1e8']} | |dE0| {de_m:.2e} vs {de_o:.2e}",
                flush=True,
            )

        # Assemble CSV rows for this order M
        mku_w_str = json.dumps([1.0] * num_groups)
        for g in all_gs:
            ed_e = get_ed(g)["energies"]
            for lvl in (0, 1, 2):
                raw_energy_rows.append([M, g, "ED", f"E{lvl}", ed_e[lvl], ed_e[lvl], 0.0, "exact_reference", ""])
            gap_rows.append([
                M, g, "ED", ed_e[1] - ed_e[0], ed_e[2] - ed_e[0],
                ed_e[1] - ed_e[0], ed_e[2] - ed_e[0], 0.0, 0.0, "exact_reference",
            ])

            vm = mku_results[g]
            if not vm["diverged"]:
                for lvl in (0, 1, 2):
                    ev = vm["energies"][lvl]
                    raw_energy_rows.append([M, g, "MKU", f"E{lvl}", ev, ed_e[lvl], abs(ev - ed_e[lvl]), vm["status"], mku_w_str])
                d1, d2 = vm["energies"][1] - vm["energies"][0], vm["energies"][2] - vm["energies"][0]
                g1_ed, g2_ed = ed_e[1] - ed_e[0], ed_e[2] - ed_e[0]
                gap_rows.append([M, g, "MKU", d1, d2, g1_ed, g2_ed, abs(d1 - g1_ed), abs(d2 - g2_ed), vm["status"]])
            else:
                for lvl in (0, 1, 2):
                    raw_energy_rows.append([M, g, "MKU", f"E{lvl}", "", ed_e[lvl], "", vm["status"], mku_w_str])
                gap_rows.append([M, g, "MKU", "", "", ed_e[1] - ed_e[0], ed_e[2] - ed_e[0], "", "", vm["status"]])

            if g == 0.0:
                for lvl in (0, 1, 2):
                    raw_energy_rows.append([M, g, "OPT", f"E{lvl}", ed_e[lvl], ed_e[lvl], 0.0, "exact_non_interacting", mku_w_str])
                gap_rows.append([
                    M, g, "OPT", ed_e[1] - ed_e[0], ed_e[2] - ed_e[0],
                    ed_e[1] - ed_e[0], ed_e[2] - ed_e[0], 0.0, 0.0, "exact_non_interacting",
                ])
            elif g in opt_results:
                vo = opt_results[g]["validation"]
                ag = opt_results[g]["optimization"].get("group_alpha", [])
                w_str = json.dumps([round(x, 6) for x in ag]) if ag else ""
                if not vo["diverged"]:
                    for lvl in (0, 1, 2):
                        ev = vo["energies"][lvl]
                        raw_energy_rows.append([M, g, "OPT", f"E{lvl}", ev, ed_e[lvl], abs(ev - ed_e[lvl]), vo["status"], w_str])
                    d1, d2 = vo["energies"][1] - vo["energies"][0], vo["energies"][2] - vo["energies"][0]
                    g1_ed, g2_ed = ed_e[1] - ed_e[0], ed_e[2] - ed_e[0]
                    gap_rows.append([M, g, "OPT", d1, d2, g1_ed, g2_ed, abs(d1 - g1_ed), abs(d2 - g2_ed), vo["status"]])
                else:
                    for lvl in (0, 1, 2):
                        raw_energy_rows.append([M, g, "OPT", f"E{lvl}", "", ed_e[lvl], "", vo["status"], w_str])
                    gap_rows.append([M, g, "OPT", "", "", ed_e[1] - ed_e[0], ed_e[2] - ed_e[0], "", "", vo["status"]])
            elif vm["diverged"]:
                for lvl in (0, 1, 2):
                    raw_energy_rows.append([M, g, "OPT", f"E{lvl}", "", ed_e[lvl], "", "skipped_mku_divergent", ""])

        summary["orders"][str(M)] = {
            "M": M, "N": sys_t.num_operators, "P": sys_t.num_generators, "nnz": sys_t.nnz,
            "group_specs": [list(s) for s in specs], "group_sizes": group_sizes,
            "boundary_refinement_gs": boundary_gs,
            "max_stable_g": stable_nonzero[-1] if stable_nonzero else None,
            "first_divergent_g": next((g for g in all_gs if mku_results[g]["diverged"]), None),
            "mku": {f"{g:.3f}": mku_results[g] for g in all_gs},
            "opt": {f"{g:.3f}": opt_results[g] for g in stable_nonzero if g in opt_results},
        }

    # Write final CSVs and summary JSON
    with (out_dir / "raw_energies.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "truncation_order_M", "coupling_g", "method", "energy_level",
            "energy_value", "ED_reference", "absolute_error", "flow_status", "optimized_group_weights",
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
        for key in sorted(ed_ref_map.keys(), key=lambda k: float(k)):
            ed = ed_ref_map[key]
            w.writerow([
                ed["g"], ed["n_fock"], ed["prev_n_fock"], ed["max_cutoff_diff"],
                ed["energies"][0], ed["energies"][1], ed["energies"][2],
            ])

    _, peak_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    total_s = time.perf_counter() - t_total
    summary["performance"] = {
        "total_time_s": total_s,
        "tracemalloc_peak_mb": peak_py / (1024.0 * 1024.0),
    }
    _atomic_write_json(out_dir / "spectra_summary.json", summary)
    _update_manifest(
        manifest_path,
        device=str(device),
        completed=completed_tasks,
        pending=pending_tasks,
        extra={"total_time_s": total_s, "output_dir": str(out_dir)},
    )
    print(f"\nAll requested tasks finished in {total_s:.1f}s. Output saved under: {out_dir}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable M=2..6 DeepCUT energy-spectra runner.")
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--orders", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    parser.add_argument("--couplings", type=float, nargs="+", default=None)
    parser.add_argument("--no-m6-seed", action="store_true")
    parser.add_argument("--resume-from", type=Path, nargs="*", default=None)
    args = parser.parse_args()
    run_study(
        device_str=args.device,
        output_dir=args.output_dir,
        orders=args.orders,
        couplings=args.couplings,
        reuse_m6_seed=not args.no_m6_seed,
        resume_from=args.resume_from,
    )


if __name__ == "__main__":
    main()
