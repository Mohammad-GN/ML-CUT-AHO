#!/usr/bin/env python3
"""Stage B Option 1 follow-up: Multi-horizon + per-group concentration objective on M=4.

Addresses higher-order group starvation observed in the single-horizon (ell=1.0)
O_min-only experiment by optimizing a differentiable multi-horizon generator-independent
residual objective evaluated at ell = 1.0, 2.0, and 5.0 with a scale-invariant
per-group concentration penalty:

    J_MH(u) = (1/3) * sum_{ell in {1, 2, 5}} [
        log((ROD_w^2(ell) + eps) / (ROD_w^2(0) + eps))
        + lambda_grp * 0.5 * log(C * sum_c p_c(ell)^2)
    ]

where p_c(ell) = (R_c^2(ell) + eps/C) / (ROD_w^2(ell) + eps).

Preserves all existing O_min-only constraints (positivity, term-weighted mean-1,
exact MKU at u=0, band-6 cancellation at O(g^2)) and never uses ED energies in
the optimization loss.

Runs g=0.5 first, validates to ell=10.0 (dt=1e-3, 10,000 steps, no_grad), and
repeats at g=1.0 only if g=0.5 is stable and improves long-time behavior without
unacceptable spectral degradation.

Usage (from ML_CUT_AHO/):
    .venv/bin/python -u scripts/run_stage_b_o4_multihorizon.py --device cpu
"""

from __future__ import annotations

import argparse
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


def _validate_long_time(
    system: TorchSparseCUTSystem,
    term_alpha: torch.Tensor,
    omin_gids: torch.Tensor,
    *,
    g: float,
    omega: float = 1.0,
    dt: float = 1e-3,
    l_max: float = 10.0,
    div_limit: float = 1e2,
) -> dict[str, Any]:
    n_steps = int(round(l_max / dt))
    checkpoints = (0.0, 0.5, 1.0, 2.0, 5.0, 10.0)
    ckpt_steps = {int(round(ell / dt)): float(ell) for ell in checkpoints}
    grp_ckpts_ell = (1.0, 2.0, 5.0, 10.0)
    grp_steps = {int(round(ell / dt)): float(ell) for ell in grp_ckpts_ell}

    def gen(y: torch.Tensor, ell: torch.Tensor) -> torch.Tensor:
        del ell
        return term_alpha * y.index_select(-1, system.off_diagonal_indices)

    rod_ckpts: dict[str, float] = {}
    per_group_ckpts: dict[str, list[float]] = {}
    l_conv_1e6: float | None = None
    l_conv_1e8: float | None = None
    finite = True
    diverged = False

    with torch.no_grad():
        y = system.initial_coefficients(g=g, omega=omega)
        dt_t = torch.tensor(float(dt), dtype=DEFAULT_DTYPE, device=system.device)
        rod_ckpts["0.0"] = float(compute_rod_weighted_sparse(system, y).cpu().item())

        for step in range(1, n_steps + 1):
            y = rk4_step_sparse_torch(system, y, (step - 1) * dt, dt_t, generator_fn=gen)
            if not bool(torch.all(torch.isfinite(y)).cpu().item()):
                finite = False
                diverged = True
                break
            rod_val = float(compute_rod_weighted_sparse(system, y).cpu().item())
            if (not math.isfinite(rod_val)) or rod_val > div_limit:
                diverged = True
                break
            cur_ell = step * dt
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
                        system, y, group_ids=omin_gids, num_groups=4
                    ).cpu().tolist()
                ]

        e_fin = [
            float(x) for x in compute_diagonal_energies_sparse(system, y, (0, 1, 2)).cpu().tolist()
        ]

    return {
        "finite": finite,
        "diverged": diverged,
        "rod_checkpoints": rod_ckpts,
        "per_group_checkpoints": per_group_ckpts,
        "l_conv_1e6": l_conv_1e6,
        "l_conv_1e8": l_conv_1e8,
        "final_energies": e_fin,
    }


def _run_coupling(
    system: TorchSparseCUTSystem,
    omin_gids: torch.Tensor,
    ed_solver: Any,
    *,
    g: float,
    prev_short_alpha: list[float] | None,
    horizons: tuple[float, ...] = (1.0, 2.0, 5.0),
    lambda_group: float = 1.0,
    opt_dt: float = 1e-2,
    n_iters: int = 35,
    lr: float = 0.08,
) -> dict[str, Any]:
    device = system.device
    mku_alpha_p = torch.ones(system.num_generators, dtype=DEFAULT_DTYPE, device=device)

    print(
        f"\n=== Multi-Horizon 4-Group O_min-Only Optimization at g={g:.1f}, omega=1.0 ===",
        flush=True,
    )
    t0 = time.perf_counter()
    h0 = system.initial_coefficients(g=g, omega=1.0)
    gen = GroupedSoftmaxGenerator(system, group_ids=omin_gids)
    opt = torch.optim.Adam([gen.u], lr=lr)

    init_loss_t, _ = compute_sparse_multihorizon_loss(
        system,
        h0,
        gen.term_alpha(),
        group_ids=omin_gids,
        num_groups=4,
        horizons=horizons,
        lambda_group=lambda_group,
        dt=opt_dt,
    )
    init_loss = float(init_loss_t.detach().cpu().item())

    best_loss = init_loss
    best_u = gen.u.detach().clone()
    opt_stopped_nonfinite = False
    loss_history: list[float] = [init_loss]

    for it in range(1, n_iters + 1):
        prev_u = gen.u.detach().clone()
        opt.zero_grad()
        loss, _ = compute_sparse_multihorizon_loss(
            system,
            h0,
            gen.term_alpha(),
            group_ids=omin_gids,
            num_groups=4,
            horizons=horizons,
            lambda_group=lambda_group,
            dt=opt_dt,
        )
        if not torch.isfinite(loss):
            with torch.no_grad():
                gen.u.copy_(prev_u)
            opt_stopped_nonfinite = True
            print(f"  [STOP] non-finite loss at iter {it}; restored previous u", flush=True)
            break
        loss_val = float(loss.detach().cpu().item())
        loss_history.append(loss_val)
        if loss_val < best_loss:
            best_loss = loss_val
            best_u = gen.u.detach().clone()
        loss.backward()
        opt.step()
        if it in (1, 10, 20, 30, n_iters):
            a_now = [round(float(x), 4) for x in gen.group_alpha().detach().cpu().tolist()]
            print(f"  iter {it:2d}/{n_iters}: loss={loss_val:.4f} | alpha={a_now}", flush=True)

    with torch.no_grad():
        fin_loss_t, _ = compute_sparse_multihorizon_loss(
            system,
            h0,
            gen.term_alpha(),
            group_ids=omin_gids,
            num_groups=4,
            horizons=horizons,
            lambda_group=lambda_group,
            dt=opt_dt,
        )
        fin_loss_val = float(fin_loss_t.cpu().item())
        if (not math.isfinite(fin_loss_val)) or fin_loss_val > best_loss:
            gen.u.copy_(best_u)
            fin_loss_val = best_loss
        alpha_c = [float(x) for x in gen.group_alpha().cpu().tolist()]
        alpha_p = gen.term_alpha().detach()
    opt_time = time.perf_counter() - t0

    t_v = time.perf_counter()
    val_mku = _validate_long_time(system, mku_alpha_p, omin_gids, g=g)
    val_opt = _validate_long_time(system, alpha_p, omin_gids, g=g)
    val_short: dict[str, Any] | None = None
    if prev_short_alpha is not None:
        short_alpha_p = torch.tensor(prev_short_alpha, dtype=DEFAULT_DTYPE, device=device)
        val_short = _validate_long_time(system, short_alpha_p, omin_gids, g=g)
    val_time = time.perf_counter() - t_v

    ed_res = ed_solver.solve_converged(omega=1.0, g=g, levels=(0, 1, 2), tol=1e-10)
    e_ed = np.array(ed_res.energies, dtype=np.float64)
    de_mku = np.abs(np.array(val_mku["final_energies"]) - e_ed)
    de_opt = np.abs(np.array(val_opt["final_energies"]) - e_ed)
    val_mku["abs_energy_errors_vs_ed"] = [float(x) for x in de_mku]
    val_opt["abs_energy_errors_vs_ed"] = [float(x) for x in de_opt]
    if val_short is not None:
        de_short = np.abs(np.array(val_short["final_energies"]) - e_ed)
        val_short["abs_energy_errors_vs_ed"] = [float(x) for x in de_short]

    print(
        f"  Opt ({opt_time:.1f}s): loss {init_loss:.4f} -> {fin_loss_val:.4f} | "
        f"group_alpha={[round(x, 4) for x in alpha_c]} (term-mean={float(torch.mean(alpha_p)):.15f})",
        flush=True,
    )
    for tag, v in (("MKU", val_mku), ("SHORT(l=1)", val_short), ("MULTI(1,2,5)", val_opt)):
        if v is None:
            continue
        rc = v["rod_checkpoints"]
        print(
            f"  {tag:12s}: div={v['diverged']} | ROD(1,2,5,10)=({rc.get('1.0', float('nan')):.3e}, "
            f"{rc.get('2.0', float('nan')):.3e}, {rc.get('5.0', float('nan')):.3e}, {rc.get('10.0', float('nan')):.3e}) | "
            f"l(1e-6)={v['l_conv_1e6']}, l(1e-8)={v['l_conv_1e8']}",
            flush=True,
        )
        print(
            f"  {'':12s}  ED |dE(0,1,2)|={[f'{x:.3e}' for x in v['abs_energy_errors_vs_ed']]}",
            flush=True,
        )
        for ell_s in ("1.0", "2.0", "5.0", "10.0"):
            pg = v["per_group_checkpoints"].get(ell_s, [])
            print(
                f"  {'':12s}  per-group(l={ell_s:4s})={[f'{x:.2e}' for x in pg]}",
                flush=True,
            )

    return {
        "g": g,
        "omega": 1.0,
        "opt_time_s": opt_time,
        "val_time_s": val_time,
        "opt_stopped_nonfinite": opt_stopped_nonfinite,
        "initial_loss": init_loss,
        "final_loss": fin_loss_val,
        "loss_history": loss_history,
        "optimized_group_alpha_O1_to_O4": alpha_c,
        "optimized_term_alpha": [float(x) for x in alpha_p.cpu().tolist()],
        "term_weighted_mean_alpha": float(torch.mean(alpha_p).cpu().item()),
        "ed_n_fock": ed_res.n_fock,
        "ed_energies": [float(x) for x in e_ed],
        "validation_mku": val_mku,
        "validation_prev_short_l1": val_short,
        "validation_multihorizon": val_opt,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Stage B M=4 O_min-only multi-horizon optimization experiment."
    )
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--dt-opt", type=float, default=1e-2)
    parser.add_argument("--iters", type=int, default=35)
    parser.add_argument("--lr", type=float, default=0.08)
    parser.add_argument("--lambda-group", type=float, default=1.0)
    parser.add_argument(
        "--json-out",
        type=Path,
        default=PROJECT_ROOT / "docs" / "stage_b_o4_multihorizon_results.json",
    )
    args = parser.parse_args()

    tracemalloc.start()
    t_total = time.perf_counter()

    device = resolve_device(args.device)
    sys_t = TorchSparseCUTSystem.from_directory(
        PROJECT_ROOT / "data" / "reference" / "deepcut_o4", device=device
    )
    omin_gids, omin_orders = build_omin_group_ids(sys_t)

    # Load previous short-horizon O_min-only alphas for direct matched comparison (read-only)
    prev_path = PROJECT_ROOT / "docs" / "stage_b_o4_omin_results.json"
    prev_data = json.loads(prev_path.read_text(encoding="utf-8")) if prev_path.is_file() else {}

    ensure_reference_importable()
    from anharmonic_cut.spectrum.ed import ExactDiagonalizationSolver

    ed_solver = ExactDiagonalizationSolver()

    experiments: dict[str, Any] = {}
    prev_05 = prev_data.get("experiments", {}).get("0.5", {}).get("optimized_term_alpha")
    res_05 = _run_coupling(
        sys_t,
        omin_gids,
        ed_solver,
        g=0.5,
        prev_short_alpha=prev_05,
        horizons=(1.0, 2.0, 5.0),
        lambda_group=args.lambda_group,
        opt_dt=args.dt_opt,
        n_iters=args.iters,
        lr=args.lr,
    )
    experiments["0.5"] = res_05

    # Gate g=1.0: run only if g=0.5 is stable, improves long-time behavior over short-horizon,
    # and does not suffer unacceptable spectral degradation.
    v_opt_05 = res_05["validation_multihorizon"]
    v_short_05 = res_05["validation_prev_short_l1"]
    v_mku_05 = res_05["validation_mku"]
    improved_long_time = (
        (not v_opt_05["diverged"])
        and v_opt_05["l_conv_1e8"] is not None
        and (
            v_short_05 is None
            or v_short_05["l_conv_1e8"] is None
            or v_opt_05["l_conv_1e8"] < v_short_05["l_conv_1e8"]
        )
    )
    acceptable_spectrum = max(v_opt_05["abs_energy_errors_vs_ed"]) <= 2.0 * max(
        v_mku_05["abs_energy_errors_vs_ed"]
    )
    ran_g1 = False
    if improved_long_time and acceptable_spectrum:
        ran_g1 = True
        prev_10 = prev_data.get("experiments", {}).get("1.0", {}).get("optimized_term_alpha")
        # Use dt=5e-3 for g=1.0 if dt=1e-2 is stiff; verify dt=1e-2 first via same setting
        res_10 = _run_coupling(
            sys_t,
            omin_gids,
            ed_solver,
            g=1.0,
            prev_short_alpha=prev_10,
            horizons=(1.0, 2.0, 5.0),
            lambda_group=args.lambda_group,
            opt_dt=args.dt_opt,
            n_iters=args.iters,
            lr=args.lr,
        )
        experiments["1.0"] = res_10
    else:
        print(
            f"\nSkipping g=1.0: improved_long_time={improved_long_time}, "
            f"acceptable_spectrum={acceptable_spectrum}",
            flush=True,
        )

    _, peak_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    proc_mem = _read_proc_memory_mb()
    total_s = time.perf_counter() - t_total

    result = {
        "device": str(device),
        "grouping": "O_min_only",
        "orders": list(omin_orders),
        "group_sizes": [3, 2, 2, 2],
        "objective": {
            "name": "multihorizon_log_rod_plus_group_concentration",
            "horizons": [1.0, 2.0, 5.0],
            "horizon_weights": [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            "lambda_group": args.lambda_group,
            "opt_dt": args.dt_opt,
            "n_iters": args.iters,
            "lr": args.lr,
        },
        "g1_gate": {
            "improved_long_time_vs_short_horizon": improved_long_time,
            "acceptable_spectrum_vs_mku": acceptable_spectrum,
            "ran_g1": ran_g1,
        },
        "experiments": experiments,
        "performance": {
            "total_time_s": total_s,
            "tracemalloc_peak_mb": peak_py / (1024.0 * 1024.0),
            **proc_mem,
        },
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nDone in {total_s:.1f}s | tracemalloc peak={peak_py/(1024*1024):.2f} MB | {proc_mem}",
        flush=True,
    )
    print(f"Saved: {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
