#!/usr/bin/env python3
"""Stage B M=4 O_min-only multi-horizon robustness & sensitivity study.

Preserves all previous scripts and result files unchanged. Investigates:
1. Group-penalty sensitivity at g=0.5: lambda_grp in {0.0, 0.5, 1.0} with
   horizons ell in {1.0, 2.0, 5.0}.
2. Improved optimizer reliability: Adam with cosine LR decay (0.06 -> 0.005)
   followed by a short L-BFGS strong-Wolfe polish, tracking best parameters
   and oscillation metrics.
3. Step-size halving validation (dt=1e-3 vs dt=5e-4 to ell=10.0) for the best
   candidate at g=0.5 and g=1.0 (total ROD, per-group residuals, thresholds,
   and extracted E0, E1, E2).
4. Initialization sensitivity at g=0.5 for the best candidate (MKU init u=0 vs
   nonzero init u=[0.20, -0.15, 0.10]).
5. Independent ED spectral validation at g=0.5 and g=1.0 (never used in loss).

Usage (from ML_CUT_AHO/):
    .venv/bin/python -u scripts/run_stage_b_o4_mh_robustness.py --device cpu
"""

from __future__ import annotations

import argparse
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
    checkpoints = (0.0, 1.0, 2.0, 5.0, 10.0)
    ckpt_steps = {int(round(ell / dt)): float(ell) for ell in checkpoints}
    grp_steps = {int(round(ell / dt)): float(ell) for ell in (1.0, 2.0, 5.0, 10.0)}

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
        "dt": dt,
        "finite": finite,
        "diverged": diverged,
        "rod_checkpoints": rod_ckpts,
        "per_group_checkpoints": per_group_ckpts,
        "l_conv_1e6": l_conv_1e6,
        "l_conv_1e8": l_conv_1e8,
        "final_energies": e_fin,
    }


def _optimize_cosine_plus_lbfgs(
    system: TorchSparseCUTSystem,
    omin_gids: torch.Tensor,
    *,
    g: float,
    lambda_group: float,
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
    gen = GroupedSoftmaxGenerator(system, group_ids=omin_gids, initial_u=initial_u)
    init_alpha = [float(x) for x in gen.group_alpha().detach().cpu().tolist()]

    opt = torch.optim.Adam([gen.u], lr=lr_init)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=adam_iters, eta_min=lr_min)

    with torch.no_grad():
        init_loss_t, _ = compute_sparse_multihorizon_loss(
            system, h0, gen.term_alpha(),
            group_ids=omin_gids, num_groups=4, horizons=horizons,
            lambda_group=lambda_group, dt=opt_dt,
        )
        init_loss = float(init_loss_t.cpu().item())

    best_loss = init_loss
    best_u = gen.u.detach().clone()
    adam_history: list[float] = [init_loss]
    stopped_nonfinite = False

    for it in range(1, adam_iters + 1):
        prev_u = gen.u.detach().clone()
        opt.zero_grad()
        loss, _ = compute_sparse_multihorizon_loss(
            system, h0, gen.term_alpha(),
            group_ids=omin_gids, num_groups=4, horizons=horizons,
            lambda_group=lambda_group, dt=opt_dt,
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

    # Start L-BFGS polish from best Adam point
    with torch.no_grad():
        gen.u.copy_(best_u)
    adam_best_loss = best_loss
    adam_last_5_range = float(max(adam_history[-5:]) - min(adam_history[-5:]))

    lbfgs_history: list[float] = [adam_best_loss]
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
                group_ids=omin_gids, num_groups=4, horizons=horizons,
                lambda_group=lambda_group, dt=opt_dt,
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
                group_ids=omin_gids, num_groups=4, horizons=horizons,
                lambda_group=lambda_group, dt=opt_dt,
            )
            lb_loss = float(lb_loss_t.cpu().item())
            if math.isfinite(lb_loss) and lb_loss < best_loss:
                best_loss = lb_loss
                best_u = gen.u.detach().clone()
                lbfgs_history.append(lb_loss)
            else:
                gen.u.copy_(best_u)
                lbfgs_history.append(best_loss)

    with torch.no_grad():
        gen.u.copy_(best_u)
        alpha_c = [float(x) for x in gen.group_alpha().cpu().tolist()]
        alpha_p = gen.term_alpha().detach()
        u_fin = [float(x) for x in gen.u.cpu().tolist()]
    opt_time = time.perf_counter() - t0

    return {
        "opt_time_s": opt_time,
        "initial_u": [0.0, 0.0, 0.0] if initial_u is None else [float(x) for x in initial_u],
        "initial_group_alpha": init_alpha,
        "final_u": u_fin,
        "optimized_group_alpha_O1_to_O4": alpha_c,
        "optimized_term_alpha": [float(x) for x in alpha_p.cpu().tolist()],
        "term_weighted_mean_alpha": float(torch.mean(alpha_p).cpu().item()),
        "initial_loss": init_loss,
        "adam_best_loss": adam_best_loss,
        "final_loss": best_loss,
        "adam_last_5_loss_range": adam_last_5_range,
        "adam_loss_history": adam_history,
        "lbfgs_loss_history": lbfgs_history,
        "stopped_nonfinite": stopped_nonfinite,
    }


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run M=4 multi-horizon robustness & sensitivity study."
    )
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=PROJECT_ROOT / "docs" / "stage_b_o4_mh_robustness_results.json",
    )
    args = parser.parse_args()

    tracemalloc.start()
    t_total = time.perf_counter()

    device = resolve_device(args.device)
    sys_t = TorchSparseCUTSystem.from_directory(
        PROJECT_ROOT / "data" / "reference" / "deepcut_o4", device=device
    )
    omin_gids, omin_orders = build_omin_group_ids(sys_t)
    mku_alpha_p = torch.ones(sys_t.num_generators, dtype=DEFAULT_DTYPE, device=device)

    ensure_reference_importable()
    from anharmonic_cut.spectrum.ed import ExactDiagonalizationSolver

    ed_solver = ExactDiagonalizationSolver()
    ed_05 = ed_solver.solve_converged(omega=1.0, g=0.5, levels=(0, 1, 2), tol=1e-10)
    ed_10 = ed_solver.solve_converged(omega=1.0, g=1.0, levels=(0, 1, 2), tol=1e-10)
    e_ed_05 = np.array(ed_05.energies, dtype=np.float64)
    e_ed_10 = np.array(ed_10.energies, dtype=np.float64)

    result: dict[str, Any] = {
        "device": str(device),
        "grouping": "O_min_only",
        "orders": list(omin_orders),
        "group_sizes": [3, 2, 2, 2],
        "horizons": [1.0, 2.0, 5.0],
        "optimizer": {
            "stage1": "Adam + CosineAnnealingLR (lr=0.06 -> 0.005, 30 iters)",
            "stage2": "L-BFGS strong_wolfe polish (max_iter=4, max_eval=8)",
            "opt_dt": 1e-2,
        },
        "ed_reference": {
            "0.5": {"n_fock": ed_05.n_fock, "energies": [float(x) for x in e_ed_05]},
            "1.0": {"n_fock": ed_10.n_fock, "energies": [float(x) for x in e_ed_10]},
        },
        "mku_baselines": {},
        "lambda_sensitivity_g05": {},
        "best_candidate": {},
        "alt_init_check_g05": {},
        "g1_best_candidate": {},
    }

    # MKU baselines at dt=1e-3 for g=0.5 and g=1.0
    print("=== 0. MKU Baselines (dt=1e-3, ell=10.0) ===", flush=True)
    for g_val, e_ed in ((0.5, e_ed_05), (1.0, e_ed_10)):
        vm = _validate_long_time(sys_t, mku_alpha_p, omin_gids, g=g_val, dt=1e-3)
        vm["abs_energy_errors_vs_ed"] = [float(x) for x in np.abs(np.array(vm["final_energies"]) - e_ed)]
        result["mku_baselines"][f"{g_val:.1f}"] = vm
        print(
            f"  MKU g={g_val:.1f}: l(1e-6)={vm['l_conv_1e6']}, l(1e-8)={vm['l_conv_1e8']} | "
            f"ROD(1,2,5,10)=({vm['rod_checkpoints']['1.0']:.3e}, {vm['rod_checkpoints']['2.0']:.3e}, "
            f"{vm['rod_checkpoints']['5.0']:.3e}, {vm['rod_checkpoints']['10.0']:.3e}) | "
            f"|dE|={[f'{x:.3e}' for x in vm['abs_energy_errors_vs_ed']]}",
            flush=True,
        )
    _save_json(args.json_out, result)

    # 1. Group-penalty sensitivity at g=0.5
    print("\n=== 1. Group-Penalty Sensitivity at g=0.5 (lambda_grp in {0.0, 0.5, 1.0}) ===", flush=True)
    for lam in (0.0, 0.5, 1.0):
        opt_res = _optimize_cosine_plus_lbfgs(
            sys_t, omin_gids, g=0.5, lambda_group=lam
        )
        alpha_p = torch.tensor(opt_res["optimized_term_alpha"], dtype=DEFAULT_DTYPE, device=device)
        val_1e3 = _validate_long_time(sys_t, alpha_p, omin_gids, g=0.5, dt=1e-3)
        val_1e3["abs_energy_errors_vs_ed"] = [
            float(x) for x in np.abs(np.array(val_1e3["final_energies"]) - e_ed_05)
        ]
        result["lambda_sensitivity_g05"][f"{lam:.1f}"] = {
            "lambda_group": lam,
            "optimization": opt_res,
            "validation_dt_1e3": val_1e3,
        }
        rc = val_1e3["rod_checkpoints"]
        print(
            f"  lam={lam:.1f} ({opt_res['opt_time_s']:.1f}s): loss {opt_res['initial_loss']:.4f} -> "
            f"Adam {opt_res['adam_best_loss']:.4f} -> LBFGS {opt_res['final_loss']:.4f} "
            f"(last5_range={opt_res['adam_last_5_loss_range']:.4f})",
            flush=True,
        )
        print(
            f"    alpha={[round(x, 4) for x in opt_res['optimized_group_alpha_O1_to_O4']]} | "
            f"l(1e-6)={val_1e3['l_conv_1e6']}, l(1e-8)={val_1e3['l_conv_1e8']}",
            flush=True,
        )
        print(
            f"    ROD(1,2,5,10)=({rc.get('1.0', float('nan')):.3e}, {rc.get('2.0', float('nan')):.3e}, "
            f"{rc.get('5.0', float('nan')):.3e}, {rc.get('10.0', float('nan')):.3e}) | "
            f"|dE|={[f'{x:.3e}' for x in val_1e3['abs_energy_errors_vs_ed']]}",
            flush=True,
        )
        print(
            f"    per-group(l=5.0)={[f'{x:.2e}' for x in val_1e3['per_group_checkpoints'].get('5.0', [])]} | "
            f"(l=10.0)={[f'{x:.2e}' for x in val_1e3['per_group_checkpoints'].get('10.0', [])]}",
            flush=True,
        )
        _save_json(args.json_out, result)

    # Select best lambda_grp based on fastest l(1e-8) convergence (with finite/non-diverged guard)
    best_lam = min(
        (0.0, 0.5, 1.0),
        key=lambda l_val: (
            result["lambda_sensitivity_g05"][f"{l_val:.1f}"]["validation_dt_1e3"]["diverged"],
            result["lambda_sensitivity_g05"][f"{l_val:.1f}"]["validation_dt_1e3"]["l_conv_1e8"]
            if result["lambda_sensitivity_g05"][f"{l_val:.1f}"]["validation_dt_1e3"]["l_conv_1e8"] is not None
            else 1e9,
        ),
    )
    best_entry = result["lambda_sensitivity_g05"][f"{best_lam:.1f}"]
    best_alpha_p_05 = torch.tensor(
        best_entry["optimization"]["optimized_term_alpha"], dtype=DEFAULT_DTYPE, device=device
    )

    # 2. Step-size halving validation (dt=5e-4) for best candidate at g=0.5
    print(f"\n=== 2. Step-Size Halving Validation at g=0.5 (best lambda_grp={best_lam:.1f}) ===", flush=True)
    t_sh = time.perf_counter()
    val_5e4_05 = _validate_long_time(sys_t, best_alpha_p_05, omin_gids, g=0.5, dt=5e-4)
    val_5e4_05["abs_energy_errors_vs_ed"] = [
        float(x) for x in np.abs(np.array(val_5e4_05["final_energies"]) - e_ed_05)
    ]
    v1 = best_entry["validation_dt_1e3"]
    de_step_05 = [
        float(abs(a - b)) for a, b in zip(v1["final_energies"], val_5e4_05["final_energies"])
    ]
    drod_step_05 = {
        k: float(abs(v1["rod_checkpoints"][k] - val_5e4_05["rod_checkpoints"][k]))
        for k in ("1.0", "2.0", "5.0", "10.0")
    }
    result["best_candidate"] = {
        "selected_lambda_group": best_lam,
        "validation_dt_5e4_g05": val_5e4_05,
        "step_halving_time_s": time.perf_counter() - t_sh,
        "max_abs_energy_diff_dt1e3_vs_5e4": max(de_step_05),
        "abs_energy_diff_dt1e3_vs_5e4": de_step_05,
        "abs_rod_diff_dt1e3_vs_5e4": drod_step_05,
        "dl_conv_1e6": abs(v1["l_conv_1e6"] - val_5e4_05["l_conv_1e6"]),
        "dl_conv_1e8": abs(v1["l_conv_1e8"] - val_5e4_05["l_conv_1e8"]),
    }
    print(
        f"  g=0.5 dt=5e-4 ({result['best_candidate']['step_halving_time_s']:.1f}s): "
        f"l(1e-6)={val_5e4_05['l_conv_1e6']} (diff={result['best_candidate']['dl_conv_1e6']:.4f}), "
        f"l(1e-8)={val_5e4_05['l_conv_1e8']} (diff={result['best_candidate']['dl_conv_1e8']:.4f}) | "
        f"max |dE_step|={max(de_step_05):.3e}",
        flush=True,
    )
    _save_json(args.json_out, result)

    # 3. Alternative initialization check at g=0.5 for best lambda_grp
    print(f"\n=== 3. Alternative Initialization Check at g=0.5 (lambda_grp={best_lam:.1f}) ===", flush=True)
    alt_u0 = [0.20, -0.15, 0.10]
    alt_opt = _optimize_cosine_plus_lbfgs(
        sys_t, omin_gids, g=0.5, lambda_group=best_lam, initial_u=alt_u0
    )
    alt_alpha_p = torch.tensor(alt_opt["optimized_term_alpha"], dtype=DEFAULT_DTYPE, device=device)
    alt_val = _validate_long_time(sys_t, alt_alpha_p, omin_gids, g=0.5, dt=1e-3)
    alt_val["abs_energy_errors_vs_ed"] = [
        float(x) for x in np.abs(np.array(alt_val["final_energies"]) - e_ed_05)
    ]
    alpha_diff = [
        float(abs(a - b))
        for a, b in zip(
            best_entry["optimization"]["optimized_group_alpha_O1_to_O4"],
            alt_opt["optimized_group_alpha_O1_to_O4"],
        )
    ]
    result["alt_init_check_g05"] = {
        "lambda_group": best_lam,
        "optimization": alt_opt,
        "validation_dt_1e3": alt_val,
        "max_abs_group_alpha_diff_vs_mku_init": max(alpha_diff),
        "abs_group_alpha_diff_vs_mku_init": alpha_diff,
    }
    print(
        f"  Alt init u={alt_u0} ({alt_opt['opt_time_s']:.1f}s): loss {alt_opt['initial_loss']:.4f} -> "
        f"{alt_opt['final_loss']:.4f} | alpha={[round(x, 4) for x in alt_opt['optimized_group_alpha_O1_to_O4']]} "
        f"(max |d_alpha| vs MKU-init = {max(alpha_diff):.4e})",
        flush=True,
    )
    print(
        f"    l(1e-6)={alt_val['l_conv_1e6']}, l(1e-8)={alt_val['l_conv_1e8']} | "
        f"|dE|={[f'{x:.3e}' for x in alt_val['abs_energy_errors_vs_ed']]}",
        flush=True,
    )
    _save_json(args.json_out, result)

    # 4. Run best candidate at g=1.0 with both dt=1e-3 and dt=5e-4
    print(f"\n=== 4. Best Candidate at g=1.0 (lambda_grp={best_lam:.1f}, dt=1e-3 & dt=5e-4) ===", flush=True)
    opt_10 = _optimize_cosine_plus_lbfgs(sys_t, omin_gids, g=1.0, lambda_group=best_lam)
    alpha_p_10 = torch.tensor(opt_10["optimized_term_alpha"], dtype=DEFAULT_DTYPE, device=device)
    val_10_1e3 = _validate_long_time(sys_t, alpha_p_10, omin_gids, g=1.0, dt=1e-3)
    val_10_1e3["abs_energy_errors_vs_ed"] = [
        float(x) for x in np.abs(np.array(val_10_1e3["final_energies"]) - e_ed_10)
    ]
    val_10_5e4 = _validate_long_time(sys_t, alpha_p_10, omin_gids, g=1.0, dt=5e-4)
    val_10_5e4["abs_energy_errors_vs_ed"] = [
        float(x) for x in np.abs(np.array(val_10_5e4["final_energies"]) - e_ed_10)
    ]
    de_step_10 = [
        float(abs(a - b)) for a, b in zip(val_10_1e3["final_energies"], val_10_5e4["final_energies"])
    ]
    result["g1_best_candidate"] = {
        "lambda_group": best_lam,
        "optimization": opt_10,
        "validation_dt_1e3": val_10_1e3,
        "validation_dt_5e4": val_10_5e4,
        "max_abs_energy_diff_dt1e3_vs_5e4": max(de_step_10),
        "abs_energy_diff_dt1e3_vs_5e4": de_step_10,
        "dl_conv_1e6": abs(val_10_1e3["l_conv_1e6"] - val_10_5e4["l_conv_1e6"]),
        "dl_conv_1e8": abs(val_10_1e3["l_conv_1e8"] - val_10_5e4["l_conv_1e8"]),
    }
    rc10 = val_10_1e3["rod_checkpoints"]
    print(
        f"  g=1.0 ({opt_10['opt_time_s']:.1f}s): loss {opt_10['initial_loss']:.4f} -> "
        f"Adam {opt_10['adam_best_loss']:.4f} -> LBFGS {opt_10['final_loss']:.4f} "
        f"(last5_range={opt_10['adam_last_5_loss_range']:.4f})",
        flush=True,
    )
    print(
        f"    alpha={[round(x, 4) for x in opt_10['optimized_group_alpha_O1_to_O4']]} | "
        f"dt=1e-3: l(1e-6)={val_10_1e3['l_conv_1e6']}, l(1e-8)={val_10_1e3['l_conv_1e8']} | "
        f"dt=5e-4: l(1e-6)={val_10_5e4['l_conv_1e6']}, l(1e-8)={val_10_5e4['l_conv_1e8']}",
        flush=True,
    )
    print(
        f"    ROD(1,2,5,10)=({rc10['1.0']:.3e}, {rc10['2.0']:.3e}, {rc10['5.0']:.3e}, {rc10['10.0']:.3e}) | "
        f"|dE|={[f'{x:.3e}' for x in val_10_1e3['abs_energy_errors_vs_ed']]} | "
        f"max |dE_step|={max(de_step_10):.3e}",
        flush=True,
    )

    _, peak_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    proc_mem = _read_proc_memory_mb()
    total_s = time.perf_counter() - t_total
    result["performance"] = {
        "total_time_s": total_s,
        "tracemalloc_peak_mb": peak_py / (1024.0 * 1024.0),
        **proc_mem,
    }
    _save_json(args.json_out, result)
    print(
        f"\nDone in {total_s:.1f}s | tracemalloc peak={peak_py/(1024*1024):.2f} MB | {proc_mem}",
        flush=True,
    )
    print(f"Saved: {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
