#!/usr/bin/env python3
"""Targeted Milestone 3A Track A Diagnostics (Tasks 1, 2, 3).

Runs compact, unbuffered, per-case experiments and updates a single JSON file
incrementally so no completed work is lost on interruption.

Sub-commands (--task):
  task1_g1_val     : Long-time validation of independent alpha*_alt(1.0).
  task2_g2_diag    : Pinpoint g=2.0 ALT-init blow-up across dt and run controlled
                     g=2.0 smaller-step (dt=2e-3, 1e-3) optimization & validation.
  task3_log_sweep  : Compare logarithmic vs. linear Track A objective across
                     g in {0.1, 0.5, 1.0, 2.0} (one coupling at a time via --g)
                     plus regularization sensitivity at g=0.5.

Usage (from ML_CUT_AHO/):
    .venv/bin/python -u scripts/run_track_a_diagnostics.py --task task1_g1_val
    .venv/bin/python -u scripts/run_track_a_diagnostics.py --task task3_log_sweep --g 0.1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mlcut_aho.bridge import ensure_reference_importable
from mlcut_aho.optimize import (
    TrackAConfig,
    ZeroMeanSoftmaxGenerator,
    optimize_track_a,
    validate_long_time_no_grad,
)
from mlcut_aho.torch_cut import (
    DEFAULT_DTYPE,
    TorchCUTSystem,
    compute_rod_weighted_torch,
    evaluate_tensor_rhs_torch,
    resolve_device,
)

DEFAULT_JSON = PROJECT_ROOT / "docs" / "track_a_diagnostics_results.json"
PREV_JSON = PROJECT_ROOT / "docs" / "track_a_validation_results.json"


def _load_json(path: Path) -> dict[str, Any]:
    if path.is_file():
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
        fh.write("\n")


def _pack_val(v: Any, e_ed: np.ndarray) -> dict[str, Any]:
    e_arr = np.array(v.final_energies, dtype=np.float64)
    return {
        "alpha": list(v.alpha),
        "dt": v.dt,
        "l_max": v.l_max,
        "finite": v.finite,
        "diverged": v.diverged,
        "rod_checkpoints": {str(k): val for k, val in v.rod_checkpoints.items()},
        "l_conv_1e6": v.l_conv_1e6,
        "l_conv_1e8": v.l_conv_1e8,
        "per_channel_abs_at_l1": list(v.per_channel_abs_at_l1),
        "per_channel_abs_final": list(v.per_channel_abs_final),
        "final_energies": list(v.final_energies),
        "abs_energy_errors_vs_ed": [float(x) for x in np.abs(e_arr - e_ed)],
    }


def _pack_opt(res: Any) -> dict[str, Any]:
    return {
        "objective_mode": res.config.objective_mode,
        "dt": res.config.dt,
        "n_steps": res.config.n_steps,
        "lambda_reg": res.config.lambda_reg,
        "initial_loss": res.initial_loss,
        "final_loss": res.final_loss,
        "initial_rod_final": res.initial_rod_final,
        "optimized_rod_final": res.optimized_rod_final,
        "optimized_u": list(res.optimized_u),
        "optimized_alpha": list(res.optimized_alpha),
        "initial_grad_inf": res.history[0].grad_norm_inf,
        "final_grad_inf": res.history[-1].grad_norm_inf,
        "iterations": res.history[-1].iteration,
        "converged": res.converged,
        "status": res.status_message,
    }


def run_task1_g1_val(system: TorchCUTSystem, out_path: Path) -> None:
    prev = _load_json(PREV_JSON)
    g1 = prev["couplings"]["1.0"]
    alpha_alt = g1["opt_alt_init"]["optimized_alpha"]
    e_ed = np.array(g1["ed_energies"], dtype=np.float64)

    t0 = time.perf_counter()
    val = validate_long_time_no_grad(system, alpha_alt, g=1.0, omega=1.0, dt=1e-3, l_max=10.0)
    elapsed = time.perf_counter() - t0

    step_diff = abs(val.rod_checkpoints[1.0] - float(np.sqrt(g1["opt_alt_init"]["final_loss"]) * g1["validation_mku"]["rod_checkpoints"]["0.0"]))
    packed = _pack_val(val, e_ed)
    packed["step_size_diff_l1"] = step_diff
    packed["elapsed_s"] = elapsed

    data = _load_json(out_path)
    data["task1_g1_independent_alt_validation"] = packed
    _save_json(out_path, data)

    print(f"[Task 1] Done in {elapsed:.1f}s | alpha*_alt(1.0) = {[round(x, 6) for x in alpha_alt]}", flush=True)
    print(f"  ROD(1,2,5,10) = ({val.rod_checkpoints[1.0]:.4e}, {val.rod_checkpoints[2.0]:.4e}, {val.rod_checkpoints[5.0]:.4e}, {val.rod_checkpoints[10.0]:.4e})", flush=True)
    print(f"  l(1e-6) = {val.l_conv_1e6}, l(1e-8) = {val.l_conv_1e8} | step_diff(l=1) = {step_diff:.3e}", flush=True)
    print(f"  |dE| vs ED = {[f'{x:.3e}' for x in packed['abs_energy_errors_vs_ed']]}", flush=True)


def run_task2_g2_diag(system: TorchCUTSystem, out_path: Path, dt_opt: float) -> None:
    prev = _load_json(PREV_JSON)
    g2 = prev["couplings"]["2.0"]
    e_ed = np.array(g2["ed_energies"], dtype=np.float64)
    u_transfer = tuple(prev["couplings"]["0.5"]["opt_mku_init"]["optimized_u"])

    data = _load_json(out_path)
    t2 = data.setdefault("task2_g2_diagnostics", {})

    # 1. Exact non-finite blow-up localization across dt (run once)
    if "alt_init_blowup_trace" not in t2:
        gen = ZeroMeanSoftmaxGenerator(system, initial_u=(-0.3, 0.25))
        alpha_alt = gen.alpha().detach()
        h0 = system.initial_coefficients(g=2.0, omega=1.0)
        trace: dict[str, Any] = {
            "u": gen.u.detach().tolist(),
            "z": gen.logits().detach().tolist(),
            "alpha": alpha_alt.tolist(),
            "h0": h0.tolist(),
            "eta0": gen(h0).detach().tolist(),
            "by_dt": {},
        }
        for dt in (5e-3, 2e-3, 1e-3, 5e-4):
            n_steps = int(round(1.0 / dt))
            y = h0.clone()
            dt_t = torch.tensor(dt, dtype=DEFAULT_DTYPE, device=system.device)
            first_bad = None
            max_rod = float(compute_rod_weighted_torch(system, y).item())
            max_rod_ell = 0.0
            for step in range(1, n_steps + 1):
                ell_val = (step - 1) * dt
                k1 = evaluate_tensor_rhs_torch(system.d_tilde, alpha_alt * y.index_select(-1, system.off_diagonal_indices), y)
                y2 = y + 0.5 * dt_t * k1
                k2 = evaluate_tensor_rhs_torch(system.d_tilde, alpha_alt * y2.index_select(-1, system.off_diagonal_indices), y2)
                y3 = y + 0.5 * dt_t * k2
                k3 = evaluate_tensor_rhs_torch(system.d_tilde, alpha_alt * y3.index_select(-1, system.off_diagonal_indices), y3)
                y4 = y + dt_t * k3
                k4 = evaluate_tensor_rhs_torch(system.d_tilde, alpha_alt * y4.index_select(-1, system.off_diagonal_indices), y4)
                y_next = y + (dt_t / 6.0) * (k1 + 2.0 * (k2 + k3) + k4)
                for sname, st in (("k1", k1), ("y2", y2), ("k2", k2), ("y3", y3), ("k3", k3), ("y4", y4), ("k4", k4), ("y_next", y_next)):
                    if not bool(torch.all(torch.isfinite(st)).item()):
                        first_bad = {
                            "step": step,
                            "ell": ell_val,
                            "stage": sname,
                            "prev_y": [float(v) for v in y.tolist()],
                            "max_rod_before": max_rod,
                            "max_rod_ell": max_rod_ell,
                        }
                        break
                if first_bad is not None:
                    break
                y = y_next
                r = float(compute_rod_weighted_torch(system, y).item())
                if r > max_rod:
                    max_rod = r
                    max_rod_ell = step * dt
            trace["by_dt"][str(dt)] = first_bad if first_bad is not None else {"stable": True}
            print(f"[Task 2 trace] dt={dt}: {trace['by_dt'][str(dt)]}", flush=True)
        t2["alt_init_blowup_trace"] = trace
        _save_json(out_path, data)

    # 2. Controlled smaller-step optimization experiments at g=2.0 for requested dt_opt
    n_steps = int(round(1.0 / dt_opt))
    key = f"dt_{dt_opt:g}"
    runs = t2.setdefault("smaller_step_experiments", {}).setdefault(key, {})

    cases = [
        ("linear_mku_init", "linear", (0.0, 0.0)),
        ("log_mku_init", "log", (0.0, 0.0)),
        ("log_stable_indep_init", "log", (0.2, 0.2)),
        ("log_transfer_init_from_g0p5", "log", u_transfer),
    ]
    for cname, mode, init_u in cases:
        t0 = time.perf_counter()
        cfg = TrackAConfig(
            g=2.0,
            omega=1.0,
            dt=dt_opt,
            n_steps=n_steps,
            w_final=1.0,
            w_traj=0.0,
            lambda_reg=0.0,
            objective_mode=mode,
            optimizer="lbfgs",
            max_iters=25,
            lr=0.5,
            grad_tol=1e-10,
        )
        res = optimize_track_a(system, cfg, initial_u=init_u)
        elapsed = time.perf_counter() - t0
        entry = _pack_opt(res)
        entry["initial_u"] = list(init_u)
        entry["elapsed_s"] = elapsed

        # Validate long-time if finite & improved
        if np.isfinite(res.final_loss) and res.optimized_rod_final < res.initial_rod_final:
            val = validate_long_time_no_grad(
                system, res.optimized_alpha, g=2.0, omega=1.0, dt=1e-3, l_max=10.0
            )
            entry["long_time_validation"] = _pack_val(val, e_ed)
            entry["step_size_diff_l1"] = abs(val.rod_checkpoints[1.0] - res.optimized_rod_final)

        runs[cname] = entry
        _save_json(out_path, data)
        print(
            f"[Task 2 {key}] {cname} ({elapsed:.1f}s): ROD(1) {res.initial_rod_final:.3e} -> {res.optimized_rod_final:.3e} | "
            f"alpha*={[round(x, 5) for x in res.optimized_alpha]} | |grad|={res.history[-1].grad_norm_inf:.2e} | {res.status_message}",
            flush=True,
        )
        if "long_time_validation" in entry:
            lv = entry["long_time_validation"]
            print(
                f"   val(l=10,dt=1e-3): ROD(1,2,5,10)=({lv['rod_checkpoints']['1.0']:.3e}, {lv['rod_checkpoints']['2.0']:.3e}, "
                f"{lv['rod_checkpoints']['5.0']:.3e}, {lv['rod_checkpoints']['10.0']:.3e}) | l(1e-6)={lv['l_conv_1e6']}, l(1e-8)={lv['l_conv_1e8']} | "
                f"|dE|={[f'{x:.3e}' for x in lv['abs_energy_errors_vs_ed']]}",
                flush=True,
            )


def run_task3_log_coupling(system: TorchCUTSystem, out_path: Path, g: float) -> None:
    prev = _load_json(PREV_JSON)
    g_key = f"{g:.1f}"
    e_ed = np.array(prev["couplings"][g_key]["ed_energies"], dtype=np.float64)

    data = _load_json(out_path)
    t3 = data.setdefault("task3_log_objective_comparison", {})
    entry_g = t3.setdefault(g_key, {})

    # Identical dt=5e-3, 200 steps (l_T=1.0) to compare log vs linear baseline cleanly
    inits = [("mku_init", (0.0, 0.0)), ("alt_init", (-0.3, 0.25))]
    if g >= 2.0:
        inits.append(("stable_indep_init", (0.2, 0.2)))

    for iname, init_u in inits:
        t0 = time.perf_counter()
        cfg = TrackAConfig(
            g=g,
            omega=1.0,
            dt=5e-3,
            n_steps=200,
            w_final=1.0,
            w_traj=0.0,
            lambda_reg=0.0,
            objective_mode="log",
            optimizer="lbfgs",
            max_iters=30,
            lr=0.5,
            grad_tol=1e-10,
        )
        res = optimize_track_a(system, cfg, initial_u=init_u)
        elapsed = time.perf_counter() - t0
        packed = _pack_opt(res)
        packed["initial_u"] = list(init_u)
        packed["elapsed_s"] = elapsed

        if np.isfinite(res.final_loss) and res.optimized_rod_final < res.initial_rod_final:
            val = validate_long_time_no_grad(
                system, res.optimized_alpha, g=g, omega=1.0, dt=1e-3, l_max=10.0
            )
            packed["long_time_validation"] = _pack_val(val, e_ed)
            packed["step_size_diff_l1"] = abs(val.rod_checkpoints[1.0] - res.optimized_rod_final)

        entry_g[f"log_{iname}"] = packed
        _save_json(out_path, data)
        print(
            f"[Task 3 g={g_key}] log_{iname} ({elapsed:.1f}s): loss {res.initial_loss:.4f} -> {res.final_loss:.4f} | "
            f"ROD(1) {res.initial_rod_final:.3e} -> {res.optimized_rod_final:.3e} | "
            f"alpha*={[round(x, 5) for x in res.optimized_alpha]} | |grad|={res.history[-1].grad_norm_inf:.2e} | {res.status_message}",
            flush=True,
        )
        if "long_time_validation" in packed:
            lv = packed["long_time_validation"]
            print(
                f"   val(l=10,dt=1e-3): ROD(1,2,5,10)=({lv['rod_checkpoints']['1.0']:.3e}, {lv['rod_checkpoints']['2.0']:.3e}, "
                f"{lv['rod_checkpoints']['5.0']:.3e}, {lv['rod_checkpoints']['10.0']:.3e}) | l(1e-6)={lv['l_conv_1e6']}, l(1e-8)={lv['l_conv_1e8']} | "
                f"|dE|={[f'{x:.3e}' for x in lv['abs_energy_errors_vs_ed']]}",
                flush=True,
            )

    # Regularization comparison at g=0.5 (linear vs log at lambda_reg = 1e-4 and 1e-1)
    if abs(g - 0.5) < 1e-12:
        reg_comp: dict[str, Any] = {}
        for mode in ("linear", "log"):
            for lreg in (1e-4, 1e-1):
                cfg = TrackAConfig(
                    g=0.5,
                    omega=1.0,
                    dt=5e-3,
                    n_steps=200,
                    w_final=1.0,
                    w_traj=0.0,
                    lambda_reg=lreg,
                    objective_mode=mode,
                    optimizer="lbfgs",
                    max_iters=30,
                    lr=0.5,
                    grad_tol=1e-10,
                )
                res = optimize_track_a(system, cfg, initial_u=(0.0, 0.0))
                reg_comp[f"{mode}_reg_{lreg:g}"] = _pack_opt(res)
                print(
                    f"[Task 3 reg g=0.5] {mode} lambda_reg={lreg:g}: ROD(1)={res.optimized_rod_final:.4e}, "
                    f"alpha*={[round(x, 5) for x in res.optimized_alpha]}",
                    flush=True,
                )
        t3["regularization_comparison_g0p5"] = reg_comp
        _save_json(out_path, data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run targeted Milestone 3A Track A diagnostics.")
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        choices=("task1_g1_val", "task2_g2_diag", "task3_log_sweep"),
    )
    parser.add_argument("--g", type=float, default=0.5, help="Coupling g for task3_log_sweep.")
    parser.add_argument("--dt", type=float, default=2e-3, help="Step size dt for task2_g2_diag.")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON)
    args = parser.parse_args()

    device = resolve_device(args.device)
    system = TorchCUTSystem.from_directory(PROJECT_ROOT / "data" / "reference" / "degree4", device=device)

    if args.task == "task1_g1_val":
        run_task1_g1_val(system, args.json_out)
    elif args.task == "task2_g2_diag":
        run_task2_g2_diag(system, args.json_out, dt_opt=args.dt)
    elif args.task == "task3_log_sweep":
        run_task3_log_coupling(system, args.json_out, g=args.g)


if __name__ == "__main__":
    main()
