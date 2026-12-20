#!/usr/bin/env python3
"""Reproducible Milestone 3A (Track A) pilot experiment at g=0.5, omega=1.0.

Usage (from ML_CUT_AHO/):
    .venv/bin/python scripts/run_track_a_pilot.py --device cpu
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mlcut_aho.optimize import (
    TrackAConfig,
    optimize_track_a,
    validate_long_time_no_grad,
)
from mlcut_aho.torch_cut import TorchCUTSystem, resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Track A unsupervised convergence optimization pilot at g=0.5, omega=1.0."
    )
    parser.add_argument("--device", type=str, default="auto", help="'auto', 'cpu', or 'cuda'.")
    parser.add_argument("--dt", type=float, default=5e-3, help="Optimization RK4 step size.")
    parser.add_argument("--steps", type=int, default=200, help="Optimization RK4 step count (l_T = dt * steps).")
    parser.add_argument("--w-traj", type=float, default=0.1, help="Trajectory-average ROD^2 weight.")
    parser.add_argument("--lambda-reg", type=float, default=0.0, help="Regularization weight on ||alpha - 1||^2.")
    parser.add_argument("--optimizer", type=str, default="lbfgs", choices=("lbfgs", "adam"))
    parser.add_argument("--max-iters", type=int, default=30)
    args = parser.parse_args()

    device = resolve_device(args.device)
    data_dir = PROJECT_ROOT / "data" / "reference" / "degree4"
    system = TorchCUTSystem.from_directory(data_dir, device=device)

    cfg = TrackAConfig(
        g=0.5,
        omega=1.0,
        dt=args.dt,
        n_steps=args.steps,
        w_final=1.0,
        w_traj=args.w_traj,
        lambda_reg=args.lambda_reg,
        optimizer=args.optimizer,
        max_iters=args.max_iters,
        lr=0.5 if args.optimizer == "lbfgs" else 0.05,
    )

    t0 = time.perf_counter()
    res = optimize_track_a(system, cfg)
    t_opt = time.perf_counter() - t0

    print("=== Milestone 3A — Track A Pilot (g=0.5, omega=1.0) ===")
    print(f"Device: {device} | Horizon: l_T={cfg.dt * cfg.n_steps:.3f} (dt={cfg.dt}, steps={cfg.n_steps})")
    print(f"Weights: w_final={cfg.w_final}, w_traj={cfg.w_traj}, lambda_reg={cfg.lambda_reg}")
    print(f"Optimizer: {cfg.optimizer} | Status: {res.status_message} | Time: {t_opt:.3f}s")
    print(f"Initial (MKU) loss : {res.initial_loss:.8e} | ROD_w(l_T) = {res.initial_rod_final:.8e}")
    print(f"Optimized     loss : {res.final_loss:.8e} | ROD_w(l_T) = {res.optimized_rod_final:.8e}")
    print(f"Optimized u        : {[round(x, 8) for x in res.optimized_u]}")
    print(f"Optimized alpha    : {[round(x, 8) for x in res.optimized_alpha]} (mean={sum(res.optimized_alpha)/3:.15f})")
    print("\nObjective evolution (selected iterations):")
    for entry in res.history:
        if entry.iteration <= 5 or entry.iteration == res.history[-1].iteration or entry.iteration % 5 == 0:
            print(
                f"  iter {entry.iteration:2d}: loss={entry.loss:.8e}, ROD_w(l_T)={entry.rod_final:.6e}, "
                f"|grad|_inf={entry.grad_norm_inf:.2e}, alpha={[round(a, 5) for a in entry.alpha]}"
            )

    # Separate no-grad long-time validation (dt=1e-3, l_max=10.0, 10,000 steps)
    t1 = time.perf_counter()
    val_mku = validate_long_time_no_grad(system, (1.0, 1.0, 1.0), g=0.5, omega=1.0, dt=1e-3, l_max=10.0)
    val_opt = validate_long_time_no_grad(system, res.optimized_alpha, g=0.5, omega=1.0, dt=1e-3, l_max=10.0)
    t_val = time.perf_counter() - t1

    # Step-size consistency check at l_T=1.0 (dt=5e-3 vs dt=1e-3)
    rod_l1_fine_opt = val_opt.rod_checkpoints[1.0]
    step_diff = abs(rod_l1_fine_opt - res.optimized_rod_final)

    print(f"\n=== Long-Time Validation (torch.no_grad, dt=1e-3, l_max=10.0, 10000 steps; {t_val:.3f}s) ===")
    print(f"Step-size check at l=1.0: |ROD_w(dt=1e-3) - ROD_w(dt=5e-3)| = {step_diff:.3e}")
    print("Checkpoint ROD_w comparison:")
    for ell in (0.0, 0.5, 1.0, 2.0, 5.0, 10.0):
        rm = val_mku.rod_checkpoints.get(ell, float("nan"))
        ro = val_opt.rod_checkpoints.get(ell, float("nan"))
        ratio = ro / rm if rm > 0 else float("nan")
        print(f"  l={ell:4.1f}: MKU={rm:.6e} | OPT={ro:.6e} | ratio(OPT/MKU)={ratio:.4f}")

    print(f"\nConvergence thresholds:")
    print(f"  MKU: l(ROD<1e-6)={val_mku.l_conv_1e6} | l(ROD<1e-8)={val_mku.l_conv_1e8} | diverged={val_mku.diverged}")
    print(f"  OPT: l(ROD<1e-6)={val_opt.l_conv_1e6} | l(ROD<1e-8)={val_opt.l_conv_1e8} | diverged={val_opt.diverged}")
    print(f"Per-channel |h_off| at l=1.0 : MKU={[f'{x:.3e}' for x in val_mku.per_channel_abs_at_l1]} | OPT={[f'{x:.3e}' for x in val_opt.per_channel_abs_at_l1]}")
    print(f"Per-channel |h_off| at l=10.0: MKU={[f'{x:.3e}' for x in val_mku.per_channel_abs_final]} | OPT={[f'{x:.3e}' for x in val_opt.per_channel_abs_final]}")
    print(f"Final energies E(0,1,2) at l=10.0:")
    print(f"  MKU: {[round(e, 8) for e in val_mku.final_energies]}")
    print(f"  OPT: {[round(e, 8) for e in val_opt.final_energies]}")


if __name__ == "__main__":
    main()
