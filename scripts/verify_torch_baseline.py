#!/usr/bin/env python3
"""Verify the differentiable PyTorch MKU-CUT baseline on CPU or CUDA.

Usage (from ML_CUT_AHO/):
    .venv/bin/python scripts/verify_torch_baseline.py --device auto
    .venv/bin/python scripts/verify_torch_baseline.py --device cpu
    .venv/bin/python scripts/verify_torch_baseline.py --device cuda
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mlcut_aho.data import load_exported_system
from mlcut_aho.rhs import (
    compute_diagonal_energies,
    compute_rod_weighted,
    integrate_rk4,
)
from mlcut_aho.torch_cut import (
    DEFAULT_DTYPE,
    TorchCUTSystem,
    compute_diagonal_energies_torch,
    compute_rod_squared_weighted_torch,
    compute_rod_weighted_torch,
    integrate_rk4_torch,
    resolve_device,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify differentiable PyTorch MKU-CUT baseline against NumPy reference."
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Execution device: 'auto', 'cpu', 'cuda', or 'cuda:<index>'.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "reference" / "degree4",
        help="Path to exported CUT tensor directory.",
    )
    parser.add_argument("--g", type=float, default=0.5, help="Quartic coupling g.")
    parser.add_argument("--omega", type=float, default=1.0, help="Harmonic frequency omega.")
    parser.add_argument("--dt", type=float, default=1e-3, help="Fixed RK4 step size.")
    parser.add_argument("--steps", type=int, default=500, help="Number of RK4 steps.")
    args = parser.parse_args()

    device = resolve_device(args.device)
    exported = load_exported_system(args.data_dir)
    torch_sys = TorchCUTSystem(exported, device=device)

    # 1. Forward trajectory comparison against NumPy reference
    h0_np = exported.initial_coefficients(g=args.g, omega=args.omega)
    _, traj_np = integrate_rk4(exported, h0_np, dt=args.dt, n_steps=args.steps)

    h0_t = torch_sys.initial_coefficients(g=args.g, omega=args.omega)
    _, traj_t = integrate_rk4_torch(
        torch_sys, h0_t, dt=args.dt, n_steps=args.steps, return_trajectory=True
    )

    traj_diff = float(np.max(np.abs(traj_t.detach().cpu().numpy() - traj_np)))
    rod_np = compute_rod_weighted(exported, traj_np[-1])
    rod_t = float(compute_rod_weighted_torch(torch_sys, traj_t[-1]).detach().cpu().item())
    e_np = compute_diagonal_energies(exported, traj_np[-1], (0, 1, 2))
    e_t = compute_diagonal_energies_torch(torch_sys, traj_t[-1], (0, 1, 2)).detach().cpu().numpy()

    # 2. Short multi-step autograd check wrt generator scaling coefficients
    alpha = torch.ones(
        torch_sys.num_generators, dtype=DEFAULT_DTYPE, device=device, requires_grad=True
    )

    def scaled_mku(y: torch.Tensor, ell: torch.Tensor) -> torch.Tensor:
        del ell
        return alpha * y.index_select(-1, torch_sys.off_diagonal_indices)

    _, h_short = integrate_rk4_torch(
        torch_sys, h0_t, dt=args.dt, n_steps=50, generator_fn=scaled_mku
    )
    loss = compute_rod_squared_weighted_torch(torch_sys, h_short)
    loss.backward()
    assert alpha.grad is not None

    print("PyTorch MKU-CUT Baseline Verification")
    print(f"  PyTorch version  : {torch.__version__}")
    print(f"  Selected device  : {device} (CUDA available: {torch.cuda.is_available()})")
    print(f"  Dtype            : {torch_sys.dtype}")
    print(f"  Trajectory diff  : max |h_torch - h_numpy| = {traj_diff:.3e} ({args.steps} steps)")
    print(f"  ROD_w diff       : |ROD_torch - ROD_numpy| = {abs(rod_t - rod_np):.3e}")
    print(f"  E(0,1,2) diff    : max |E_torch - E_numpy| = {float(np.max(np.abs(e_t - e_np))):.3e}")
    print(f"  Autograd (50 st) : d(ROD^2)/d(alpha) = {alpha.grad.detach().cpu().tolist()}")


if __name__ == "__main__":
    main()
