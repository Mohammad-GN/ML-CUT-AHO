"""Standalone NumPy reference evaluators for the tensor-based CUT flow equation.

Implements:
    dh_k / dl = sum_{p, c} D_tilde[k, p, c] * eta_p(h, l) * h_c

using only the exported ``ExportedCUTSystem`` (no dependency on ``anharmonic_cut``).
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np

from mlcut_aho.data import ExportedCUTSystem

GeneratorFn = Callable[[np.ndarray, float], np.ndarray]


def evaluate_mku_eta(
    system: ExportedCUTSystem, h: np.ndarray, ell: float = 0.0
) -> np.ndarray:
    """Evaluate standard MKU generator coefficients ``eta_p(h) = h[i_p]``."""
    del ell  # MKU is autonomous
    return h[system.off_diagonal_indices]


def evaluate_tensor_rhs(
    d_tilde: np.ndarray, eta: np.ndarray, h: np.ndarray
) -> np.ndarray:
    """Evaluate ``dh_k/dl = sum_{p,c} D_tilde[k, p, c] * eta[p] * h[c]``."""
    return np.einsum("kpc,p,c->k", d_tilde, eta, h)


def compute_rod_weighted(system: ExportedCUTSystem, h: np.ndarray) -> float:
    """Orbit-weighted Residual Off-Diagonality: sqrt(sum_p w_{i_p} * h_{i_p}^2)."""
    vals = h[system.off_diagonal_indices]
    return math.sqrt(float(np.dot(system.off_diagonal_weights, vals * vals)))


def compute_rod_rep(system: ExportedCUTSystem, h: np.ndarray) -> float:
    """Representative Residual Off-Diagonality: sqrt(sum_p h_{i_p}^2)."""
    vals = h[system.off_diagonal_indices]
    return math.sqrt(float(np.dot(vals, vals)))


def compute_diagonal_energies(
    system: ExportedCUTSystem, h: np.ndarray, levels: Sequence[int]
) -> np.ndarray:
    """Compute diagonal Fock-state expectation values ``<n| H_eff |n>``."""
    energies = np.empty(len(levels), dtype=np.float64)
    for idx, n in enumerate(levels):
        total = 0.0
        for op_idx, k in zip(system.diagonal_indices, system.diagonal_orders):
            k_int = int(k)
            if k_int <= n:
                total += float(h[int(op_idx)]) * float(math.perm(n, k_int))
        energies[idx] = total
    return energies


def rk4_step(
    system: ExportedCUTSystem,
    h: np.ndarray,
    ell: float,
    dt: float,
    generator_fn: GeneratorFn | None = None,
) -> np.ndarray:
    """Advance ``dh/dl = [eta(h, l), h]`` by one classical 4th-order RK4 step."""
    gen = (
        generator_fn
        if generator_fn is not None
        else (lambda y, l_val: evaluate_mku_eta(system, y, l_val))
    )
    d_tilde = system.d_tilde
    half_dt = 0.5 * dt

    k1 = evaluate_tensor_rhs(d_tilde, gen(h, ell), h)
    y2 = h + half_dt * k1
    k2 = evaluate_tensor_rhs(d_tilde, gen(y2, ell + half_dt), y2)
    y3 = h + half_dt * k2
    k3 = evaluate_tensor_rhs(d_tilde, gen(y3, ell + half_dt), y3)
    y4 = h + dt * k3
    k4 = evaluate_tensor_rhs(d_tilde, gen(y4, ell + dt), y4)

    return h + (dt / 6.0) * (k1 + 2.0 * (k2 + k3) + k4)


def integrate_rk4(
    system: ExportedCUTSystem,
    h0: np.ndarray,
    *,
    dt: float = 1e-3,
    n_steps: int = 1000,
    l_start: float = 0.0,
    generator_fn: GeneratorFn | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate a fixed-step RK4 reference trajectory.

    Returns ``(ell_grid, trajectory)`` with shapes ``(n_steps + 1,)`` and
    ``(n_steps + 1, N)``.
    """
    y = np.array(h0, dtype=np.float64, copy=True)
    ell_grid = l_start + np.arange(n_steps + 1, dtype=np.float64) * dt
    traj = np.empty((n_steps + 1, y.shape[0]), dtype=np.float64)
    traj[0] = y

    for step in range(n_steps):
        y = rk4_step(system, y, float(ell_grid[step]), dt, generator_fn=generator_fn)
        traj[step + 1] = y

    return ell_grid, traj
