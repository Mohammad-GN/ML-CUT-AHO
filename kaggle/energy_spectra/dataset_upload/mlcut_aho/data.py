"""Standalone loader and container for exported CUT algebraic tensors and metadata.

This module depends ONLY on the Python standard library and NumPy; it does not
import ``anharmonic_cut`` so downstream differentiable implementations (e.g. PyTorch)
can consume the exported artifacts independently.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class ExportedCUTSystem:
    """Immutable container for an exported truncated CUT algebraic system.

    Attributes
    ----------
    d_tilde:
        Exact commutator tensor ``D_tilde[k, p, c]`` of shape ``(N, P, N)``
        (``float64``) defined by ``[B_p, A_c] = sum_k D_tilde[k, p, c] A_k``.
    d_tilde_num, d_tilde_den:
        Exact rational numerators and denominators of ``D_tilde`` (``int64``).
    c0_unit, c1_unit:
        Initial Hamiltonian unit coefficient vectors of shape ``(N,)`` (``float64``)
        such that ``h(0) = omega * c0_unit + (g / omega**2) * c1_unit``.
    orbit_weights:
        Symmetry orbit weights ``w_k`` of shape ``(N,)`` (``float64``).
    off_diagonal_indices:
        Hamiltonian basis indices ``i_p`` of shape ``(P,)`` (``int64``) matching
        each anti-Hermitian generator basis operator ``B_p``.
    off_diagonal_weights:
        Orbit weights ``w_{i_p}`` of shape ``(P,)`` (``float64``) for ROD norms.
    diagonal_indices:
        Hamiltonian basis indices of diagonal operators ``(a†)^k a^k`` sorted by ``k``.
    diagonal_orders:
        Corresponding normal-ordered powers ``k`` for ``diagonal_indices``.
    monomial_m, monomial_n:
        Creation and annihilation powers ``(m_k, n_k)`` for each Hamiltonian basis element.
    generator_m, generator_n:
        Creation and annihilation powers ``(m_p, n_p)`` for each generator basis element.
    metadata:
        Parsed JSON metadata dictionary from ``basis_metadata.json``.
    """

    d_tilde: np.ndarray
    d_tilde_num: np.ndarray
    d_tilde_den: np.ndarray
    c0_unit: np.ndarray
    c1_unit: np.ndarray
    orbit_weights: np.ndarray
    off_diagonal_indices: np.ndarray
    off_diagonal_weights: np.ndarray
    diagonal_indices: np.ndarray
    diagonal_orders: np.ndarray
    monomial_m: np.ndarray
    monomial_n: np.ndarray
    generator_m: np.ndarray
    generator_n: np.ndarray
    metadata: Mapping[str, Any]

    @property
    def num_operators(self) -> int:
        return int(self.d_tilde.shape[0])

    @property
    def num_generators(self) -> int:
        return int(self.d_tilde.shape[1])

    def initial_coefficients(self, g: float, omega: float = 1.0) -> np.ndarray:
        """Compute bare Hamiltonian coefficient vector ``h(0)`` at ``(g, omega)``."""
        w = float(omega)
        if w <= 0.0 or not np.isfinite(w):
            raise ValueError(f"omega must be finite and > 0, got {omega!r}.")
        g_val = float(g)
        if g_val < 0.0 or not np.isfinite(g_val):
            raise ValueError(f"g must be finite and >= 0, got {g!r}.")
        return self.c0_unit * w + self.c1_unit * (g_val / (w * w))


def load_exported_system(data_dir: str | Path) -> ExportedCUTSystem:
    """Load an exported CUT system from ``data_dir``.

    Expects ``commutator_tensor.npz``, ``model_coefficients.npz``, and
    ``basis_metadata.json`` inside ``data_dir``.
    """
    root = Path(data_dir)
    tensor_path = root / "commutator_tensor.npz"
    model_path = root / "model_coefficients.npz"
    meta_path = root / "basis_metadata.json"

    for p in (tensor_path, model_path, meta_path):
        if not p.is_file():
            raise FileNotFoundError(f"Expected exported file not found: {p}")

    with np.load(tensor_path) as t_npz:
        d_tilde = np.array(t_npz["D_tilde"], dtype=np.float64)
        d_tilde_num = np.array(t_npz["D_tilde_num"], dtype=np.int64)
        d_tilde_den = np.array(t_npz["D_tilde_den"], dtype=np.int64)

    with np.load(model_path) as m_npz:
        c0_unit = np.array(m_npz["c0_unit"], dtype=np.float64)
        c1_unit = np.array(m_npz["c1_unit"], dtype=np.float64)
        orbit_weights = np.array(m_npz["orbit_weights"], dtype=np.float64)
        off_diagonal_indices = np.array(m_npz["off_diagonal_indices"], dtype=np.int64)
        off_diagonal_weights = np.array(m_npz["off_diagonal_weights"], dtype=np.float64)
        diagonal_indices = np.array(m_npz["diagonal_indices"], dtype=np.int64)
        diagonal_orders = np.array(m_npz["diagonal_orders"], dtype=np.int64)
        monomial_m = np.array(m_npz["monomial_m"], dtype=np.int64)
        monomial_n = np.array(m_npz["monomial_n"], dtype=np.int64)
        generator_m = np.array(m_npz["generator_m"], dtype=np.int64)
        generator_n = np.array(m_npz["generator_n"], dtype=np.int64)

    with meta_path.open("r", encoding="utf-8") as fh:
        metadata = json.load(fh)

    n_ops, n_gen, n_ops_2 = d_tilde.shape
    if n_ops != n_ops_2:
        raise ValueError(f"D_tilde must have shape (N, P, N), got {d_tilde.shape}.")
    if c0_unit.shape != (n_ops,) or c1_unit.shape != (n_ops,):
        raise ValueError("c0_unit and c1_unit must have shape (N,).")
    if off_diagonal_indices.shape != (n_gen,):
        raise ValueError("off_diagonal_indices must have shape (P,).")

    return ExportedCUTSystem(
        d_tilde=d_tilde,
        d_tilde_num=d_tilde_num,
        d_tilde_den=d_tilde_den,
        c0_unit=c0_unit,
        c1_unit=c1_unit,
        orbit_weights=orbit_weights,
        off_diagonal_indices=off_diagonal_indices,
        off_diagonal_weights=off_diagonal_weights,
        diagonal_indices=diagonal_indices,
        diagonal_orders=diagonal_orders,
        monomial_m=monomial_m,
        monomial_n=monomial_n,
        generator_m=generator_m,
        generator_n=generator_n,
        metadata=metadata,
    )
