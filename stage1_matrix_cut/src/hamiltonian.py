"""Exact finite-matrix quartic anharmonic oscillator (AHO) Hamiltonian and ED.

Hamiltonian convention (matching ML_CUT_AHO):
    H(0) = (1/2) p^2 + (1/2) omega^2 x^2 + g x^4
         = omega (a^dag a + 1/2) + g x^4,
with
    x = (a + a^dag) / sqrt(2 omega),   p = -i sqrt(omega / 2) (a - a^dag).
"""

from __future__ import annotations

from typing import Any

import numpy as np


DEFAULT_ED_CUTOFFS: tuple[int, ...] = (20, 40, 60, 80, 100, 120, 140)


def build_aho_hamiltonian(n_cut: int, g: float, omega: float = 1.0) -> np.ndarray:
    """Build exact Rayleigh-Ritz projection of H(0) onto |0>, ..., |n_cut-1>.

    Uses a padded ladder space ``n_pad = n_cut + 4`` before slicing to
    ``[:n_cut, :n_cut]`` so intermediate matrix multiplications for ``x^4``
    suffer zero truncation boundary error inside the ``n_cut x n_cut`` block.
    """
    if n_cut < 1:
        raise ValueError(f"n_cut must be >= 1, got {n_cut}.")
    if omega <= 0.0 or not np.isfinite(omega):
        raise ValueError(f"omega must be finite and > 0, got {omega}.")
    if not np.isfinite(g):
        raise ValueError(f"g must be finite, got {g}.")

    n_pad = int(n_cut) + 4
    idx = np.arange(n_pad - 1, dtype=np.float64)
    off = np.sqrt((idx + 1.0) / (2.0 * float(omega)))
    x = np.diag(off, 1) + np.diag(off, -1)
    x2 = x @ x
    x4 = (x2 @ x2)[:n_cut, :n_cut]
    h0 = np.diag(float(omega) * (np.arange(n_cut, dtype=np.float64) + 0.5))
    h = h0 + float(g) * x4
    # Symmetrize to remove any 1-ulp floating-point asymmetry
    return 0.5 * (h + h.T)


def build_aho_hamiltonian_analytic(
    n_cut: int, g: float, omega: float = 1.0
) -> np.ndarray:
    """Independent closed-form matrix elements of H(0) for cross-verification.

    Matrix elements of (a + a^dag)^4 for m >= n:
      m - n = 0: 6 n^2 + 6 n + 3
      m - n = 2: (4 n + 6) sqrt((n + 1)(n + 2))
      m - n = 4: sqrt((n + 1)(n + 2)(n + 3)(n + 4))
    and H_quartic = (g / (4 omega^2)) (a + a^dag)^4.
    """
    if n_cut < 1:
        raise ValueError(f"n_cut must be >= 1, got {n_cut}.")
    if omega <= 0.0 or not np.isfinite(omega):
        raise ValueError(f"omega must be finite and > 0, got {omega}.")
    if not np.isfinite(g):
        raise ValueError(f"g must be finite, got {g}.")

    w = float(omega)
    pref = float(g) / (4.0 * w * w)
    n = np.arange(n_cut, dtype=np.float64)
    h = np.diag(w * (n + 0.5) + pref * (6.0 * n * n + 6.0 * n + 3.0))

    if n_cut > 2:
        n2 = np.arange(n_cut - 2, dtype=np.float64)
        d2 = pref * (4.0 * n2 + 6.0) * np.sqrt((n2 + 1.0) * (n2 + 2.0))
        h += np.diag(d2, 2) + np.diag(d2, -2)

    if n_cut > 4:
        n4 = np.arange(n_cut - 4, dtype=np.float64)
        d4 = pref * np.sqrt(
            (n4 + 1.0) * (n4 + 2.0) * (n4 + 3.0) * (n4 + 4.0)
        )
        h += np.diag(d4, 4) + np.diag(d4, -4)

    return h


def compute_ed_spectrum(
    n_cut: int, g: float, omega: float = 1.0, n_levels: int = 3
) -> np.ndarray:
    """Compute the lowest ``n_levels`` exact eigenvalues of H^(n_cut)(0)."""
    h = build_aho_hamiltonian(n_cut=n_cut, g=g, omega=omega)
    evals = np.linalg.eigvalsh(h)
    return evals[:n_levels].copy()


def run_ed_cutoff_convergence(
    g: float,
    omega: float = 1.0,
    cutoffs: tuple[int, ...] = DEFAULT_ED_CUTOFFS,
    tol: float = 1e-10,
    n_levels: int = 3,
    max_extend_cutoff: int = 240,
) -> dict[str, Any]:
    """Independently verify ED Fock-space cutoff convergence on a two-sided ladder.

    Selects the smallest interior cutoff N* in ``cutoffs`` such that BOTH
        max_{n<n_levels} |E_n(N*) - E_n(N* - 20)| < tol
    and
        max_{n<n_levels} |E_n(N* + 20) - E_n(N*)| < tol.
    If no interior point up to max(cutoffs) satisfies both checks, extends the
    ladder in steps of +20 up to ``max_extend_cutoff``.
    """
    ladder = sorted(set(int(c) for c in cutoffs))
    if len(ladder) < 3:
        raise ValueError("cutoffs must contain at least 3 values.")
    for a, b in zip(ladder, ladder[1:]):
        if b - a != 20:
            raise ValueError(
                f"ED cutoff ladder must have uniform spacing 20, got {a} -> {b}."
            )

    evals_by_n: dict[int, np.ndarray] = {}
    for n_cut in ladder:
        evals_by_n[n_cut] = compute_ed_spectrum(
            n_cut=n_cut, g=g, omega=omega, n_levels=n_levels
        )

    def _find_star() -> int | None:
        for i in range(1, len(ladder) - 1):
            n_lo = ladder[i - 1]
            n_mid = ladder[i]
            n_hi = ladder[i + 1]
            diff_back = float(np.max(np.abs(evals_by_n[n_mid] - evals_by_n[n_lo])))
            diff_fwd = float(np.max(np.abs(evals_by_n[n_hi] - evals_by_n[n_mid])))
            if diff_back < tol and diff_fwd < tol:
                return n_mid
        return None

    n_star = _find_star()
    extended = False
    while n_star is None and ladder[-1] + 20 <= max_extend_cutoff:
        extended = True
        nxt = ladder[-1] + 20
        ladder.append(nxt)
        evals_by_n[nxt] = compute_ed_spectrum(
            n_cut=nxt, g=g, omega=omega, n_levels=n_levels
        )
        n_star = _find_star()

    table: list[dict[str, Any]] = []
    for i, n_cut in enumerate(ladder):
        ev = evals_by_n[n_cut]
        diff_back = (
            float(np.max(np.abs(ev - evals_by_n[ladder[i - 1]])))
            if i > 0
            else None
        )
        diff_fwd = (
            float(np.max(np.abs(evals_by_n[ladder[i + 1]] - ev)))
            if i + 1 < len(ladder)
            else None
        )
        table.append(
            {
                "n_cut": n_cut,
                "energies": [float(v) for v in ev],
                "diff_backward": diff_back,
                "diff_forward": diff_fwd,
                "is_selected": (n_cut == n_star),
            }
        )

    if n_star is None:
        return {
            "g": float(g),
            "omega": float(omega),
            "tol": float(tol),
            "converged": False,
            "extended": extended,
            "n_cut_star": None,
            "n_cut_verify_upper": None,
            "energies_ed": None,
            "diff_backward_at_star": None,
            "eps_trunc": None,
            "ladder": ladder,
            "table": table,
        }

    idx_star = ladder.index(n_star)
    n_lo = ladder[idx_star - 1]
    n_hi = ladder[idx_star + 1]
    diff_back_star = float(np.max(np.abs(evals_by_n[n_star] - evals_by_n[n_lo])))
    eps_trunc = float(np.max(np.abs(evals_by_n[n_hi] - evals_by_n[n_star])))

    return {
        "g": float(g),
        "omega": float(omega),
        "tol": float(tol),
        "converged": True,
        "extended": extended,
        "n_cut_star": int(n_star),
        "n_cut_verify_lower": int(n_lo),
        "n_cut_verify_upper": int(n_hi),
        "energies_ed": [float(v) for v in evals_by_n[n_star]],
        "energies_ed_upper": [float(v) for v in evals_by_n[n_hi]],
        "diff_backward_at_star": diff_back_star,
        "eps_trunc": eps_trunc,
        "ladder": ladder,
        "table": table,
    }


def is_parity_block_diagonal(h: np.ndarray, tol: float = 0.0) -> bool:
    """Return True iff all even-odd matrix elements vanish within ``tol``."""
    n = h.shape[0]
    if n < 2:
        return False
    even_idx = np.arange(0, n, 2)
    odd_idx = np.arange(1, n, 2)
    cross = h[np.ix_(even_idx, odd_idx)]
    cross2 = h[np.ix_(odd_idx, even_idx)]
    return bool(np.max(np.abs(cross)) <= tol and np.max(np.abs(cross2)) <= tol)


def split_parity_sectors(
    h: np.ndarray, p_dim: int = 3
) -> tuple[np.ndarray, np.ndarray, int, int, np.ndarray, np.ndarray]:
    """Split a parity-conserving Hamiltonian into even and odd sectors.

    The target projector P = span{|0>, ..., |p_dim-1>} splits into:
      - even target indices: [0, 2, ...] with count p_even
      - odd target indices : [1, 3, ...] with count p_odd
    For p_dim = 3: p_even = 2 (|0>, |2>) and p_odd = 1 (|1>).
    """
    n = h.shape[0]
    even_idx = np.arange(0, n, 2)
    odd_idx = np.arange(1, n, 2)
    if not is_parity_block_diagonal(h, tol=0.0):
        raise ValueError("Matrix is not exactly parity block-diagonal.")
    p_even = int(np.sum(even_idx < p_dim))
    p_odd = int(np.sum(odd_idx < p_dim))
    he = h[np.ix_(even_idx, even_idx)].copy()
    ho = h[np.ix_(odd_idx, odd_idx)].copy()
    return he, ho, p_even, p_odd, even_idx, odd_idx


def reconstruct_from_parity(
    he: np.ndarray,
    ho: np.ndarray,
    even_idx: np.ndarray,
    odd_idx: np.ndarray,
) -> np.ndarray:
    """Reassemble full N x N matrix from even and odd parity sector blocks."""
    n = len(even_idx) + len(odd_idx)
    h = np.zeros((n, n), dtype=np.float64)
    h[np.ix_(even_idx, even_idx)] = he
    h[np.ix_(odd_idx, odd_idx)] = ho
    return h
