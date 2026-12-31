"""Approach A: Variational squeezed-oscillator reference basis for quartic AHO.

Exact conventions matching frozen stage1_matrix_cut_p0/src/hamiltonian.py:
    H = (1/2) p^2 + (1/2) omega^2 x^2 + g x^4
      = omega (a^dag a + 1/2) + g x^4,
with
    x = (a + a^dag) / sqrt(2 omega) = (a_tilde + a_tilde^dag) / sqrt(2 omega_tilde),
    p = -i sqrt(omega / 2) (a - a^dag) = -i sqrt(omega_tilde / 2) (a_tilde - a_tilde^dag).

Bogoliubov transformation (r = (1/2) ln(omega_tilde / omega)):
    a       = cosh(r) a_tilde - sinh(r) a_tilde^dag,
    a_tilde = cosh(r) a       + sinh(r) a^dag.

Exact Hamiltonian in squeezed ladder operators:
    H = ((omega_tilde^2 + omega^2) / (2 omega_tilde)) (a_tilde^dag a_tilde + 1/2)
        + ((omega^2 - omega_tilde^2) / (4 omega_tilde)) (a_tilde^2 + (a_tilde^dag)^2)
        + (g / (4 omega_tilde^2)) (a_tilde + a_tilde^dag)^4.

Variational trace over P_{omega_tilde} = span{|0~>, |1~>, |2~>}:
    T(omega_tilde) = Tr(P_{omega_tilde} H)
                   = (9/4) (omega_tilde + omega^2 / omega_tilde) + (57/4) g / omega_tilde^2.
Stationarity dT/d(omega_tilde) = 0 gives the exact depressed cubic:
    omega_tilde^3 - omega^2 * omega_tilde - (38 / 3) * g = 0,
which has a unique strictly positive root omega_tilde* > omega for every g > 0, omega > 0,
and T''(omega_tilde) > 0 for all omega_tilde > 0 (global strict convexity).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


DEFAULT_SQUEEZED_CUTOFFS: tuple[int, ...] = (20, 40, 60, 80, 100, 120, 140)


def variational_trace_p3(omega_tilde: float, g: float, omega: float = 1.0) -> float:
    """Exact analytic Tr(P_{omega_tilde} H) over {|0~>, |1~>, |2~>}."""
    wt = float(omega_tilde)
    if wt <= 0.0:
        raise ValueError(f"omega_tilde must be > 0, got {wt}.")
    w = float(omega)
    return 2.25 * (wt + (w * w) / wt) + 14.25 * float(g) / (wt * wt)


def solve_variational_omega_tilde(g: float, omega: float = 1.0) -> dict[str, Any]:
    """Solve omega_tilde^3 - omega^2 * omega_tilde - (38/3) g = 0 for unique root > 0.

    Uses exact Cardano formula followed by Newton-Raphson polish to machine precision,
    and cross-checks against direct trace evaluation and strong-coupling asymptotics.
    """
    w = float(omega)
    gv = float(g)
    if w <= 0.0 or not np.isfinite(w):
        raise ValueError(f"omega must be finite and > 0, got {w}.")
    if gv < 0.0 or not np.isfinite(gv):
        raise ValueError(f"g must be finite and >= 0, got {gv}.")
    if gv == 0.0:
        return {
            "g": 0.0,
            "omega": w,
            "omega_tilde_star": w,
            "squeezing_r": 0.0,
            "cubic_residual": 0.0,
            "g_eff_over_wt3": 0.0,
            "trace_at_star": variational_trace_p3(w, 0.0, w),
            "trace_at_bare": variational_trace_p3(w, 0.0, w),
            "asymptotic_wt_leading": 0.0,
            "asymptotic_wt_two_term": 0.0,
        }

    p_coeff = -(w * w)
    q_coeff = -(38.0 / 3.0) * gv
    # Depressed cubic t^3 + p t + q = 0; discriminant Delta = (q/2)^2 + (p/3)^3
    half_q = 0.5 * q_coeff
    third_p = p_coeff / 3.0
    disc = half_q * half_q + third_p * third_p * third_p
    if disc >= 0.0:
        sd = math.sqrt(disc)
        u = math.copysign(abs(-half_q + sd) ** (1.0 / 3.0), -half_q + sd)
        v = math.copysign(abs(-half_q - sd) ** (1.0 / 3.0), -half_q - sd)
        wt = u + v
    else:
        # Three real roots; the unique positive root is the largest cosine branch
        r_amp = 2.0 * math.sqrt(-third_p)
        theta = math.acos(max(-1.0, min(1.0, -half_q / math.sqrt(-(third_p ** 3)))))
        wt = r_amp * math.cos(theta / 3.0)

    # Polish with Newton iterations to machine precision
    for _ in range(12):
        f = wt * wt * wt - w * w * wt - (38.0 / 3.0) * gv
        fp = 3.0 * wt * wt - w * w
        step = f / fp
        wt -= step
        if abs(step) <= 1e-15 * wt:
            break

    resid = abs(wt ** 3 - w * w * wt - (38.0 / 3.0) * gv)
    c0 = ((38.0 / 3.0) * gv) ** (1.0 / 3.0)
    c_two_term = c0 * (1.0 + (w * w) / (3.0 * c0 * c0))

    return {
        "g": gv,
        "omega": w,
        "omega_tilde_star": float(wt),
        "squeezing_r": float(0.5 * math.log(wt / w)),
        "cubic_residual": float(resid),
        "g_eff_over_wt3": float(gv / (wt ** 3)),
        "g_eff_asymptotic_limit": 3.0 / 38.0,
        "trace_at_star": float(variational_trace_p3(wt, gv, w)),
        "trace_at_bare": float(variational_trace_p3(w, gv, w)),
        "asymptotic_wt_leading": float(c0),
        "asymptotic_wt_two_term": float(c_two_term),
    }


def build_squeezed_aho_hamiltonian(
    n_cut: int,
    g: float,
    omega: float = 1.0,
    omega_tilde: float | None = None,
) -> np.ndarray:
    """Build exact Rayleigh-Ritz projection of H directly in squeezed Fock basis.

    Uses padded squeezed ladder operators (n_pad = n_cut + 4) before slicing to
    [:n_cut, :n_cut], so x^2, p^2, and x^4 suffer zero truncation boundary error
    inside the n_cut x n_cut block. Never multiplies by a truncated finite-matrix
    squeezing operator.
    """
    if n_cut < 1:
        raise ValueError(f"n_cut must be >= 1, got {n_cut}.")
    w = float(omega)
    gv = float(g)
    if omega_tilde is None:
        wt = solve_variational_omega_tilde(gv, w)["omega_tilde_star"]
    else:
        wt = float(omega_tilde)
    if wt <= 0.0 or not np.isfinite(wt):
        raise ValueError(f"omega_tilde must be finite and > 0, got {wt}.")

    n_pad = int(n_cut) + 4
    idx = np.arange(n_pad - 1, dtype=np.float64)
    # x = (a_tilde + a_tilde^dag) / sqrt(2 omega_tilde)
    off_x = np.sqrt((idx + 1.0) / (2.0 * wt))
    x = np.diag(off_x, 1) + np.diag(off_x, -1)
    # i * p = sqrt(omega_tilde / 2) * (a_tilde - a_tilde^dag)  (real skew-symmetric)
    # so (1/2) p^2 = -(1/2) (i p)^2 = +(1/2) (i p)^T (i p)
    off_ip = np.sqrt(0.5 * wt * (idx + 1.0))
    ip_mat = np.diag(off_ip, 1) - np.diag(off_ip, -1)

    p2 = (ip_mat.T @ ip_mat)[:n_cut, :n_cut]
    x2_full = x @ x
    x2 = x2_full[:n_cut, :n_cut]
    x4 = (x2_full @ x2_full)[:n_cut, :n_cut]

    h = 0.5 * p2 + 0.5 * (w * w) * x2 + gv * x4
    return 0.5 * (h + h.T)


def build_squeezed_aho_hamiltonian_analytic(
    n_cut: int,
    g: float,
    omega: float = 1.0,
    omega_tilde: float | None = None,
) -> np.ndarray:
    """Independent closed-form matrix elements of H in the squeezed Fock basis.

    Matrix elements for m >= n:
      m - n = 0: ((wt^2 + w^2)/(2 wt))(n + 1/2) + (g/(4 wt^2))(6 n^2 + 6 n + 3)
      m - n = 2: ((w^2 - wt^2)/(4 wt) + (g/(4 wt^2))(4 n + 6)) sqrt((n+1)(n+2))
      m - n = 4: (g/(4 wt^2)) sqrt((n+1)(n+2)(n+3)(n+4))
    """
    if n_cut < 1:
        raise ValueError(f"n_cut must be >= 1, got {n_cut}.")
    w = float(omega)
    gv = float(g)
    if omega_tilde is None:
        wt = solve_variational_omega_tilde(gv, w)["omega_tilde_star"]
    else:
        wt = float(omega_tilde)
    if wt <= 0.0 or not np.isfinite(wt):
        raise ValueError(f"omega_tilde must be finite and > 0, got {wt}.")

    c_diag = (wt * wt + w * w) / (2.0 * wt)
    c_sq2 = (w * w - wt * wt) / (4.0 * wt)
    pref = gv / (4.0 * wt * wt)

    n = np.arange(n_cut, dtype=np.float64)
    h = np.diag(c_diag * (n + 0.5) + pref * (6.0 * n * n + 6.0 * n + 3.0))

    if n_cut > 2:
        n2 = np.arange(n_cut - 2, dtype=np.float64)
        d2 = (c_sq2 + pref * (4.0 * n2 + 6.0)) * np.sqrt((n2 + 1.0) * (n2 + 2.0))
        h += np.diag(d2, 2) + np.diag(d2, -2)

    if n_cut > 4:
        n4 = np.arange(n_cut - 4, dtype=np.float64)
        d4 = pref * np.sqrt((n4 + 1.0) * (n4 + 2.0) * (n4 + 3.0) * (n4 + 4.0))
        h += np.diag(d4, 4) + np.diag(d4, -4)

    return h


def run_squeezed_ed_cutoff_convergence(
    g: float,
    omega: float = 1.0,
    omega_tilde: float | None = None,
    cutoffs: tuple[int, ...] = DEFAULT_SQUEEZED_CUTOFFS,
    tol: float = 1e-10,
    n_levels: int = 3,
    max_extend_cutoff: int = 240,
) -> dict[str, Any]:
    """Two-sided Fock cutoff convergence ladder directly in the squeezed basis."""
    var_info = solve_variational_omega_tilde(g, omega)
    wt = var_info["omega_tilde_star"] if omega_tilde is None else float(omega_tilde)
    ladder = sorted(set(int(c) for c in cutoffs))

    evals_by_n: dict[int, np.ndarray] = {}
    for nc in ladder:
        h = build_squeezed_aho_hamiltonian(nc, g=g, omega=omega, omega_tilde=wt)
        evals_by_n[nc] = np.linalg.eigvalsh(h)[:n_levels].copy()

    def _find_star() -> int | None:
        for i in range(1, len(ladder) - 1):
            db = float(np.max(np.abs(evals_by_n[ladder[i]] - evals_by_n[ladder[i - 1]])))
            df = float(np.max(np.abs(evals_by_n[ladder[i + 1]] - evals_by_n[ladder[i]])))
            if db < tol and df < tol:
                return ladder[i]
        return None

    n_star = _find_star()
    extended = False
    while n_star is None and ladder[-1] + 20 <= max_extend_cutoff:
        extended = True
        nxt = ladder[-1] + 20
        ladder.append(nxt)
        h = build_squeezed_aho_hamiltonian(nxt, g=g, omega=omega, omega_tilde=wt)
        evals_by_n[nxt] = np.linalg.eigvalsh(h)[:n_levels].copy()
        n_star = _find_star()

    table = []
    for i, nc in enumerate(ladder):
        ev = evals_by_n[nc]
        db = None if i == 0 else float(np.max(np.abs(ev - evals_by_n[ladder[i - 1]])))
        df = None if i + 1 == len(ladder) else float(np.max(np.abs(evals_by_n[ladder[i + 1]] - ev)))
        table.append(
            {
                "n_cut": nc,
                "energies": [float(v) for v in ev],
                "diff_backward": db,
                "diff_forward": df,
                "is_selected": (nc == n_star),
            }
        )

    if n_star is None:
        return {
            "g": float(g),
            "omega": float(omega),
            "omega_tilde": float(wt),
            "tol": float(tol),
            "converged": False,
            "extended": extended,
            "n_cut_star": None,
            "energies_ed": None,
            "diff_backward_at_star": None,
            "eps_trunc": None,
            "ladder": ladder,
            "table": table,
        }

    idx = ladder.index(n_star)
    return {
        "g": float(g),
        "omega": float(omega),
        "omega_tilde": float(wt),
        "tol": float(tol),
        "converged": True,
        "extended": extended,
        "n_cut_star": int(n_star),
        "n_cut_verify_lower": int(ladder[idx - 1]),
        "n_cut_verify_upper": int(ladder[idx + 1]),
        "energies_ed": [float(v) for v in evals_by_n[n_star]],
        "energies_ed_upper": [float(v) for v in evals_by_n[ladder[idx + 1]]],
        "diff_backward_at_star": float(np.max(np.abs(evals_by_n[n_star] - evals_by_n[ladder[idx - 1]]))),
        "eps_trunc": float(np.max(np.abs(evals_by_n[ladder[idx + 1]] - evals_by_n[n_star]))),
        "ladder": ladder,
        "table": table,
    }
