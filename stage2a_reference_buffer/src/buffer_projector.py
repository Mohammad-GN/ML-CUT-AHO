"""Approach B: Parity-preserving enlarged low-energy buffer projector & separation theorem.

For parity-conserving AHO with physical target ranks:
    p_even_phys = 2,   p_odd_phys = 1   (total p_phys = 3),
the candidate Fock buffer projectors P_buf = span{|0>, ..., |p_buf - 1>} with
p_buf in {3, 5, 7, 9} decompose into parity sectors as:
    p_buf = 3 -> (p_even_buf=2, p_odd_buf=1)   [buffer extras: (0, 0)]
    p_buf = 5 -> (p_even_buf=3, p_odd_buf=2)   [buffer extras: (+1, +1)]
    p_buf = 7 -> (p_even_buf=4, p_odd_buf=3)   [buffer extras: (+2, +2)]
    p_buf = 9 -> (p_even_buf=5, p_odd_buf=4)   [buffer extras: (+3, +3)]

Rigorous sector-resolved residual-aware spectral-separation theorem (for sector s):
Let H_s = [[H_{P_s P_s}, H_{P_s Q_s}], [H_{Q_s P_s}, H_{Q_s Q_s}]] be real symmetric
with k = p_s^phys <= p_s^buf, eigenvalues mu_0 <= ... <= mu_{p_s^buf - 1} of H_{P_s P_s},
nu_0 = lambda_min(H_{Q_s Q_s}), epsilon_s = ||H_{P_s Q_s}||_2, and
    d_s = nu_0 - mu_{k-1}.

1. Whenever d_s > 0:
   - By Cauchy interlacing on principal submatrix H_{P_s P_s}, E_j^(s) <= mu_j <= mu_{k-1} < nu_0
     for all j in {0, ..., k-1}.
   - By completing the square / exact Schur complement + Courant-Fischer min-max:
         0 <= mu_j - E_j^(s) <= min(epsilon_s, epsilon_s^2 / d_s)   for all j < k.
   - Every exact lowest-k unit eigenvector v_j of H_s has exterior leakage bounded by:
         ||Q_s v_j||_2 <= epsilon_s / sqrt(d_s^2 + epsilon_s^2) < epsilon_s / d_s.
2. Whenever d_s > 2 * epsilon_s:
   - The Weyl perturbation intervals [mu_0 - epsilon_s, mu_{k-1} + epsilon_s] and
     [nu_0 - epsilon_s, +inf) are strictly disjoint (mu_{k-1} + epsilon_s < nu_0 - epsilon_s).
   - Quadratic error satisfies epsilon_s^2 / d_s < (1/2) epsilon_s, and exterior leakage
     satisfies ||Q_s v_j||_2 < 1 / sqrt(5) (over 80% of each physical eigenstate's norm
     is already strictly inside P_s).
   - Note: d_s > 2*epsilon_s certifies separation of the lowest k states from Q_s;
     internal separation from buffer states inside P_s requires mu_k > mu_{k-1}.
"""

from __future__ import annotations

from typing import Any

import numpy as np


P_EVEN_PHYS: int = 2
P_ODD_PHYS: int = 1
BUFFER_CANDIDATES: tuple[int, ...] = (3, 5, 7, 9)


def buffer_parity_ranks(p_buf: int) -> tuple[int, int]:
    """Return (p_even_buf, p_odd_buf) for Fock projector span{|0>, ..., |p_buf-1>}."""
    if p_buf < 3:
        raise ValueError(f"p_buf must be >= 3 to cover p_phys=3, got {p_buf}.")
    p_even_buf = (int(p_buf) + 1) // 2
    p_odd_buf = int(p_buf) // 2
    if p_even_buf < P_EVEN_PHYS or p_odd_buf < P_ODD_PHYS:
        raise ValueError(
            f"p_buf={p_buf} gives ({p_even_buf}, {p_odd_buf}), below physical ranks (2, 1)."
        )
    return p_even_buf, p_odd_buf


def evaluate_sector_separation(
    h_sec: np.ndarray,
    p_buf_s: int,
    p_phys_s: int,
) -> dict[str, Any]:
    """Evaluate exact sector-resolved spectral-separation quantities without full ED."""
    hpp = h_sec[:p_buf_s, :p_buf_s]
    hpq = h_sec[:p_buf_s, p_buf_s:]
    hqq = h_sec[p_buf_s:, p_buf_s:]

    ep = np.linalg.eigvalsh(hpp)
    eq = np.linalg.eigvalsh(hqq)
    eps_s = float(np.linalg.norm(hpq, ord=2))
    eps_frob = float(np.linalg.norm(hpq, ord="fro"))

    mu_phys_top = float(ep[p_phys_s - 1])
    mu_buf_top = float(ep[-1])
    nu_min = float(eq[0])

    d_s = nu_min - mu_phys_top
    d_buf_ext = nu_min - mu_buf_top
    internal_buf_gap = (
        float(ep[p_phys_s] - ep[p_phys_s - 1]) if p_buf_s > p_phys_s else None
    )

    sgn_all = eq[None, :] - ep[:, None]
    sgn_phys = eq[None, :] - ep[:p_phys_s, None]
    inv_all = int(np.sum(sgn_all < 0.0))
    inv_phys = int(np.sum(sgn_phys < 0.0))
    near_res_all = int(np.sum(np.abs(sgn_all) <= 1e-2))

    quad_bound = (
        float(min(eps_s, (eps_s * eps_s) / d_s)) if d_s > 0.0 else None
    )
    leakage_bound = (
        float(eps_s / np.sqrt(d_s * d_s + eps_s * eps_s)) if d_s > 0.0 else None
    )

    return {
        "p_buf_s": int(p_buf_s),
        "p_phys_s": int(p_phys_s),
        "p_evals": [float(v) for v in ep],
        "p_phys_evals": [float(v) for v in ep[:p_phys_s]],
        "q_low3_evals": [float(v) for v in eq[:3]],
        "mu_phys_top": mu_phys_top,
        "mu_buf_top": mu_buf_top,
        "nu_min": nu_min,
        "d_s": float(d_s),
        "d_buf_ext": float(d_buf_ext),
        "epsilon_s_op2": eps_s,
        "epsilon_s_frob": eps_frob,
        "internal_buf_gap": internal_buf_gap,
        "d_s_gt_0": bool(d_s > 0.0),
        "d_s_gt_2eps": bool(d_s > 2.0 * eps_s),
        "d_buf_ext_gt_0": bool(d_buf_ext > 0.0),
        "d_buf_ext_gt_2eps": bool(d_buf_ext > 2.0 * eps_s),
        "rigorous_quad_energy_bound": quad_bound,
        "rigorous_exterior_leakage_bound": leakage_bound,
        "inverted_channels_buf_all": inv_all,
        "inverted_channels_phys_only": inv_phys,
        "near_resonant_channels_all": near_res_all,
        "min_abs_gap_buf_all": float(np.min(np.abs(sgn_all))),
        "min_signed_gap_buf_all": float(np.min(sgn_all)),
    }


def extract_physical_low3_from_buffer(
    he: np.ndarray,
    ho: np.ndarray,
    p_even_buf: int,
    p_odd_buf: int,
) -> dict[str, Any]:
    """Extract the lowest (p_even_phys=2, p_odd_phys=1) levels from decoupled buffer blocks."""
    se = evaluate_sector_separation(he, p_even_buf, P_EVEN_PHYS)
    so = evaluate_sector_separation(ho, p_odd_buf, P_ODD_PHYS)

    e_even_phys = se["p_phys_evals"]  # [E0_cand, E2_cand]
    e_odd_phys = so["p_phys_evals"]   # [E1_cand]
    e_low3_sorted = sorted(e_even_phys + e_odd_phys)

    both_d_gt_0 = bool(se["d_s_gt_0"] and so["d_s_gt_0"])
    both_d_gt_2eps = bool(se["d_s_gt_2eps"] and so["d_s_gt_2eps"])
    # Check alternating physical ordering E0_even < E1_odd < E2_even
    alternating_order = bool(e_even_phys[0] < e_odd_phys[0] < e_even_phys[1])

    return {
        "even": se,
        "odd": so,
        "energies_phys_low3_sorted": [float(v) for v in e_low3_sorted],
        "energies_phys_even": [float(v) for v in e_even_phys],
        "energies_phys_odd": [float(v) for v in e_odd_phys],
        "both_sectors_d_s_gt_0": both_d_gt_0,
        "both_sectors_d_s_gt_2eps": both_d_gt_2eps,
        "alternating_parity_order": alternating_order,
        "max_rigorous_quad_bound": (
            float(max(se["rigorous_quad_energy_bound"], so["rigorous_quad_energy_bound"]))
            if both_d_gt_0
            else None
        ),
        "total_inverted_buf_all": int(se["inverted_channels_buf_all"] + so["inverted_channels_buf_all"]),
        "total_inverted_phys_only": int(se["inverted_channels_phys_only"] + so["inverted_channels_phys_only"]),
    }
