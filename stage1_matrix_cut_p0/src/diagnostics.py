"""Stage 1 diagnostics: residuals, unified Reb_max, resonance & spectral checks.

All definitions strictly match the approved final Stage 1 protocol:
- Unified primary monotonicity metric (relative rebound ratio, eps = 1e-12):
      Reb_max(R) = max_{0<=j<=T} max(0, R(l_j) / (min_{0<=s<=j} R(l_s) + eps) - 1)
- Separate secondary diagnostic (maximum adjacent positive increment):
      Delta_R_max_plus(R) = max_{0<=j<T} max(0, R(l_{j+1}) - R(l_j))
- Strict suffix convergence time:
      l_conv(tol) = inf { l_j : R(l_s) < tol for all s >= j }
"""

from __future__ import annotations

from typing import Any

import numpy as np


REB_EPS: float = 1e-12
DEFAULT_ETA_RES: float = 1e-2


def compute_residual_full(h: np.ndarray, norm0: float) -> float:
    """R_full = ||H_od||_F / ||H(0)||_F."""
    h_od = h.copy()
    np.fill_diagonal(h_od, 0.0)
    return float(np.linalg.norm(h_od, ord="fro") / norm0)


def compute_residual_target(h: np.ndarray, p_dim: int, norm0: float) -> float:
    """R_target = ||P H Q||_F / ||H(0)||_F."""
    return float(np.linalg.norm(h[:p_dim, p_dim:], ord="fro") / norm0)


def compute_reb_max(residuals: np.ndarray | list[float], eps: float = REB_EPS) -> float:
    """Relative maximum rebound ratio Reb_max(R) with fixed eps = 1e-12."""
    r = np.asarray(residuals, dtype=np.float64)
    if r.size == 0:
        return 0.0
    running_min = np.minimum.accumulate(r)
    ratio = r / (running_min + float(eps)) - 1.0
    return float(np.max(np.maximum(0.0, ratio)))


def compute_delta_r_max_plus(residuals: np.ndarray | list[float]) -> float:
    """Separate secondary diagnostic: max adjacent positive increment."""
    r = np.asarray(residuals, dtype=np.float64)
    if r.size < 2:
        return 0.0
    diffs = r[1:] - r[:-1]
    return float(np.max(np.maximum(0.0, diffs)))


def compute_suffix_ell_conv(
    ells: np.ndarray | list[float],
    residuals: np.ndarray | list[float],
    threshold: float = 1e-8,
) -> float | None:
    """Strict suffix convergence time inf { l_j : R(l_s) < threshold forall s >= j }."""
    r = np.asarray(residuals, dtype=np.float64)
    l_arr = np.asarray(ells, dtype=np.float64)
    if r.size == 0:
        return None
    if r[-1] >= threshold:
        return None
    # Walk backwards from the end to find the start of the qualifying suffix
    j = r.size - 1
    while j > 0 and r[j - 1] < threshold:
        j -= 1
    return float(l_arr[j])


def compute_block_resonance_diagnostics(
    h: np.ndarray,
    p_dim: int,
    norm0: float,
    eta_res: float = DEFAULT_ETA_RES,
    eps_denom: float = 1e-30,
) -> dict[str, float]:
    """Compute exact P-Q spectral gap and near-resonant residual diagnostics.

    W_res(l; eta_res) is strictly a diagnostic measurement in [0, 1] and is
    NOT required mathematically to approach 1.
    """
    hpp = h[:p_dim, :p_dim]
    hpq = h[:p_dim, p_dim:]
    hqq = h[p_dim:, p_dim:]
    ep, up = np.linalg.eigh(hpp)
    eq, uq = np.linalg.eigh(hqq)
    hpq_t = up.T @ hpq @ uq
    dlam = ep[:, None] - eq[None, :]
    abs_dlam = np.abs(dlam)
    signed_qp = eq[None, :] - ep[:, None]

    hpq_sq = float(np.sum(hpq_t * hpq_t))
    mask = abs_dlam <= float(eta_res)
    res_sq = float(np.sum((hpq_t[mask]) ** 2)) if np.any(mask) else 0.0

    min_idx = np.unravel_index(int(np.argmin(abs_dlam)), abs_dlam.shape)
    return {
        "delta_min_pq": float(abs_dlam[min_idx]),
        "delta_signed_min_qp": float(np.min(signed_qp)),
        "w_res": float(res_sq / (hpq_sq + eps_denom)),
        "r_res": float(np.sqrt(res_sq) / norm0),
        "r_target": float(np.sqrt(hpq_sq) / norm0),
        "min_gap_pair_p": int(min_idx[0]),
        "min_gap_pair_q": int(min_idx[1]),
        "ep_evals": [float(v) for v in ep],
        "eq_low3_evals": [float(v) for v in eq[:3]],
    }


def compute_parity_sector_resonance_diagnostics(
    he: np.ndarray,
    ho: np.ndarray,
    p_even: int,
    p_odd: int,
    norm0: float,
    eta_res: float = DEFAULT_ETA_RES,
    eps_denom: float = 1e-30,
) -> dict[str, Any]:
    """Combine exact P-Q resonance diagnostics across even and odd parity sectors."""
    de = compute_block_resonance_diagnostics(he, p_even, norm0, eta_res, eps_denom)
    do = compute_block_resonance_diagnostics(ho, p_odd, norm0, eta_res, eps_denom)

    hpq_e_sq = (de["r_target"] * norm0) ** 2
    hpq_o_sq = (do["r_target"] * norm0) ** 2
    res_e_sq = (de["r_res"] * norm0) ** 2
    res_o_sq = (do["r_res"] * norm0) ** 2
    hpq_tot_sq = hpq_e_sq + hpq_o_sq
    res_tot_sq = res_e_sq + res_o_sq

    ep_all = np.sort(np.concatenate([de["ep_evals"], do["ep_evals"]]))
    eq_all = np.sort(np.concatenate([de["eq_low3_evals"], do["eq_low3_evals"]]))
    return {
        "delta_min_pq": float(min(de["delta_min_pq"], do["delta_min_pq"])),
        "delta_min_pq_even": de["delta_min_pq"],
        "delta_min_pq_odd": do["delta_min_pq"],
        "delta_signed_min_qp": float(
            min(de["delta_signed_min_qp"], do["delta_signed_min_qp"])
        ),
        "delta_signed_min_qp_even": de["delta_signed_min_qp"],
        "delta_signed_min_qp_odd": do["delta_signed_min_qp"],
        "w_res": float(res_tot_sq / (hpq_tot_sq + eps_denom)),
        "r_res": float(np.sqrt(res_tot_sq) / norm0),
        "r_target": float(np.sqrt(hpq_tot_sq) / norm0),
        "ep_evals": [float(v) for v in ep_all],
        "eq_low3_evals": [float(v) for v in eq_all[:3]],
    }


def compute_full_diag_min_gap(
    h: np.ndarray, coupling_tol: float = 1e-14
) -> dict[str, float]:
    """Compute active diagonal gap min_{mu != nu} |H_mm - H_nn| for Objective 1.

    Tracks both all off-diagonal pairs inside the matrix (sector-local when
    called per parity sector) and pairs with |H_mn| > coupling_tol.
    """
    n = h.shape[0]
    if n < 2:
        return {"delta_min_all": float("inf"), "delta_min_coupled": float("inf")}
    d = np.diag(h)
    diff = np.abs(d[:, None] - d[None, :])
    np.fill_diagonal(diff, np.inf)
    d_all = float(np.min(diff))
    h_abs = np.abs(h)
    np.fill_diagonal(h_abs, 0.0)
    mask = h_abs > coupling_tol
    d_coupled = float(np.min(diff[mask])) if np.any(mask) else d_all
    return {"delta_min_all": d_all, "delta_min_coupled": d_coupled}


def extract_energies_objective1(h: np.ndarray) -> dict[str, Any]:
    """Objective 1 energy extraction: diagonal entries H_{00}, H_{11}, H_{22}."""
    diag = np.diag(h)
    e012 = diag[:3].copy()
    min_high = float(np.min(diag[3:])) if diag.size > 3 else float("inf")
    return {
        "energies_p": [float(v) for v in e012],
        "energies_sorted_all": [float(v) for v in np.sort(diag)[:6]],
        "min_high_diag": min_high,
        "no_level_swapping_ordering": bool(
            e012[0] < e012[1] < e012[2] < min_high
        ),
    }


def extract_energies_objective2(h: np.ndarray, p_dim: int = 3) -> dict[str, Any]:
    """Objective 2 energy extraction: exact eigendecomposition of H_PP and H_QQ."""
    ep = np.linalg.eigvalsh(h[:p_dim, :p_dim])
    eq = np.linalg.eigvalsh(h[p_dim:, p_dim:]) if p_dim < h.shape[0] else np.empty(0)
    min_q = float(np.min(eq)) if eq.size > 0 else float("inf")
    return {
        "energies_p": [float(v) for v in ep],
        "lowest_q_evals": [float(v) for v in eq[:4]],
        "min_q_eval": min_q,
        "no_level_swapping_ordering": bool(min_q > ep[-1]),
    }


def extract_energies_objective2_parity(
    he: np.ndarray, ho: np.ndarray, p_even: int = 2, p_odd: int = 1
) -> dict[str, Any]:
    """Objective 2 energy extraction from parity-split sectors."""
    ep_e = np.linalg.eigvalsh(he[:p_even, :p_even])
    ep_o = np.linalg.eigvalsh(ho[:p_odd, :p_odd])
    ep = np.sort(np.concatenate([ep_e, ep_o]))
    eq_e = np.linalg.eigvalsh(he[p_even:, p_even:])
    eq_o = np.linalg.eigvalsh(ho[p_odd:, p_odd:])
    eq = np.sort(np.concatenate([eq_e, eq_o]))
    min_q = float(eq[0]) if eq.size > 0 else float("inf")
    return {
        "energies_p": [float(v) for v in ep],
        "energies_p_even": [float(v) for v in ep_e],
        "energies_p_odd": [float(v) for v in ep_o],
        "lowest_q_evals": [float(v) for v in eq[:4]],
        "lowest_q_even": [float(v) for v in eq_e[:3]],
        "lowest_q_odd": [float(v) for v in eq_o[:3]],
        "min_q_eval": min_q,
        "no_level_swapping_ordering": bool(min_q > ep[-1]),
    }


def spectral_invariance_metrics(
    h_curr: np.ndarray, evals0: np.ndarray, norm0: float
) -> dict[str, float]:
    """Compute instantaneous full-spectrum drift, Frobenius drift, and Hermiticity."""
    evals = np.linalg.eigvalsh(h_curr)
    abs_drift = np.abs(evals - evals0)
    eps_spec = float(np.max(abs_drift))
    max_abs_e0 = float(np.max(np.abs(evals0)))
    eps_spec_rel = eps_spec / max(max_abs_e0, 1e-30)
    eps_spec_low3 = float(np.max(abs_drift[: min(3, evals0.size)]))
    eps_frob = float(abs(np.linalg.norm(h_curr, ord="fro") - norm0) / norm0)
    eps_herm = float(np.linalg.norm(h_curr - h_curr.T, ord="fro") / norm0)
    return {
        "eps_spec": eps_spec,
        "eps_spec_rel": eps_spec_rel,
        "eps_spec_low3": eps_spec_low3,
        "eps_frob": eps_frob,
        "eps_herm": eps_herm,
    }


def classify_resonance_outcome(
    r_target: np.ndarray | list[float],
    min_stage_gap: float,
    final_gap: float,
    initial_gap: float,
    eta_res: float = DEFAULT_ETA_RES,
    conv_tol: float = 1e-8,
    stationary_tol: float = 1e-14,
) -> str:
    """Honest automated classification of block-flow resonance dynamics."""
    r = np.asarray(r_target, dtype=np.float64)
    if r.size == 0:
        return "unknown"
    r0 = float(r[0])
    r_end = float(r[-1])
    max_dev_from_r0 = float(np.max(np.abs(r - r0)))

    if r_end < conv_tol:
        if initial_gap <= eta_res or min_stage_gap <= eta_res:
            return "transient_resonance_lifted_converged"
        return "converged"

    if max_dev_from_r0 < stationary_tol and min_stage_gap < 1e-12:
        return "stalled_persistent_resonant"

    if min_stage_gap < 1e-12 and final_gap < 1e-12:
        return "stalled_persistent_resonant"

    if initial_gap <= eta_res and final_gap > 5.0 * eta_res:
        return "transient_resonance_lifted"

    if final_gap <= eta_res:
        return "stalled_near_resonant"

    return "unconverged_within_lmax"


def group_spectral_clusters(
    evals: np.ndarray, cluster_tol: float = 1e-4
) -> list[list[int]]:
    """Group sorted eigenvalues into maximal contiguous clusters within ``cluster_tol``."""
    ev = np.asarray(evals, dtype=np.float64)
    if ev.size == 0:
        return []
    clusters: list[list[int]] = [[0]]
    for k in range(1, ev.size):
        if abs(ev[k] - ev[k - 1]) <= float(cluster_tol):
            clusters[-1].append(k)
        else:
            clusters.append([k])
    return clusters


def compute_block_channel_diagnostics(
    h: np.ndarray,
    spec_name: str,
    p_dim: int,
    phi: float = 1.0,
    delta: float = 1.0,
    cluster_tol: float = 1e-4,
) -> dict[str, Any]:
    """Compute exact instantaneous channel- and cluster-resolved Lyapunov diagnostics.

    For degenerate or near-degenerate Q clusters (adjacent spacing <= cluster_tol),
    cluster-summed squared couplings and Lyapunov contributions are invariant under
    arbitrary orthogonal rotations inside each degenerate Q eigenspace.
    """
    hpp = h[:p_dim, :p_dim]
    hpq = h[:p_dim, p_dim:]
    hqq = h[p_dim:, p_dim:]
    ep, up = np.linalg.eigh(hpp)
    eq, uq = np.linalg.eigh(hqq)
    hpq_t = up.T @ hpq @ uq
    dlam = ep[:, None] - eq[None, :]
    hpq_sq = hpq_t * hpq_t

    if spec_name == "block_swm":
        contrib = -2.0 * float(phi) * dlam * np.tanh(dlam / float(delta)) * hpq_sq
    elif spec_name == "block_wegner":
        contrib = -2.0 * (dlam * dlam) * hpq_sq
    elif spec_name == "fixed_sign_pq":
        contrib = 2.0 * dlam * hpq_sq
    else:
        raise ValueError(f"Channel block diagnostics require a block generator, got {spec_name!r}.")

    total_deriv = float(np.sum(contrib))
    pos_mask = contrib > 1e-15
    pos_count = int(np.sum(pos_mask))
    pos_sum = float(np.sum(contrib[pos_mask])) if pos_count > 0 else 0.0
    inv_count = int(np.sum(dlam > 0.0))

    max_pos = float(np.max(contrib))
    min_neg = float(np.min(contrib))
    max_idx = np.unravel_index(int(np.argmax(contrib)), contrib.shape)
    min_idx = np.unravel_index(int(np.argmin(contrib)), contrib.shape)

    q_clusters = group_spectral_clusters(eq, cluster_tol=cluster_tol)
    cluster_rows: list[dict[str, Any]] = []
    for c_idx, q_indices in enumerate(q_clusters):
        c_evals = eq[q_indices]
        c_min_e = float(c_evals[0])
        c_max_e = float(c_evals[-1])
        # Record clusters within active window (<= max(ep) + 25*delta) or inverted
        if c_min_e <= float(ep[-1]) + 25.0 * float(delta):
            for a in range(p_dim):
                sq_sum = float(np.sum(hpq_sq[a, q_indices]))
                lyap_sum = float(np.sum(contrib[a, q_indices]))
                cluster_rows.append(
                    {
                        "p_index": int(a),
                        "q_cluster_id": int(c_idx),
                        "q_indices": [int(i) for i in q_indices],
                        "cluster_dim": int(len(q_indices)),
                        "p_eval": float(ep[a]),
                        "q_eval_min": c_min_e,
                        "q_eval_max": c_max_e,
                        "coupling_sq_sum": sq_sum,
                        "coupling_norm": float(np.sqrt(max(0.0, sq_sum))),
                        "lyapunov_contrib_sum": lyap_sum,
                    }
                )

    return {
        "total_lyapunov_deriv": total_deriv,
        "positive_channel_count": pos_count,
        "positive_channel_sum": pos_sum,
        "inverted_channel_count": inv_count,
        "max_channel_contrib": max_pos,
        "max_channel_pair": [int(max_idx[0]), int(max_idx[1])],
        "min_channel_contrib": min_neg,
        "min_channel_pair": [int(min_idx[0]), int(min_idx[1])],
        "active_q_cluster_count": int(
            sum(1 for qi in q_clusters if float(eq[qi[0]]) <= float(ep[-1]) + 25.0 * float(delta))
        ),
        "active_clusters": cluster_rows,
    }


def track_invariant_subspace_channel(
    snapshots: np.ndarray,
    p_dim: int,
    u_subspace_init: np.ndarray,
    p_index: int = -1,
    cluster_tol: float = 1e-4,
) -> dict[str, Any]:
    """Track a Q eigenstate or degenerate Q cluster across checkpoints via projector overlap.

    ``u_subspace_init`` may be a 1D vector (single Q state) or a 2D orthonormal
    matrix (q x d) spanning an initial Q cluster. At each checkpoint, the Q
    spectrum is partitioned into clusters of spacing <= ``cluster_tol`` and the
    cluster maximizing Frobenius projector overlap ``||U_C^T U_prev||_F^2`` is
    selected. Reported coupling norms ``||u_a^(P)T H_PQ U_C||_2`` are invariant
    under arbitrary orthogonal rotations inside degenerate Q clusters.
    """
    u_prev = np.asarray(u_subspace_init, dtype=np.float64)
    if u_prev.ndim == 1:
        u_prev = u_prev[:, None]

    coupling_norms: list[float] = []
    cluster_dims: list[int] = []
    q_eval_min_list: list[float] = []
    q_eval_max_list: list[float] = []
    p_eval_list: list[float] = []
    signed_gap_min_list: list[float] = []
    overlap_scores: list[float] = []

    for j in range(snapshots.shape[0]):
        h = snapshots[j]
        ep, up = np.linalg.eigh(h[:p_dim, :p_dim])
        eq, uq = np.linalg.eigh(h[p_dim:, p_dim:])
        clusters = group_spectral_clusters(eq, cluster_tol=cluster_tol)

        best_score = -1.0
        best_indices = clusters[0]
        for q_indices in clusters:
            uc = uq[:, q_indices]
            ov = uc.T @ u_prev
            score = float(np.sum(ov * ov))
            if score > best_score:
                best_score = score
                best_indices = q_indices

        uc_best = uq[:, best_indices]
        u_prev = uc_best
        hpq_c = up[:, p_index].T @ h[:p_dim, p_dim:] @ uc_best
        c_norm = float(np.linalg.norm(hpq_c))
        c_evals = eq[best_indices]
        p_ev = float(ep[p_index])

        coupling_norms.append(c_norm)
        cluster_dims.append(int(len(best_indices)))
        q_eval_min_list.append(float(c_evals[0]))
        q_eval_max_list.append(float(c_evals[-1]))
        p_eval_list.append(p_ev)
        signed_gap_min_list.append(float(c_evals[0] - p_ev))
        overlap_scores.append(best_score)

    return {
        "coupling_norm": coupling_norms,
        "cluster_dim": cluster_dims,
        "q_eval_min": q_eval_min_list,
        "q_eval_max": q_eval_max_list,
        "p_eval": p_eval_list,
        "signed_gap_qmin_minus_p": signed_gap_min_list,
        "subspace_overlap_fro2": overlap_scores,
    }
