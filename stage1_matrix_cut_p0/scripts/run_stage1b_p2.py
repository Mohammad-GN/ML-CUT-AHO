#!/usr/bin/env python3
"""Stage 1B — P2 Failure-Boundary Characterization at g = 2.0 (using frozen P0 code).

Authorized scope:
  - g = 2.0, omega = 1.0, fixed 3D projector P = |0><0|+|1><1|+|2><2| (p=3, p_even=2, p_odd=1)
  - Primary generator   : block_swm (phi=1.0, delta=1.0)
  - Diagnostic baseline : fixed_sign_pq (eta = QHP - PHQ)
  - 2-step RK4 check ONLY: dt = 1.25e-5, dt/2 = 6.25e-6, ell_max = 2.5, save_dt = 0.05
  - Independent ED cutoff ladder for E0..E5 at g=2.0 (N_cut in {20, 40, ..., 140})
  - Dense early sampling (save_dt = 0.001 over [0, 0.20], adaptively extended if any
    initially inverted channel remains inverted or near-resonant |gap| < 0.1 at ell=0.20)
  - Two-sided (P-side AND Q-side) invariant-subspace tracking on BOTH even and odd sectors
    using run_rk4_sector_fast directly (keeping frozen stage1_matrix_cut_p0/src/ untouched)
  - Bracketed crossing refinement to width <= 1e-10 for every tracked sign change,
    plus local-minimum inspection below 0.1
  - Strict preservation of all tolerances; separate Tier 1 and Tier 2 reporting.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

P0_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = P0_DIR.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stage1_matrix_cut_p0.src.diagnostics import (
    DEFAULT_ETA_RES,
    compute_block_channel_diagnostics,
    group_spectral_clusters,
)
from stage1_matrix_cut_p0.src.fast_backend import run_rk4_sector_fast
from stage1_matrix_cut_p0.src.generators import GeneratorSpec
from stage1_matrix_cut_p0.src.hamiltonian import (
    DEFAULT_ED_CUTOFFS,
    build_aho_hamiltonian,
    split_parity_sectors,
)
from stage1_matrix_cut_p0.src.integrator import (
    _rk4_step_numpy,
    compare_step_sizes,
    integrate_cut,
)


RESULTS_DIR = P0_DIR / "results"
RUNS_DIR = RESULTS_DIR / "p2_runs"

G_VAL: float = 2.0
OMEGA_VAL: float = 1.0
P_DIM: int = 3
N_CUT_STAR: int = 100
DT_BASE: float = 1.25e-5
DT_HALF: float = 6.25e-6
ELL_MAX: float = 2.5
SAVE_DT_FULL: float = 0.05

DENSE_INIT_ELL_MAX: float = 0.20
DENSE_SAVE_DT: float = 0.001
DENSE_EXTEND_STEPS: tuple[float, ...] = (0.50, 1.00, 1.50, 2.00, 2.50)
CLUSTER_TOLS: tuple[float, ...] = (1e-6, 1e-4, 1e-2)
BISECT_TOL: float = 1e-10


def _save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    tmp.replace(path)


def _strip_heavy(res: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in res.items() if k not in ("h_final", "even_snapshots")}


def run_extended_ed_ladder_e0_to_e5() -> dict[str, Any]:
    """Independent two-sided ED cutoff ladder for E0..E5 at g=2.0, omega=1.0."""
    cutoffs = list(DEFAULT_ED_CUTOFFS)  # [20, 40, 60, 80, 100, 120, 140]
    n_levels = 6
    evals_by_n: dict[int, np.ndarray] = {}
    for nc in cutoffs:
        h = build_aho_hamiltonian(n_cut=nc, g=G_VAL, omega=OMEGA_VAL)
        ev = np.linalg.eigvalsh(h)[:n_levels]
        evals_by_n[nc] = ev

    idx_star = cutoffs.index(N_CUT_STAR)
    n_lo = cutoffs[idx_star - 1]  # 80
    n_hi = cutoffs[idx_star + 1]  # 120
    ev_lo = evals_by_n[n_lo]
    ev_star = evals_by_n[N_CUT_STAR]
    ev_hi = evals_by_n[n_hi]
    ev_max = evals_by_n[cutoffs[-1]]

    # Parity-resolved full spectrum at N_CUT_STAR = 100
    h_star = build_aho_hamiltonian(n_cut=N_CUT_STAR, g=G_VAL, omega=OMEGA_VAL)
    he0, ho0, p_even, p_odd, _, _ = split_parity_sectors(h_star, p_dim=P_DIM)
    evals_even_star = np.linalg.eigvalsh(he0)
    evals_odd_star = np.linalg.eigvalsh(ho0)
    evals_all_star = np.linalg.eigvalsh(h_star)

    levels_summary: list[dict[str, Any]] = []
    for n in range(n_levels):
        d_back = float(abs(ev_star[n] - ev_lo[n]))
        d_fwd = float(abs(ev_hi[n] - ev_star[n]))
        d_max = float(abs(ev_max[n] - ev_star[n]))
        conv_1e10 = bool(d_back < 1e-10 and d_fwd < 1e-10)
        parity = "even" if (n % 2 == 0) else "odd"
        levels_summary.append(
            {
                "level_index": n,
                "parity": parity,
                "energy_at_N100": float(ev_star[n]),
                "diff_backward_80_to_100": d_back,
                "diff_forward_100_to_120": d_fwd,
                "diff_to_N140": d_max,
                "cutoff_converged_1e10": conv_1e10,
                "status_label": (
                    "cutoff_converged_physical_reference"
                    if conv_1e10
                    else f"finite_matrix_eigenvalue_branch_N{N_CUT_STAR}"
                ),
            }
        )

    table = []
    for i, nc in enumerate(cutoffs):
        ev = evals_by_n[nc]
        d_b = None if i == 0 else [float(v) for v in np.abs(ev - evals_by_n[cutoffs[i - 1]])]
        d_f = None if i == len(cutoffs) - 1 else [float(v) for v in np.abs(evals_by_n[cutoffs[i + 1]] - ev)]
        table.append(
            {
                "n_cut": nc,
                "energies_E0_to_E5": [float(v) for v in ev],
                "diff_backward_per_level": d_b,
                "diff_forward_per_level": d_f,
            }
        )

    out = {
        "g": G_VAL,
        "omega": OMEGA_VAL,
        "tol": 1e-10,
        "n_cut_star": N_CUT_STAR,
        "n_cut_verify_lower": n_lo,
        "n_cut_verify_upper": n_hi,
        "cutoffs": cutoffs,
        "levels_E0_to_E5": levels_summary,
        "energies_E0_to_E2_converged": [float(ev_star[i]) for i in range(3)],
        "eps_trunc_E0_to_E2": float(np.max(np.abs(ev_hi[:3] - ev_star[:3]))),
        "diff_backward_E0_to_E2": float(np.max(np.abs(ev_star[:3] - ev_lo[:3]))),
        "parity_spectrum_N100_low6": {
            "even_low6": [float(v) for v in evals_even_star[:6]],
            "odd_low6": [float(v) for v in evals_odd_star[:6]],
            "all_low10": [float(v) for v in evals_all_star[:10]],
        },
        "table": table,
    }
    _save_json(RESULTS_DIR / "p2_ed_cutoff_convergence_e0_to_e5.json", out)
    return out


def _select_best_cluster(
    evals: np.ndarray,
    evecs: np.ndarray,
    u_prev: np.ndarray,
    cluster_tol: float,
) -> tuple[list[int], np.ndarray, float]:
    clusters = group_spectral_clusters(evals, cluster_tol=cluster_tol)
    best_score = -1.0
    best_idx = clusters[0]
    for idxs in clusters:
        uc = evecs[:, idxs]
        ov = uc.T @ u_prev
        score = float(np.sum(ov * ov))
        if score > best_score:
            best_score = score
            best_idx = idxs
    return best_idx, evecs[:, best_idx], best_score


def _channel_lyap_contrib(
    ep_sub: np.ndarray,
    eq_sub: np.ndarray,
    hpq_sub: np.ndarray,
    spec: GeneratorSpec,
) -> float:
    dlam = ep_sub[:, None] - eq_sub[None, :]
    sq = hpq_sub * hpq_sub
    if spec.name == "block_swm":
        c = -2.0 * float(spec.phi) * dlam * np.tanh(dlam / float(spec.delta)) * sq
    elif spec.name == "fixed_sign_pq":
        c = 2.0 * dlam * sq
    else:
        raise ValueError(f"Unsupported generator {spec.name}")
    return float(np.sum(c))


def track_two_sided_channel(
    snapshots: np.ndarray,
    p_dim: int,
    u_p_init: np.ndarray,
    u_q_init: np.ndarray,
    spec: GeneratorSpec,
    cluster_tol: float = 1e-4,
) -> dict[str, Any]:
    """Track BOTH P-side and Q-side eigenstates/clusters via invariant projector overlap."""
    up_prev = np.asarray(u_p_init, dtype=np.float64)
    uq_prev = np.asarray(u_q_init, dtype=np.float64)
    if up_prev.ndim == 1:
        up_prev = up_prev[:, None]
    if uq_prev.ndim == 1:
        uq_prev = uq_prev[:, None]

    p_eval_min, p_eval_max, p_cdim, p_ov = [], [], [], []
    q_eval_min, q_eval_max, q_cdim, q_ov = [], [], [], []
    signed_gap, coupling_norm, lyap_contrib = [], [], []
    p_indices_hist, q_indices_hist = [], []

    for j in range(snapshots.shape[0]):
        h = snapshots[j]
        ep, up = np.linalg.eigh(h[:p_dim, :p_dim])
        eq, uq = np.linalg.eigh(h[p_dim:, p_dim:])

        p_idx, up_best, sc_p = _select_best_cluster(ep, up, up_prev, cluster_tol)
        q_idx, uq_best, sc_q = _select_best_cluster(eq, uq, uq_prev, cluster_tol)
        up_prev = up_best
        uq_prev = uq_best

        hpq_sub = up_best.T @ h[:p_dim, p_dim:] @ uq_best
        ep_sub = ep[p_idx]
        eq_sub = eq[q_idx]
        sg = float(np.mean(eq_sub) - np.mean(ep_sub))
        cn = float(np.linalg.norm(hpq_sub, ord="fro"))
        ly = _channel_lyap_contrib(ep_sub, eq_sub, hpq_sub, spec)

        p_eval_min.append(float(ep_sub[0]))
        p_eval_max.append(float(ep_sub[-1]))
        p_cdim.append(int(len(p_idx)))
        p_ov.append(sc_p)
        q_eval_min.append(float(eq_sub[0]))
        q_eval_max.append(float(eq_sub[-1]))
        q_cdim.append(int(len(q_idx)))
        q_ov.append(sc_q)
        signed_gap.append(sg)
        coupling_norm.append(cn)
        lyap_contrib.append(ly)
        p_indices_hist.append([int(i) for i in p_idx])
        q_indices_hist.append([int(i) for i in q_idx])

    return {
        "p_eval_min": p_eval_min,
        "p_eval_max": p_eval_max,
        "p_cluster_dim": p_cdim,
        "p_overlap_fro2": p_ov,
        "q_eval_min": q_eval_min,
        "q_eval_max": q_eval_max,
        "q_cluster_dim": q_cdim,
        "q_overlap_fro2": q_ov,
        "signed_gap": signed_gap,
        "coupling_norm": coupling_norm,
        "lyapunov_contrib": lyap_contrib,
        "p_indices_init": p_indices_hist[0],
        "p_indices_final": p_indices_hist[-1],
        "q_indices_init": q_indices_hist[0],
        "q_indices_final": q_indices_hist[-1],
        "min_p_overlap_fro2": float(min(p_ov)),
        "min_q_overlap_fro2": float(min(q_ov)),
        "max_p_cluster_dim": int(max(p_cdim)),
        "max_q_cluster_dim": int(max(q_cdim)),
    }


def _refine_tracked_channel_bracket(
    m_start: np.ndarray,
    ell_start: float,
    ell_end: float,
    p_dim: int,
    u_p_start: np.ndarray,
    u_q_start: np.ndarray,
    spec: GeneratorSpec,
    cluster_tol: float = 1e-4,
    is_sign_change: bool = True,
) -> dict[str, Any]:
    """Refine a single tracked channel's crossing or local-min bracket to width <= 1e-10."""
    width = ell_end - ell_start
    # Subdivide dense bracket [ell_start, ell_end] (width 1e-3) into substeps of DT_BASE (1.25e-5 -> 80 steps)
    n_sub = max(1, int(round(width / DT_BASE)))
    dt_sub = width / float(n_sub)

    up_prev = u_p_start[:, None] if u_p_start.ndim == 1 else u_p_start.copy()
    uq_prev = u_q_start[:, None] if u_q_start.ndim == 1 else u_q_start.copy()

    def _eval_tracked(mat: np.ndarray, up_p: np.ndarray, uq_p: np.ndarray):
        ep, up = np.linalg.eigh(mat[:p_dim, :p_dim])
        eq, uq = np.linalg.eigh(mat[p_dim:, p_dim:])
        pi, up_b, _ = _select_best_cluster(ep, up, up_p, cluster_tol)
        qi, uq_b, _ = _select_best_cluster(eq, uq, uq_p, cluster_tol)
        sg = float(np.mean(eq[qi]) - np.mean(ep[pi]))
        cn = float(np.linalg.norm(up_b.T @ mat[:p_dim, p_dim:] @ uq_b, ord="fro"))
        return sg, cn, up_b, uq_b

    m = m_start.copy()
    sg_prev, cn_prev, up_prev, uq_prev = _eval_tracked(m, up_prev, uq_prev)
    best_abs_gap = abs(sg_prev)
    best_ell = ell_start
    best_cn = cn_prev
    crossing_ell: float | None = None
    crossing_res_gap: float | None = None
    crossing_coupling: float | None = None
    bracket_width_final: float | None = None

    for k in range(n_sub):
        lk = ell_start + k * dt_sub
        m_prev = m
        up_lo = up_prev
        uq_lo = uq_prev
        s_lo = sg_prev
        m, _, _, _ = _rk4_step_numpy(m, spec, p_dim, dt_sub)
        sg, cn, up_prev, uq_prev = _eval_tracked(m, up_prev, uq_prev)
        if abs(sg) < best_abs_gap:
            best_abs_gap = abs(sg)
            best_ell = lk + dt_sub
            best_cn = cn
        if is_sign_change and crossing_ell is None and ((s_lo <= 0.0) != (sg <= 0.0)):
            lo_t, hi_t = lk, lk + dt_sub
            m_lo = m_prev
            while hi_t - lo_t > BISECT_TOL:
                mid_h = 0.5 * (hi_t - lo_t)
                m_mid, _, _, _ = _rk4_step_numpy(m_lo, spec, p_dim, mid_h)
                s_mid, cn_mid, up_mid, uq_mid = _eval_tracked(m_mid, up_lo, uq_lo)
                if (s_lo <= 0.0) != (s_mid <= 0.0):
                    hi_t = lo_t + mid_h
                else:
                    lo_t = lo_t + mid_h
                    m_lo = m_mid
                    s_lo = s_mid
                    up_lo = up_mid
                    uq_lo = uq_mid
                    cn_prev = cn_mid
            crossing_ell = 0.5 * (lo_t + hi_t)
            crossing_res_gap = abs(s_lo)
            crossing_coupling = float(cn_prev)
            bracket_width_final = float(hi_t - lo_t)
        sg_prev = sg

    return {
        "ell_start": float(ell_start),
        "ell_end": float(ell_end),
        "is_sign_change": bool(is_sign_change),
        "refined_min_abs_gap": float(best_abs_gap),
        "refined_min_abs_gap_ell": float(best_ell),
        "refined_min_coupling": float(best_cn),
        "crossing_ell": crossing_ell,
        "crossing_residual_gap": crossing_res_gap,
        "crossing_coupling_norm": crossing_coupling,
        "bisect_bracket_width": bracket_width_final,
    }


def run_dense_adaptive_both_sectors(gen_name: str) -> dict[str, Any]:
    """Run dense sampling (save_dt=0.001) on BOTH even and odd sectors via run_rk4_sector_fast.

    Starts over [0, 0.20] and adaptively extends if any initially inverted channel
    still has signed_gap <= 0 or |signed_gap| < 0.1 at the end of the window.
    """
    t0 = time.perf_counter()
    h0 = build_aho_hamiltonian(n_cut=N_CUT_STAR, g=G_VAL, omega=OMEGA_VAL)
    he0, ho0, p_even, p_odd, _, _ = split_parity_sectors(h0, p_dim=P_DIM)
    spec = GeneratorSpec(name=gen_name, phi=1.0, delta=1.0)

    # Identify ALL initially inverted channels in both sectors dynamically
    def _find_inverted_pairs(h_sec: np.ndarray, p_sec: int, sec_name: str) -> list[dict[str, Any]]:
        ep, up = np.linalg.eigh(h_sec[:p_sec, :p_sec])
        eq, uq = np.linalg.eigh(h_sec[p_sec:, p_sec:])
        pairs = []
        for a in range(p_sec):
            for alpha in range(eq.size):
                sg = float(eq[alpha] - ep[a])
                if sg < 0.0:
                    pairs.append(
                        {
                            "channel_id": f"{sec_name}_p{a}_q{alpha}",
                            "sector": sec_name,
                            "p_init_idx": int(a),
                            "q_init_idx": int(alpha),
                            "p_init_eval": float(ep[a]),
                            "q_init_eval": float(eq[alpha]),
                            "init_signed_gap": sg,
                            "u_p_init": up[:, a].copy(),
                            "u_q_init": uq[:, alpha].copy(),
                        }
                    )
        return pairs

    inv_even = _find_inverted_pairs(he0, p_even, "even")
    inv_odd = _find_inverted_pairs(ho0, p_odd, "odd")

    save_every = int(round(DENSE_SAVE_DT / DT_BASE))  # 80
    # Integrate initial [0, 0.20]
    n_steps_init = int(round(DENSE_INIT_ELL_MAX / DT_BASE))
    res_e = run_rk4_sector_fast(he0, p_even, spec, DT_BASE, n_steps_init, save_every, 0.0, DEFAULT_ETA_RES)
    res_o = run_rk4_sector_fast(ho0, p_odd, spec, DT_BASE, n_steps_init, save_every, 0.0, DEFAULT_ETA_RES)

    snaps_e = res_e["snapshots"]
    snaps_o = res_o["snapshots"]
    cur_ell = DENSE_INIT_ELL_MAX
    extended_windows: list[float] = []

    # Check whether any initially inverted channel remains inverted or near-resonant (|gap| < 0.1)
    def _needs_extension(se: np.ndarray, so: np.ndarray) -> bool:
        for ch in inv_even:
            tr = track_two_sided_channel(se, p_even, ch["u_p_init"], ch["u_q_init"], spec, cluster_tol=1e-4)
            sg_end = tr["signed_gap"][-1]
            cn_end = tr["coupling_norm"][-1]
            if (sg_end <= 0.0 or abs(sg_end) < 0.1) and cn_end > 1e-8:
                return True
        for ch in inv_odd:
            tr = track_two_sided_channel(so, p_odd, ch["u_p_init"], ch["u_q_init"], spec, cluster_tol=1e-4)
            sg_end = tr["signed_gap"][-1]
            cn_end = tr["coupling_norm"][-1]
            if (sg_end <= 0.0 or abs(sg_end) < 0.1) and cn_end > 1e-8:
                return True
        return False

    for next_ell in DENSE_EXTEND_STEPS:
        if not _needs_extension(snaps_e, snaps_o):
            break
        n_steps_ext = int(round((next_ell - cur_ell) / DT_BASE))
        re_ext = run_rk4_sector_fast(
            snaps_e[-1], p_even, spec, DT_BASE, n_steps_ext, save_every, cur_ell, DEFAULT_ETA_RES
        )
        ro_ext = run_rk4_sector_fast(
            snaps_o[-1], p_odd, spec, DT_BASE, n_steps_ext, save_every, cur_ell, DEFAULT_ETA_RES
        )
        snaps_e = np.concatenate([snaps_e, re_ext["snapshots"][1:]], axis=0)
        snaps_o = np.concatenate([snaps_o, ro_ext["snapshots"][1:]], axis=0)
        cur_ell = next_ell
        extended_windows.append(next_ell)

    n_saves = snaps_e.shape[0]
    ells = [float(j * DENSE_SAVE_DT) for j in range(n_saves)]

    # Channel-resolved diagnostics at every dense checkpoint (both sectors)
    ch_diag_list = []
    even_inv_counts = []
    odd_inv_counts = []
    for j in range(n_saves):
        ce = compute_block_channel_diagnostics(snaps_e[j], spec.name, p_even, spec.phi, spec.delta, cluster_tol=1e-4)
        co = compute_block_channel_diagnostics(snaps_o[j], spec.name, p_odd, spec.phi, spec.delta, cluster_tol=1e-4)
        even_inv_counts.append(int(ce["inverted_channel_count"]))
        odd_inv_counts.append(int(co["inverted_channel_count"]))
        ch_diag_list.append(
            {
                "ell": ells[j],
                "total_lyapunov_deriv": ce["total_lyapunov_deriv"] + co["total_lyapunov_deriv"],
                "positive_channel_count": ce["positive_channel_count"] + co["positive_channel_count"],
                "positive_channel_sum": ce["positive_channel_sum"] + co["positive_channel_sum"],
                "inverted_channel_count": ce["inverted_channel_count"] + co["inverted_channel_count"],
                "even_inverted_count": int(ce["inverted_channel_count"]),
                "odd_inverted_count": int(co["inverted_channel_count"]),
                "even_pos_sum": float(ce["positive_channel_sum"]),
                "odd_pos_sum": float(co["positive_channel_sum"]),
            }
        )

    # Track each initially inverted channel independently across all 3 cluster_tols + refine brackets
    tracked_channels: dict[str, Any] = {}
    for ch_list, snaps, p_sec in ((inv_even, snaps_e, p_even), (inv_odd, snaps_o, p_odd)):
        for ch in ch_list:
            cid = ch["channel_id"]
            by_tol: dict[str, Any] = {}
            for ctol in CLUSTER_TOLS:
                tr = track_two_sided_channel(
                    snaps, p_sec, ch["u_p_init"], ch["u_q_init"], spec, cluster_tol=ctol
                )
                by_tol[f"{ctol:.0e}"] = tr

            ref = by_tol["1e-04"]
            cn_ref = np.asarray(ref["coupling_norm"], dtype=np.float64)
            diff_1e6 = float(np.max(np.abs(np.asarray(by_tol["1e-06"]["coupling_norm"]) - cn_ref)))
            diff_1e2 = float(np.max(np.abs(np.asarray(by_tol["1e-02"]["coupling_norm"]) - cn_ref)))

            # Detect all sign-changing brackets AND local minima of |signed_gap| < 0.1
            sg_arr = np.asarray(ref["signed_gap"], dtype=np.float64)
            abs_sg = np.abs(sg_arr)
            sign_brackets = []
            local_min_brackets = []

            # Reconstruct exact tracked eigenvectors at each snapshot to seed bracket refinement
            up_track = ch["u_p_init"][:, None]
            uq_track = ch["u_q_init"][:, None]
            up_list = []
            uq_list = []
            for j in range(n_saves):
                ep, up = np.linalg.eigh(snaps[j][:p_sec, :p_sec])
                eq, uq = np.linalg.eigh(snaps[j][p_sec:, p_sec:])
                _, up_track, _ = _select_best_cluster(ep, up, up_track, 1e-4)
                _, uq_track, _ = _select_best_cluster(eq, uq, uq_track, 1e-4)
                up_list.append(up_track.copy())
                uq_list.append(uq_track.copy())

            for j in range(n_saves - 1):
                if (sg_arr[j] <= 0.0) != (sg_arr[j + 1] <= 0.0):
                    b_ref = _refine_tracked_channel_bracket(
                        snaps[j], ells[j], ells[j + 1], p_sec, up_list[j], uq_list[j],
                        spec, cluster_tol=1e-4, is_sign_change=True,
                    )
                    sign_brackets.append(b_ref)

            for j in range(1, n_saves - 1):
                if abs_sg[j] < abs_sg[j - 1] and abs_sg[j] <= abs_sg[j + 1] and abs_sg[j] < 0.1:
                    b_min = _refine_tracked_channel_bracket(
                        snaps[j - 1], ells[j - 1], ells[j + 1], p_sec, up_list[j - 1], uq_list[j - 1],
                        spec, cluster_tol=1e-4, is_sign_change=False,
                    )
                    local_min_brackets.append(b_min)

            ly_arr = np.asarray(ref["lyapunov_contrib"], dtype=np.float64)
            tracked_channels[cid] = {
                "channel_id": cid,
                "sector": ch["sector"],
                "p_init_idx": ch["p_init_idx"],
                "q_init_idx": ch["q_init_idx"],
                "p_init_eval": ch["p_init_eval"],
                "q_init_eval": ch["q_init_eval"],
                "init_signed_gap": ch["init_signed_gap"],
                "final_signed_gap": float(sg_arr[-1]),
                "min_abs_signed_gap": float(np.min(abs_sg)),
                "init_coupling_norm": float(cn_ref[0]),
                "max_coupling_norm": float(np.max(cn_ref)),
                "final_coupling_norm": float(cn_ref[-1]),
                "init_lyapunov_contrib": float(ly_arr[0]),
                "max_lyapunov_contrib": float(np.max(ly_arr)),
                "positive_lyap_ckpt_count": int(np.sum(ly_arr > 1e-15)),
                "cluster_tol_sensitivity": {
                    "max_coupling_diff_1e6_vs_1e4": diff_1e6,
                    "max_coupling_diff_1e2_vs_1e4": diff_1e2,
                    "invariant_across_tols": bool(diff_1e6 < 1e-13 and diff_1e2 < 1e-13),
                    "by_tol_summary": {
                        tk: {
                            "max_p_cluster_dim": tv["max_p_cluster_dim"],
                            "max_q_cluster_dim": tv["max_q_cluster_dim"],
                            "min_p_overlap_fro2": tv["min_p_overlap_fro2"],
                            "min_q_overlap_fro2": tv["min_q_overlap_fro2"],
                        }
                        for tk, tv in by_tol.items()
                    },
                },
                "sign_change_refinements": sign_brackets,
                "local_min_below_0p1_refinements": local_min_brackets,
                "history_1e4": ref,
            }

    wall = time.perf_counter() - t0
    print(
        f"[P2-dense] {gen_name:14s} ({wall:5.1f}s) | ell_dense_end={cur_ell:.2f} "
        f"ext={extended_windows} inv_init=(E:{len(inv_even)},O:{len(inv_odd)}) "
        f"inv_end=(E:{even_inv_counts[-1]},O:{odd_inv_counts[-1]})",
        flush=True,
    )
    return {
        "generator": gen_name,
        "dt": DT_BASE,
        "dense_save_dt": DENSE_SAVE_DT,
        "dense_ell_end": float(cur_ell),
        "extended_windows": extended_windows,
        "initially_inverted_even_count": len(inv_even),
        "initially_inverted_odd_count": len(inv_odd),
        "ells": ells,
        "even_inverted_counts": even_inv_counts,
        "odd_inverted_counts": odd_inv_counts,
        "channel_diag_dense": ch_diag_list,
        "tracked_channels": tracked_channels,
        "wall_time_s": float(wall),
    }


def _match_final_branches(
    energy_info: dict[str, Any],
    ed_ext: dict[str, Any],
) -> dict[str, Any]:
    """Match final P-block and lowest Q-block eigenvalues to initial N=100 parity-resolved spectrum."""
    ev_even0 = np.asarray(ed_ext["parity_spectrum_N100_low6"]["even_low6"], dtype=np.float64)
    ev_odd0 = np.asarray(ed_ext["parity_spectrum_N100_low6"]["odd_low6"], dtype=np.float64)
    levels_map = {row["level_index"]: row for row in ed_ext["levels_E0_to_E5"]}

    def _match_sector(vals: list[float], ref0: np.ndarray, parity: str) -> list[dict[str, Any]]:
        rows = []
        for slot_i, v in enumerate(vals):
            diffs = np.abs(ref0 - v)
            sec_k = int(np.argmin(diffs))
            glob_k = 2 * sec_k if parity == "even" else 2 * sec_k + 1
            lvl_info = levels_map.get(glob_k)
            rows.append(
                {
                    "block_slot": slot_i,
                    "parity": parity,
                    "eigenvalue_final": float(v),
                    "matched_sector_branch_index": sec_k,
                    "matched_global_branch_index": glob_k,
                    "initial_N100_branch_value": float(ref0[sec_k]),
                    "abs_diff_vs_N100_branch": float(diffs[sec_k]),
                    "cutoff_converged_physical_ref": (
                        bool(lvl_info["cutoff_converged_physical_reference"])
                        if (lvl_info and "cutoff_converged_physical_reference" in lvl_info)
                        else (bool(lvl_info["cutoff_converged_1e10"]) if lvl_info else False)
                    ),
                    "branch_status": (
                        lvl_info["status_label"]
                        if lvl_info
                        else f"finite_matrix_eigenvalue_branch_N{N_CUT_STAR}"
                    ),
                }
            )
        return rows

    p_even_matches = _match_sector(energy_info["energies_p_even"], ev_even0, "even")
    p_odd_matches = _match_sector(energy_info["energies_p_odd"], ev_odd0, "odd")
    q_even_low = _match_sector(energy_info["lowest_q_even"], ev_even0, "even")
    q_odd_low = _match_sector(energy_info["lowest_q_odd"], ev_odd0, "odd")

    matched_p_globals = sorted(
        [r["matched_global_branch_index"] for r in p_even_matches + p_odd_matches]
    )
    return {
        "p_even_matches": p_even_matches,
        "p_odd_matches": p_odd_matches,
        "q_even_lowest3_matches": q_even_low,
        "q_odd_lowest3_matches": q_odd_low,
        "matched_p_global_branch_indices": matched_p_globals,
        "p_matches_lowest3_physical_0_1_2": bool(matched_p_globals == [0, 1, 2]),
    }


def _evaluate_p2_gates(
    r1: dict[str, Any],
    cmp: dict[str, Any],
    ed_ext: dict[str, Any],
    branch_match: dict[str, Any],
) -> dict[str, Any]:
    e_ed_low3 = np.asarray(ed_ext["energies_E0_to_E2_converged"], dtype=np.float64)
    e_p = np.asarray(r1["energy_info"]["energies_p"], dtype=np.float64)
    e_err_raw = np.abs(e_p - e_ed_low3)
    max_e_err_raw = float(np.max(e_err_raw))

    hpq_final_frob = float(r1["r_final"] * r1["norm0"])
    final_gap = float(r1["gap_ckpt"][-1])
    second_order_diag_est = float((hpq_final_frob ** 2) / max(final_gap, 1e-30))

    tier1_checks = {
        "converged_r_lt_1e8": bool(r1["ell_conv_1e8"] is not None),
        "reb_max_lt_1e10": bool(r1["reb_max"] < 1e-10),
        "eps_spec_low3_lt_1e11": bool(r1["eps_spec_low3_max"] < 1e-11),
        "eps_spec_rel_lt_1e11": bool(r1["eps_spec_rel_max"] < 1e-11),
        "eps_frob_lt_1e11": bool(r1["eps_frob_max"] < 1e-11),
        "eps_herm_lt_1e14": bool(r1["eps_herm_max"] < 1e-14),
        "rk4_dt_dt2_traj_lt_1e9": bool(cmp["pass_dt_dt2_traj"]),
        "rk4_dt_dt2_energy_lt_1e11": bool(cmp["pass_dt_dt2_energy"]),
    }
    tier2_checks = {
        "energy_ordering_min_q_gt_max_p": bool(r1["energy_info"]["no_level_swapping_ordering"]),
        "matched_p_branches_are_0_1_2": bool(branch_match["p_matches_lowest3_physical_0_1_2"]),
        "level_identity_ed_err_lt_1e10": bool(max_e_err_raw < 1e-10),
        "ed_cutoff_eps_trunc_low3_lt_1e10": bool(ed_ext["eps_trunc_E0_to_E2"] < 1e-10),
    }
    tier1_pass = bool(all(tier1_checks.values()))
    tier2_pass = bool(all(tier2_checks.values()))

    return {
        "tier1_mathematical_decoupling_pass": tier1_pass,
        "tier1_checks": tier1_checks,
        "tier2_physical_low_energy_pass": tier2_pass,
        "tier2_checks": tier2_checks,
        "weyl_unconditional_bound_final": hpq_final_frob,
        "second_order_diagnostic_estimate_final": second_order_diag_est,
        "physical_energies_E0_E1_E2": [float(v) for v in e_p] if tier2_pass else None,
        "physical_max_energy_err": max_e_err_raw if tier2_pass else None,
        "raw_h_pp_evals_branch_matched_only": [float(v) for v in e_p],
        "raw_max_diff_vs_ed_low3_diagnostic_only": max_e_err_raw,
    }


def _worker_full_run(args: tuple[str, str, float, bool]) -> tuple[str, dict[str, Any]]:
    tag, gen_name, dt, is_primary = args
    h0 = build_aho_hamiltonian(n_cut=N_CUT_STAR, g=G_VAL, omega=OMEGA_VAL)
    spec = GeneratorSpec(name=gen_name, phi=1.0, delta=1.0)
    t0 = time.perf_counter()
    res = integrate_cut(
        h0, spec, dt=dt, ell_max=ELL_MAX, save_dt=SAVE_DT_FULL,
        p_dim=P_DIM, eta_res=DEFAULT_ETA_RES, backend="fast",
        use_parity_split=True,
        refine_alerts=is_primary, max_refinements=16,
        return_even_snapshots=False,
        record_channel_diagnostics=is_primary,
        cluster_tol=1e-4,
    )
    wall = time.perf_counter() - t0
    print(
        f"[P2-full]  {tag:30s} ({wall:6.1f}s) | r_end={res['r_final']:.2e} "
        f"reb={res['reb_max']:.2e} gap_min={res['min_stage_gap_all']:.2e} "
        f"xings={res['total_sign_change_steps']} spec_rel={res['eps_spec_rel_max']:.2e}",
        flush=True,
    )
    return tag, _strip_heavy(res)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    print("=== Stage 1B-P2: Failure-Boundary Characterization at g = 2.0 (p = 3) ===", flush=True)
    ed_ext = run_extended_ed_ladder_e0_to_e5()
    for row in ed_ext["levels_E0_to_E5"]:
        print(
            f"[ED g=2.0] E_{row['level_index']} ({row['parity']:4s}) = {row['energy_at_N100']:.10f} | "
            f"back={row['diff_backward_80_to_100']:.2e} fwd={row['diff_forward_100_to_120']:.2e} | "
            f"{row['status_label']}",
            flush=True,
        )

    # Run all 4 full-horizon 2-step RK4 jobs + 2 dense adaptive jobs across 4 CPU workers
    full_jobs = [
        ("full_g2.00_block_swm_dt2", "block_swm", DT_HALF, False),
        ("full_g2.00_block_swm_dt", "block_swm", DT_BASE, True),
        ("full_g2.00_fixed_sign_pq_dt2", "fixed_sign_pq", DT_HALF, False),
        ("full_g2.00_fixed_sign_pq_dt", "fixed_sign_pq", DT_BASE, True),
    ]

    full_results: dict[str, dict[str, Any]] = {}
    dense_results: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs_full = {ex.submit(_worker_full_run, j): j[0] for j in full_jobs}
        futs_dense = {ex.submit(run_dense_adaptive_both_sectors, gn): gn for gn in ("block_swm", "fixed_sign_pq")}
        for fut in as_completed(list(futs_full.keys()) + list(futs_dense.keys())):
            if fut in futs_full:
                tag, res = fut.result()
                full_results[tag] = res
            else:
                gn = futs_dense[fut]
                dense_results[gn] = fut.result()

    cases: dict[str, Any] = {}
    for gen_name in ("block_swm", "fixed_sign_pq"):
        r1 = full_results[f"full_g2.00_{gen_name}_dt"]
        r2 = full_results[f"full_g2.00_{gen_name}_dt2"]
        cmp = compare_step_sizes(r1, r2, None)
        bmatch = _match_final_branches(r1["energy_info"], ed_ext)
        gates = _evaluate_p2_gates(r1, cmp, ed_ext, bmatch)

        case_obj = {
            "g": G_VAL,
            "omega": OMEGA_VAL,
            "p_dim": P_DIM,
            "n_cut_star": N_CUT_STAR,
            "generator": gen_name,
            "role": "primary" if gen_name == "block_swm" else "diagnostic_baseline",
            "rk4_steps_check": "2-step",
            "eta_alert_note": (
                "Stage-based factor-of-4 speed estimate across 4 RK4 stages; "
                "numerically tested, NOT globally certified over continuous inter-stage intervals. "
                "Per-channel crossing detection in P2 uses two-sided tracked signed gaps and "
                "sector inverted-channel counts rather than relying on the global deepest-dip window."
            ),
            "run_dt": r1,
            "run_dt2_summary": {
                "dt": r2["dt"], "r_final": r2["r_final"], "reb_max": r2["reb_max"],
                "eps_spec_max": r2["eps_spec_max"], "eps_spec_rel_max": r2["eps_spec_rel_max"],
                "eps_spec_low3_max": r2["eps_spec_low3_max"], "eps_frob_max": r2["eps_frob_max"],
                "energies_p": r2["energy_info"]["energies_p"],
                "tracker_diagnostics": r2["tracker_diagnostics"],
                "wall_time_integrate_s": r2["wall_time_integrate_s"],
            },
            "dense_tracking": dense_results[gen_name],
            "rk4_comparison": cmp,
            "branch_matching": bmatch,
            "gates": gates,
        }
        cases[gen_name] = case_obj
        _save_json(RUNS_DIR / f"p2_g2.00_{gen_name}.json", case_obj)

    summary = {
        "stage": "Stage 1B — P2 Failure-Boundary Characterization at g = 2.0",
        "g": G_VAL,
        "omega": OMEGA_VAL,
        "p_dim": P_DIM,
        "n_cut_star": N_CUT_STAR,
        "ed_cutoff_convergence_e0_to_e5": ed_ext,
        "cases": cases,
        "total_wall_time_s": float(time.perf_counter() - t_start),
    }
    _save_json(RESULTS_DIR / "stage1b_p2_summary.json", summary)

    # CSV 1: Block results & gates
    with (RESULTS_DIR / "stage1b_p2_block_results.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "g", "n_cut_star", "generator", "role", "dt", "dt2", "ell_max",
            "r0", "r_final", "ell_conv_1e8", "reb_max", "delta_r_max_plus",
            "min_stage_gap_pq", "min_stage_signed_qp", "sign_change_steps",
            "traj12", "e12", "pass_traj12", "pass_e12",
            "eps_spec_low3_max", "eps_spec_rel_max", "eps_frob_max", "eps_herm_max",
            "tier1_pass", "tier2_pass", "no_level_swapping_ordering",
            "matched_p_global_branches", "weyl_bound_final", "second_order_diag_est_final",
            "rr_hits", "rr_refreshes", "rr_fallbacks_full", "max_active_m", "max_accepted_rho",
            "wall_dt_s",
        ])
        for gn in ("block_swm", "fixed_sign_pq"):
            c = cases[gn]
            rd = c["run_dt"]
            cmp = c["rk4_comparison"]
            gt = c["gates"]
            bm = c["branch_matching"]
            td = rd["tracker_diagnostics"]
            w.writerow([
                G_VAL, N_CUT_STAR, gn, c["role"], DT_BASE, DT_HALF, ELL_MAX,
                f"{rd['r0']:.6e}", f"{rd['r_final']:.6e}",
                "" if rd["ell_conv_1e8"] is None else f"{rd['ell_conv_1e8']:.4f}",
                f"{rd['reb_max']:.3e}", f"{rd['delta_r_max_plus']:.3e}",
                f"{rd['min_stage_gap_all']:.4e}", f"{rd['min_stage_signed_qp']:.4e}",
                rd["total_sign_change_steps"],
                f"{cmp['traj_diff_dt_dt2']:.3e}", f"{cmp['energy_diff_dt_dt2']:.3e}",
                cmp["pass_dt_dt2_traj"], cmp["pass_dt_dt2_energy"],
                f"{rd['eps_spec_low3_max']:.3e}", f"{rd['eps_spec_rel_max']:.3e}",
                f"{rd['eps_frob_max']:.3e}", f"{rd['eps_herm_max']:.3e}",
                gt["tier1_mathematical_decoupling_pass"],
                gt["tier2_physical_low_energy_pass"],
                rd["energy_info"]["no_level_swapping_ordering"],
                str(bm["matched_p_global_branch_indices"]),
                f"{gt['weyl_unconditional_bound_final']:.3e}",
                f"{gt['second_order_diagnostic_estimate_final']:.3e}",
                td["rr_hits"], td["rr_refreshes"], td["rr_fallbacks_full"],
                td["max_active_m"], f"{td['max_accepted_rho']:.3e}",
                f"{rd['wall_time_integrate_s']:.2f}",
            ])

    # CSV 2: Tracked channel summary (all 3 initially inverted channels x 2 generators)
    with (RESULTS_DIR / "stage1b_p2_tracked_channels.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "generator", "channel_id", "sector", "dense_ell_end",
            "init_signed_gap", "final_signed_gap", "min_abs_signed_gap",
            "init_coupling_norm", "max_coupling_norm", "final_coupling_norm",
            "init_lyap", "max_lyap", "pos_lyap_ckpts",
            "n_sign_changes", "crossing_ells", "crossing_res_gaps",
            "n_local_mins_lt_0p1", "min_p_overlap_fro2", "min_q_overlap_fro2",
            "cluster_invariant_1e6_1e4_1e2",
        ])
        for gn in ("block_swm", "fixed_sign_pq"):
            dt_res = cases[gn]["dense_tracking"]
            for cid, ch in dt_res["tracked_channels"].items():
                x_ells = [
                    f"{r['crossing_ell']:.8f}" for r in ch["sign_change_refinements"]
                    if r["crossing_ell"] is not None
                ]
                x_gaps = [
                    f"{r['crossing_residual_gap']:.2e}" for r in ch["sign_change_refinements"]
                    if r["crossing_residual_gap"] is not None
                ]
                cs = ch["cluster_tol_sensitivity"]
                ref = ch["history_1e4"]
                w.writerow([
                    gn, cid, ch["sector"], f"{dt_res['dense_ell_end']:.2f}",
                    f"{ch['init_signed_gap']:.6f}", f"{ch['final_signed_gap']:.6f}",
                    f"{ch['min_abs_signed_gap']:.4e}",
                    f"{ch['init_coupling_norm']:.6f}", f"{ch['max_coupling_norm']:.6f}",
                    f"{ch['final_coupling_norm']:.6f}",
                    f"{ch['init_lyapunov_contrib']:.4e}", f"{ch['max_lyapunov_contrib']:.4e}",
                    ch["positive_lyap_ckpt_count"],
                    len(ch["sign_change_refinements"]), ";".join(x_ells), ";".join(x_gaps),
                    len(ch["local_min_below_0p1_refinements"]),
                    f"{ref['min_p_overlap_fro2']:.10f}", f"{ref['min_q_overlap_fro2']:.10f}",
                    cs["invariant_across_tols"],
                ])

    print(f"=== Stage 1B-P2 complete in {time.perf_counter() - t_start:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
