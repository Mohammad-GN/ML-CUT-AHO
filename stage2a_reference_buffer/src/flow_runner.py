"""Shared Stage 2A Block-SWM flow runner using frozen P0 C/LAPACK integrator (read-only).

Never modifies any frozen Stage 1 or Stage 1B-P0 files. Imports audited P0 modules
strictly read-only and adds:
  - Automatic linearized RK4 step-size selection (dt * ||H_QQ||_2 <= 0.85, exact divisor of save_dt)
  - Full 2-step RK4 convergence check (dt, dt/2) with strict tolerance preservation
  - Both-sector channel-resolved Lyapunov diagnostics & two-sided tracking of inverted channels
  - Separate Tier 1 (mathematical decoupling + numerical accuracy) and Tier 2 (physical validity) gates
  - Sector-resolved residual-aware separation evaluation (d_s, epsilon_s, d_s > 2*epsilon_s)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stage1_matrix_cut_p0.src.diagnostics import (
    DEFAULT_ETA_RES,
    compute_block_channel_diagnostics,
    group_spectral_clusters,
)
from stage1_matrix_cut_p0.src.fast_backend import run_rk4_sector_fast
from stage1_matrix_cut_p0.src.generators import GeneratorSpec
from stage1_matrix_cut_p0.src.hamiltonian import split_parity_sectors
from stage1_matrix_cut_p0.src.integrator import (
    _rk4_step_numpy,
    compare_step_sizes,
    integrate_cut,
)

from .buffer_projector import (
    P_EVEN_PHYS,
    P_ODD_PHYS,
    buffer_parity_ranks,
    extract_physical_low3_from_buffer,
)


def recommend_rk4_dt(h0: np.ndarray, p_dim: int, save_dt: float = 0.05) -> float:
    """Choose largest clean dt dividing save_dt such that dt * ||H_QQ||_2 <= 0.90."""
    hqq = h0[p_dim:, p_dim:]
    hqq_norm = float(np.linalg.norm(hqq, ord=2))
    # Candidate clean step sizes dividing save_dt=0.05 and dense save_dt=0.001
    # Capped at 1.0e-4 so RK4 4th-order accuracy satisfies e12 < 1e-11 even on small N_cut
    candidates = (
        1.0e-4,
        5.0e-5,
        2.5e-5,
        2.0e-5,
        1.25e-5,
        1.0e-5,
        6.25e-6,
        5.0e-6,
        3.125e-6,
        2.5e-6,
    )
    for dt in candidates:
        if dt * hqq_norm <= 0.90:
            # Verify exact division of save_dt and 0.001
            r1 = save_dt / dt
            r2 = 0.001 / dt
            if abs(r1 - round(r1)) < 1e-9 and (dt >= 0.001 or abs(r2 - round(r2)) < 1e-9):
                return dt
    return candidates[-1]


def _select_best_cluster(
    evals: np.ndarray, evecs: np.ndarray, u_prev: np.ndarray, cluster_tol: float = 1e-4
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


def track_inverted_channels_dense(
    h0: np.ndarray,
    p_dim: int,
    dt: float,
    spec: GeneratorSpec,
    dense_ell_max: float = 0.20,
    dense_save_dt: float = 0.001,
    cluster_tol: float = 1e-4,
) -> dict[str, Any]:
    """Run dense both-sector snapshots via run_rk4_sector_fast and track all initially inverted channels."""
    he0, ho0, p_even, p_odd, _, _ = split_parity_sectors(h0, p_dim=p_dim)

    def _find_inverted(h_sec: np.ndarray, p_s: int, sec_name: str) -> list[dict[str, Any]]:
        ep, up = np.linalg.eigh(h_sec[:p_s, :p_s])
        eq, uq = np.linalg.eigh(h_sec[p_s:, p_s:])
        pairs = []
        for a in range(p_s):
            for alpha in range(eq.size):
                sg = float(eq[alpha] - ep[a])
                if sg < 0.0:
                    pairs.append(
                        {
                            "channel_id": f"{sec_name}_p{a}_q{alpha}",
                            "sector": sec_name,
                            "p_init_idx": int(a),
                            "q_init_idx": int(alpha),
                            "init_signed_gap": sg,
                            "u_p_init": up[:, a].copy(),
                            "u_q_init": uq[:, alpha].copy(),
                        }
                    )
        return pairs

    inv_even = _find_inverted(he0, p_even, "even")
    inv_odd = _find_inverted(ho0, p_odd, "odd")

    save_every = max(1, int(round(dense_save_dt / dt)))
    n_steps = int(round(dense_ell_max / dt))
    # Align n_steps to exact multiple of save_every
    n_steps = (n_steps // save_every) * save_every
    if n_steps == 0:
        n_steps = save_every

    res_e = run_rk4_sector_fast(he0, p_even, spec, dt, n_steps, save_every, 0.0, DEFAULT_ETA_RES)
    res_o = run_rk4_sector_fast(ho0, p_odd, spec, dt, n_steps, save_every, 0.0, DEFAULT_ETA_RES)
    snaps_e = res_e["snapshots"]
    snaps_o = res_o["snapshots"]
    n_saves = snaps_e.shape[0]
    ells = [float(j * save_every * dt) for j in range(n_saves)]

    # Channel Lyapunov diagnostics at every dense checkpoint
    max_pos_sum = 0.0
    pos_ckpts = 0
    inv_even_end = 0
    inv_odd_end = 0
    for j in range(n_saves):
        ce = compute_block_channel_diagnostics(snaps_e[j], spec.name, p_even, spec.phi, spec.delta, cluster_tol)
        co = compute_block_channel_diagnostics(snaps_o[j], spec.name, p_odd, spec.phi, spec.delta, cluster_tol)
        ps = ce["positive_channel_sum"] + co["positive_channel_sum"]
        if ps > max_pos_sum:
            max_pos_sum = ps
        if (ce["positive_channel_count"] + co["positive_channel_count"]) > 0:
            pos_ckpts += 1
        if j == n_saves - 1:
            inv_even_end = int(ce["inverted_channel_count"])
            inv_odd_end = int(co["inverted_channel_count"])

    tracked_summary: dict[str, Any] = {}
    for ch_list, snaps, p_s in ((inv_even, snaps_e, p_even), (inv_odd, snaps_o, p_odd)):
        for ch in ch_list:
            up_prev = ch["u_p_init"][:, None]
            uq_prev = ch["u_q_init"][:, None]
            sg_hist, cn_hist, ly_hist = [], [], []
            min_p_ov, min_q_ov = 1.0, 1.0
            crossings: list[dict[str, Any]] = []
            prev_sg: float | None = None
            prev_up, prev_uq = up_prev, uq_prev

            for j in range(n_saves):
                mat = snaps[j]
                ep, up = np.linalg.eigh(mat[:p_s, :p_s])
                eq, uq = np.linalg.eigh(mat[p_s:, p_s:])
                pi, up_b, scp = _select_best_cluster(ep, up, up_prev, cluster_tol)
                qi, uq_b, scq = _select_best_cluster(eq, uq, uq_prev, cluster_tol)
                min_p_ov = min(min_p_ov, scp)
                min_q_ov = min(min_q_ov, scq)
                sg = float(np.mean(eq[qi]) - np.mean(ep[pi]))
                hpq_sub = up_b.T @ mat[:p_s, p_s:] @ uq_b
                cn = float(np.linalg.norm(hpq_sub, ord="fro"))
                dlam = ep[pi][:, None] - eq[qi][None, :]
                ly = float(np.sum(-2.0 * spec.phi * dlam * np.tanh(dlam / spec.delta) * (hpq_sub * hpq_sub)))

                if prev_sg is not None and ((prev_sg <= 0.0) != (sg <= 0.0)):
                    # Refine sign-changing bracket via bisection to <= 1e-10
                    m_loc = snaps[j - 1].copy()
                    lo_t, hi_t = ells[j - 1], ells[j]
                    n_sub = max(1, int(round((hi_t - lo_t) / dt)))
                    dt_sub = (hi_t - lo_t) / float(n_sub)
                    up_l, uq_l = prev_up, prev_uq
                    s_l = prev_sg
                    x_ell = None
                    x_gap = None
                    for k in range(n_sub):
                        lk = lo_t + k * dt_sub
                        m_prev = m_loc
                        m_loc, _, _, _ = _rk4_step_numpy(m_loc, spec, p_s, dt_sub)
                        ep2, up2 = np.linalg.eigh(m_loc[:p_s, :p_s])
                        eq2, uq2 = np.linalg.eigh(m_loc[p_s:, p_s:])
                        pi2, up_b2, _ = _select_best_cluster(ep2, up2, up_l, cluster_tol)
                        qi2, uq_b2, _ = _select_best_cluster(eq2, uq2, uq_l, cluster_tol)
                        s2 = float(np.mean(eq2[qi2]) - np.mean(ep2[pi2]))
                        if (s_l <= 0.0) != (s2 <= 0.0):
                            a_t, b_t = lk, lk + dt_sub
                            m_a = m_prev
                            while b_t - a_t > 1e-10:
                                mh = 0.5 * (b_t - a_t)
                                m_m, _, _, _ = _rk4_step_numpy(m_a, spec, p_s, mh)
                                epm, upm = np.linalg.eigh(m_m[:p_s, :p_s])
                                eqm, uqm = np.linalg.eigh(m_m[p_s:, p_s:])
                                pim, upbm, _ = _select_best_cluster(epm, upm, up_l, cluster_tol)
                                qim, uqbm, _ = _select_best_cluster(eqm, uqm, uq_l, cluster_tol)
                                sm = float(np.mean(eqm[qim]) - np.mean(epm[pim]))
                                if (s_l <= 0.0) != (sm <= 0.0):
                                    b_t = a_t + mh
                                else:
                                    a_t = a_t + mh
                                    m_a = m_m
                                    s_l = sm
                                    up_l, uq_l = upbm, uqbm
                            x_ell = 0.5 * (a_t + b_t)
                            x_gap = abs(s_l)
                            break
                        s_l, up_l, uq_l = s2, up_b2, uq_b2
                    crossings.append({"crossing_ell": x_ell, "crossing_res_gap": x_gap})

                sg_hist.append(sg)
                cn_hist.append(cn)
                ly_hist.append(ly)
                prev_sg = sg
                prev_up, prev_uq = up_b, uq_b
                up_prev, uq_prev = up_b, uq_b

            tracked_summary[ch["channel_id"]] = {
                "sector": ch["sector"],
                "init_signed_gap": float(sg_hist[0]),
                "end_signed_gap": float(sg_hist[-1]),
                "min_abs_signed_gap": float(np.min(np.abs(sg_hist))),
                "init_coupling_norm": float(cn_hist[0]),
                "end_coupling_norm": float(cn_hist[-1]),
                "init_lyap": float(ly_hist[0]),
                "max_lyap": float(max(ly_hist)),
                "min_p_overlap_fro2": float(min_p_ov),
                "min_q_overlap_fro2": float(min_q_ov),
                "crossings": crossings,
            }

    return {
        "dense_ell_end": float(ells[-1]),
        "dense_save_dt": float(save_every * dt),
        "inv_even_init": len(inv_even),
        "inv_odd_init": len(inv_odd),
        "inv_even_end": inv_even_end,
        "inv_odd_end": inv_odd_end,
        "max_pos_lyap_sum": float(max_pos_sum),
        "pos_lyap_ckpts": int(pos_ckpts),
        "tracked_channels": tracked_summary,
    }


def match_sector_branches(
    he_init: np.ndarray,
    ho_init: np.ndarray,
    he_final: np.ndarray,
    ho_final: np.ndarray,
    p_even_buf: int,
    p_odd_buf: int,
) -> dict[str, Any]:
    """Match final P_buf physical slots (and buffer slots) to initial finite-matrix parity spectrum."""
    ev_e0 = np.linalg.eigvalsh(he_init)
    ev_o0 = np.linalg.eigvalsh(ho_init)
    ep_e = np.linalg.eigvalsh(he_final[:p_even_buf, :p_even_buf])
    ep_o = np.linalg.eigvalsh(ho_final[:p_odd_buf, :p_odd_buf])
    eq_e = np.linalg.eigvalsh(he_final[p_even_buf:, p_even_buf:])
    eq_o = np.linalg.eigvalsh(ho_final[p_odd_buf:, p_odd_buf:])

    def _m(vals: np.ndarray, ref0: np.ndarray, parity: str) -> list[dict[str, Any]]:
        out = []
        for idx_slot, v in enumerate(vals):
            diffs = np.abs(ref0 - v)
            k = int(np.argmin(diffs))
            glob = 2 * k if parity == "even" else 2 * k + 1
            out.append(
                {
                    "slot": int(idx_slot),
                    "parity": parity,
                    "val": float(v),
                    "sector_branch": k,
                    "global_branch": glob,
                    "diff_vs_init_branch": float(diffs[k]),
                }
            )
        return out

    pe_m = _m(ep_e, ev_e0, "even")
    po_m = _m(ep_o, ev_o0, "odd")
    qe_m = _m(eq_e[:2], ev_e0, "even")
    qo_m = _m(eq_o[:2], ev_o0, "odd")

    phys_branches = sorted(
        [r["global_branch"] for r in pe_m[:P_EVEN_PHYS]]
        + [r["global_branch"] for r in po_m[:P_ODD_PHYS]]
    )
    all_buf_branches = sorted([r["global_branch"] for r in pe_m + po_m])

    return {
        "p_even_matches": pe_m,
        "p_odd_matches": po_m,
        "q_even_low2_matches": qe_m,
        "q_odd_low2_matches": qo_m,
        "matched_phys_low3_branches": phys_branches,
        "matched_all_buf_branches": all_buf_branches,
        "phys_slots_match_0_1_2": bool(phys_branches == [0, 1, 2]),
    }


def run_block_swm_case(
    h0: np.ndarray,
    p_buf: int,
    ed_low3_ref: list[float],
    ed_eps_trunc: float,
    ell_max: float = 3.0,
    save_dt: float = 0.05,
    dt_override: float | None = None,
    run_dense_if_inverted: bool = True,
    case_label: str = "",
) -> dict[str, Any]:
    """Run full 2-step Block-SWM experiment on H(0) with projector dimension p_buf."""
    t_all = time.perf_counter()
    p_even_buf, p_odd_buf = buffer_parity_ranks(p_buf)
    he0, ho0, pe_check, po_check, _, _ = split_parity_sectors(h0, p_dim=p_buf)
    assert pe_check == p_even_buf and po_check == p_odd_buf

    spec = GeneratorSpec(name="block_swm", phi=1.0, delta=1.0)
    dt = recommend_rk4_dt(h0, p_buf, save_dt=save_dt) if dt_override is None else float(dt_override)
    dt2 = 0.5 * dt

    # Initial (ell=0) sector separation & Lyapunov diagnostics
    init_sep = extract_physical_low3_from_buffer(he0, ho0, p_even_buf, p_odd_buf)
    ch0_e = compute_block_channel_diagnostics(he0, "block_swm", p_even_buf, 1.0, 1.0)
    ch0_o = compute_block_channel_diagnostics(ho0, "block_swm", p_odd_buf, 1.0, 1.0)
    init_lyap_total = float(ch0_e["total_lyapunov_deriv"] + ch0_o["total_lyapunov_deriv"])
    init_pos_sum = float(ch0_e["positive_channel_sum"] + ch0_o["positive_channel_sum"])

    # Full-horizon dt and dt/2 runs
    r1 = integrate_cut(
        h0, spec, dt=dt, ell_max=ell_max, save_dt=save_dt,
        p_dim=p_buf, eta_res=DEFAULT_ETA_RES, backend="fast",
        use_parity_split=True, refine_alerts=True, max_refinements=12,
        save_full_final=True, return_even_snapshots=False,
        record_channel_diagnostics=True, cluster_tol=1e-4,
    )
    r2 = integrate_cut(
        h0, spec, dt=dt2, ell_max=ell_max, save_dt=save_dt,
        p_dim=p_buf, eta_res=DEFAULT_ETA_RES, backend="fast",
        use_parity_split=True, refine_alerts=False,
        save_full_final=True, return_even_snapshots=False,
        record_channel_diagnostics=False, cluster_tol=1e-4,
    )

    # Extract physical low-3 from final decoupled buffer blocks
    he_f1, ho_f1, _, _, _, _ = split_parity_sectors(r1["h_final"], p_dim=p_buf)
    he_f2, ho_f2, _, _, _, _ = split_parity_sectors(r2["h_final"], p_dim=p_buf)
    final_sep = extract_physical_low3_from_buffer(he_f1, ho_f1, p_even_buf, p_odd_buf)
    final_sep_dt2 = extract_physical_low3_from_buffer(he_f2, ho_f2, p_even_buf, p_odd_buf)

    # RK4 2-step comparison on full buffer energies AND physical low-3 energies
    cmp = compare_step_sizes(r1, r2, None)
    e_phys_1 = np.asarray(final_sep["energies_phys_low3_sorted"], dtype=np.float64)
    e_phys_2 = np.asarray(final_sep_dt2["energies_phys_low3_sorted"], dtype=np.float64)
    e12_phys = float(np.max(np.abs(e_phys_1 - e_phys_2)))

    # Branch matching against initial finite-matrix parity spectrum
    bmatch = match_sector_branches(he0, ho0, he_f1, ho_f1, p_even_buf, p_odd_buf)

    # Post-hoc ED comparison (STRICTLY post-hoc; never used as input)
    e_ed = np.asarray(ed_low3_ref, dtype=np.float64)
    e_err_vec = np.abs(e_phys_1 - e_ed)
    max_e_err = float(np.max(e_err_vec))
    gap1_err = float(abs((e_phys_1[1] - e_phys_1[0]) - (e_ed[1] - e_ed[0])))
    gap2_err = float(abs((e_phys_1[2] - e_phys_1[0]) - (e_ed[2] - e_ed[0])))

    # Channel-wise positive Lyapunov check across all full-horizon checkpoints
    max_pos_lyap_full = max(c["positive_channel_sum"] for c in r1["channel_diag_ckpt"])
    pos_lyap_ckpts_full = sum(1 for c in r1["channel_diag_ckpt"] if c["positive_channel_count"] > 0)

    # Dense both-sector tracking when initial inversions exist (or always on [0, 0.20] if requested)
    dense_info = None
    if run_dense_if_inverted and init_sep["total_inverted_buf_all"] > 0:
        dense_info = track_inverted_channels_dense(
            h0, p_dim=p_buf, dt=dt, spec=spec,
            dense_ell_max=min(0.25, ell_max), dense_save_dt=0.001,
        )

    # Strict Tier 1 (Mathematical decoupling + numerical accuracy) & Tier 2 (Physical validity)
    tier1_checks = {
        "converged_r_lt_1e8": bool(r1["ell_conv_1e8"] is not None),
        "reb_max_lt_1e10": bool(r1["reb_max"] < 1e-10),
        "eps_spec_low3_lt_1e11": bool(r1["eps_spec_low3_max"] < 1e-11),
        "eps_spec_rel_lt_1e11": bool(r1["eps_spec_rel_max"] < 1e-11),
        "eps_frob_lt_1e11": bool(r1["eps_frob_max"] < 1e-11),
        "eps_herm_lt_1e14": bool(r1["eps_herm_max"] < 1e-14),
        "rk4_traj12_lt_1e9": bool(cmp["pass_dt_dt2_traj"]),
        "rk4_e12_buf_lt_1e11": bool(cmp["pass_dt_dt2_energy"]),
        "rk4_e12_phys_lt_1e11": bool(e12_phys < 1e-11),
        "zero_positive_lyap_channels": bool(pos_lyap_ckpts_full == 0),
    }
    tier2_checks = {
        "sector_d_s_gt_2eps": bool(final_sep["both_sectors_d_s_gt_2eps"]),
        "alternating_parity_order": bool(final_sep["alternating_parity_order"]),
        "phys_slots_match_0_1_2": bool(bmatch["phys_slots_match_0_1_2"]),
        "ed_low3_err_lt_1e10": bool(max_e_err < 1e-10),
        "ed_cutoff_eps_trunc_lt_1e10": bool(ed_eps_trunc < 1e-10),
    }
    tier1_pass = bool(all(tier1_checks.values()))
    tier2_pass = bool(all(tier2_checks.values()))

    # Strip large arrays from r1 before saving
    r1_clean = {k: v for k, v in r1.items() if k not in ("h_final", "even_snapshots", "channel_diag_ckpt")}
    r1_clean["channel_diag_summary"] = {
        "init_total_lyap": init_lyap_total,
        "init_pos_lyap_sum": init_pos_sum,
        "max_pos_lyap_full": float(max_pos_lyap_full),
        "pos_lyap_ckpts_full": int(pos_lyap_ckpts_full),
        "lyap_total_history": [float(c["total_lyapunov_deriv"]) for c in r1["channel_diag_ckpt"]],
        "inv_count_history": [int(c["inverted_channel_count"]) for c in r1["channel_diag_ckpt"]],
    }

    wall_total = time.perf_counter() - t_all
    return {
        "case_label": case_label,
        "n_cut": int(h0.shape[0]),
        "p_buf": int(p_buf),
        "p_even_buf": int(p_even_buf),
        "p_odd_buf": int(p_odd_buf),
        "p_even_phys": P_EVEN_PHYS,
        "p_odd_phys": P_ODD_PHYS,
        "dt": float(dt),
        "dt2": float(dt2),
        "dt_hqq_norm": float(dt * np.linalg.norm(h0[p_buf:, p_buf:], ord=2)),
        "ell_max": float(ell_max),
        "init_separation": init_sep,
        "final_separation": final_sep,
        "run_dt": r1_clean,
        "run_dt2_summary": {
            "dt": float(dt2),
            "r_final": float(r2["r_final"]),
            "reb_max": float(r2["reb_max"]),
            "eps_spec_low3_max": float(r2["eps_spec_low3_max"]),
            "eps_spec_rel_max": float(r2["eps_spec_rel_max"]),
            "wall_time_integrate_s": float(r2["wall_time_integrate_s"]),
        },
        "rk4_comparison": {
            "traj12": float(cmp["traj_diff_dt_dt2"]),
            "e12_buf": float(cmp["energy_diff_dt_dt2"]),
            "e12_phys": float(e12_phys),
            "pass_traj12": bool(cmp["pass_dt_dt2_traj"]),
            "pass_e12_buf": bool(cmp["pass_dt_dt2_energy"]),
            "pass_e12_phys": bool(e12_phys < 1e-11),
        },
        "branch_matching": bmatch,
        "dense_inverted_tracking": dense_info,
        "gates": {
            "tier1_pass": tier1_pass,
            "tier1_checks": tier1_checks,
            "tier2_pass": tier2_pass,
            "tier2_checks": tier2_checks,
            "physical_energies_E0_E1_E2": [float(v) for v in e_phys_1] if tier2_pass else None,
            "physical_energies_err_abs": [float(v) for v in e_err_vec] if tier2_pass else None,
            "physical_max_energy_err": max_e_err if tier2_pass else None,
            "physical_gap_errs_abs": (
                {"E1_minus_E0": gap1_err, "E2_minus_E0": gap2_err} if tier2_pass else None
            ),
            "raw_phys_slots_evals_diagnostic_only": [float(v) for v in e_phys_1],
            "raw_max_diff_vs_ed_diagnostic_only": max_e_err,
        },
        "wall_time_case_total_s": float(wall_total),
    }
