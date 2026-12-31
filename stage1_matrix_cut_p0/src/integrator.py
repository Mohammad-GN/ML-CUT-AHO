"""High-level Stage 1 RK4 integrator with gap monitoring and local refinement.

Supports both:
  - ``backend="fast"`` : validated C/LAPACK/OpenBLAS float64 RK4 kernel
  - ``backend="numpy"``: pure-NumPy float64 reference implementation

Automatically splits exact parity-conserving matrices into even/odd sectors for
speed and lower eigensolver overhead, while preserving full-matrix execution
for non-parity-conserving or tiny systems (such as Test R1).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from .diagnostics import (
    DEFAULT_ETA_RES,
    REB_EPS,
    compute_block_channel_diagnostics,
    compute_block_resonance_diagnostics,
    compute_delta_r_max_plus,
    compute_full_diag_min_gap,
    compute_parity_sector_resonance_diagnostics,
    compute_reb_max,
    compute_residual_full,
    compute_residual_target,
    compute_suffix_ell_conv,
    extract_energies_objective1,
    extract_energies_objective2,
    extract_energies_objective2_parity,
    spectral_invariance_metrics,
)
from .fast_backend import run_rk4_sector_fast
from .generators import GeneratorSpec, commutator_rhs_sym, compute_generator
from .hamiltonian import (
    is_parity_block_diagonal,
    reconstruct_from_parity,
    split_parity_sectors,
)


def _rk4_step_numpy(
    m: np.ndarray, spec: GeneratorSpec, p_dim: int, dt: float
) -> tuple[np.ndarray, list[dict[str, float]], float, float]:
    """Single pure-NumPy RK4 step with stage-level gap, eta-norm, and speed bound tracking."""

    def _stage(mat: np.ndarray) -> tuple[np.ndarray, dict[str, float], float, float]:
        eta = compute_generator(mat, spec, p_dim=p_dim)
        rhs = commutator_rhs_sym(eta, mat)
        if spec.objective == "full":
            gd = compute_full_diag_min_gap(mat)
            ginfo = {
                "min_gap_all": gd["delta_min_all"],
                "min_gap_coupled": gd["delta_min_coupled"],
                "min_signed_qp": gd["delta_min_all"],
            }
            enorm = float(np.sqrt(0.5 * np.sum(eta * eta)))
            hpq_norm = float(np.linalg.norm(mat, ord="fro"))
        else:
            if p_dim == 0 or p_dim >= mat.shape[0]:
                ginfo = {
                    "min_gap_all": float("inf"),
                    "min_gap_coupled": float("inf"),
                    "min_signed_qp": float("inf"),
                }
                enorm = 0.0
                hpq_norm = 0.0
            else:
                ep = np.linalg.eigvalsh(mat[:p_dim, :p_dim])
                eq = np.linalg.eigvalsh(mat[p_dim:, p_dim:])
                sgn = eq[None, :] - ep[:, None]
                mg = float(np.min(np.abs(sgn)))
                ginfo = {
                    "min_gap_all": mg,
                    "min_gap_coupled": mg,
                    "min_signed_qp": float(np.min(sgn)),
                }
                enorm = float(np.linalg.norm(eta[:p_dim, p_dim:], ord=2))
                hpq_norm = float(np.linalg.norm(mat[:p_dim, p_dim:], ord=2))
        return rhs, ginfo, enorm, hpq_norm

    k1, g1, n1, h1 = _stage(m)
    m2 = 0.5 * ((m + 0.5 * dt * k1) + (m + 0.5 * dt * k1).T)
    k2, g2, n2, h2 = _stage(m2)
    m3 = 0.5 * ((m + 0.5 * dt * k2) + (m + 0.5 * dt * k2).T)
    k3, g3, n3, h3 = _stage(m3)
    m4 = 0.5 * ((m + dt * k3) + (m + dt * k3).T)
    k4, g4, n4, h4 = _stage(m4)

    m_next = m + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    if not np.all(np.isfinite(m_next)):
        raise FloatingPointError(f"Non-finite matrix encountered in {spec.name}.")
    m_next = 0.5 * (m_next + m_next.T)
    step_speed = max(
        4.0 * dt * n1 * h1,
        4.0 * dt * n2 * h2,
        4.0 * dt * n3 * h3,
        4.0 * dt * n4 * h4,
    )
    return m_next, [g1, g2, g3, g4], max(n1, n2, n3, n4), float(step_speed)


def _run_rk4_sector_numpy(
    m0: np.ndarray,
    p_dim: int,
    spec: GeneratorSpec,
    dt: float,
    n_steps: int,
    save_every: int,
    l0: float = 0.0,
    eta_res: float = DEFAULT_ETA_RES,
    max_alerts: int = 16,
) -> dict[str, Any]:
    """Pure-NumPy reference RK4 loop matching ``run_rk4_sector_fast``."""
    if n_steps % save_every != 0:
        raise ValueError(
            f"n_steps={n_steps} must be an exact multiple of save_every={save_every}."
        )
    n = m0.shape[0]
    n_saves = n_steps // save_every + 1
    snapshots = np.empty((n_saves, n, n), dtype=np.float64)
    m = m0.astype(np.float64, copy=True)
    snapshots[0] = m
    save_idx = 1

    min_all = float("inf")
    min_cpl = float("inf")
    min_ell = l0
    min_sgn = float("inf")
    max_enorm = 0.0
    max_step_speed = 0.0
    prev_sgn: float | None = None
    alerts: list[dict[str, Any]] = []
    total_crossings = 0
    in_alert = False
    window_alert_idx = -1
    window_min_gap = float("inf")
    stage_fracs = (0.0, 0.5, 0.5, 1.0)

    for step in range(n_steps):
        l_step = l0 + step * dt
        m_start = m.copy()
        m, gs, enorm, step_speed = _rk4_step_numpy(m, spec, p_dim, dt)
        if enorm > max_enorm:
            max_enorm = enorm
        if step_speed > max_step_speed:
            max_step_speed = step_speed
        eta_alert = max(5.0 * float(eta_res), float(eta_res) + step_speed)

        below = False
        crossed = False
        step_min_gap = float("inf")
        for frac, gi in zip(stage_fracs, gs):
            if gi["min_gap_all"] < min_all:
                min_all = gi["min_gap_all"]
            if gi["min_gap_coupled"] < min_cpl:
                min_cpl = gi["min_gap_coupled"]
                min_ell = l_step + frac * dt
            if gi["min_signed_qp"] < min_sgn:
                min_sgn = gi["min_signed_qp"]
            gc = gi["min_gap_coupled"] if spec.objective == "full" else gi["min_gap_all"]
            if gc < step_min_gap:
                step_min_gap = gc
            if gc <= eta_alert:
                below = True
            if spec.objective == "block":
                if prev_sgn is not None and ((prev_sgn < 0.0) != (gi["min_signed_qp"] < 0.0)):
                    crossed = True
                prev_sgn = gi["min_signed_qp"]

        if crossed:
            total_crossings += 1
        reason = (2 if crossed else 0) | (1 if below else 0)
        if crossed:
            if len(alerts) < max_alerts:
                alerts.append(
                    {
                        "step": step,
                        "ell_start": float(l_step),
                        "ell_end": float(l_step + dt),
                        "reason": int(reason),
                        "mat_start": m_start,
                    }
                )
        elif below:
            if not in_alert:
                in_alert = True
                window_min_gap = step_min_gap
                if len(alerts) < max_alerts:
                    window_alert_idx = len(alerts)
                    alerts.append(
                        {
                            "step": step,
                            "ell_start": float(l_step),
                            "ell_end": float(l_step + dt),
                            "reason": int(reason),
                            "mat_start": m_start,
                        }
                    )
                else:
                    window_alert_idx = -1
            elif window_alert_idx >= 0 and step_min_gap < window_min_gap:
                window_min_gap = step_min_gap
                alerts[window_alert_idx] = {
                    "step": step,
                    "ell_start": float(l_step),
                    "ell_end": float(l_step + dt),
                    "reason": int(reason),
                    "mat_start": m_start,
                }
        else:
            in_alert = False
            window_alert_idx = -1
            window_min_gap = float("inf")

        if (step + 1) % save_every == 0:
            snapshots[save_idx] = m
            save_idx += 1

    return {
        "m_final": m,
        "snapshots": snapshots,
        "min_stage_gap_all": float(min_all),
        "min_stage_gap_coupled": float(min_cpl),
        "min_stage_gap_ell": float(min_ell),
        "min_stage_signed_qp": float(min_sgn),
        "max_eta_norm": float(max_enorm),
        "final_signed_qp": float(prev_sgn if prev_sgn is not None else float("inf")),
        "total_crossings": int(total_crossings),
        "alerts": alerts,
        "tracker_diagnostics": {
            "rr_hits": 0,
            "rr_refreshes": 0,
            "rr_fallbacks_full": 0,
            "weyl_hits": 0,
            "weyl_refreshes": 0,
            "max_active_m": int(max(0, n - p_dim)),
            "max_accepted_rho": 0.0,
            "max_rejected_rho": 0.0,
            "max_vu_ref": 0.0,
            "max_step_gap_speed_bound": float(max_step_speed),
        },
    }


def _refine_alert_bracket(
    alert: dict[str, Any],
    p_dim: int,
    spec: GeneratorSpec,
    dt_base: float,
    eta_res: float,
    max_substeps: int = 1000,
    bisect_tol: float = 1e-10,
) -> dict[str, Any]:
    """Locally refine a flagged RK4 step [l_k, l_{k+1}] to resolve min gap / crossing.

    Sub-integrates with step dt_loc = dt_base / 1000 (or coarser when non-crossing),
    and bisects any sign-changing sub-bracket down to width <= ``bisect_tol``.
    """
    m0 = alert["mat_start"]
    l_start = float(alert["ell_start"])
    l_end = float(alert["ell_end"])
    reason = int(alert["reason"])

    n_sub = 1000 if (reason & 2) else 100
    n_sub = min(n_sub, max_substeps)
    dt_loc = dt_base / float(n_sub)

    def _signed_gap(mat: np.ndarray) -> float:
        if spec.objective == "block":
            ep = np.linalg.eigvalsh(mat[:p_dim, :p_dim])
            eq = np.linalg.eigvalsh(mat[p_dim:, p_dim:])
            return float(np.min(eq[None, :] - ep[:, None]))
        return compute_full_diag_min_gap(mat)["delta_min_coupled"]

    def _abs_gap(mat: np.ndarray) -> float:
        if spec.objective == "block":
            ep = np.linalg.eigvalsh(mat[:p_dim, :p_dim])
            eq = np.linalg.eigvalsh(mat[p_dim:, p_dim:])
            return float(np.min(np.abs(eq[None, :] - ep[:, None])))
        return compute_full_diag_min_gap(mat)["delta_min_coupled"]

    m = m0.copy()
    best_gap = _abs_gap(m)
    best_ell = l_start
    prev_s = _signed_gap(m)
    crossing_ell: float | None = None
    crossing_gap: float | None = None

    for k in range(n_sub):
        lk = l_start + k * dt_loc
        m_prev = m
        m, _, _, _ = _rk4_step_numpy(m, spec, p_dim, dt_loc)
        ag = _abs_gap(m)
        if ag < best_gap:
            best_gap = ag
            best_ell = lk + dt_loc
        sg = _signed_gap(m)
        if (
            spec.objective == "block"
            and crossing_ell is None
            and ((prev_s < 0.0) != (sg < 0.0))
        ):
            # Bisect [lk, lk + dt_loc] to width <= bisect_tol
            lo_t, hi_t = lk, lk + dt_loc
            m_lo = m_prev
            s_lo = prev_s
            while hi_t - lo_t > bisect_tol:
                mid_h = 0.5 * (hi_t - lo_t)
                m_mid, _, _, _ = _rk4_step_numpy(m_lo, spec, p_dim, mid_h)
                s_mid = _signed_gap(m_mid)
                if (s_lo < 0.0) != (s_mid < 0.0):
                    hi_t = lo_t + mid_h
                else:
                    lo_t = lo_t + mid_h
                    m_lo = m_mid
                    s_lo = s_mid
            crossing_ell = 0.5 * (lo_t + hi_t)
            crossing_gap = abs(s_lo)
        prev_s = sg

    return {
        "ell_start": l_start,
        "ell_end": l_end,
        "reason": reason,
        "n_substeps": n_sub,
        "dt_local": dt_loc,
        "refined_min_gap": float(best_gap),
        "refined_min_gap_ell": float(best_ell),
        "crossing_ell": float(crossing_ell) if crossing_ell is not None else None,
        "crossing_residual_gap": float(crossing_gap) if crossing_gap is not None else None,
        "eta_res": float(eta_res),
    }


def _check_grid_alignment(dt: float, save_dt: float, ell_max: float) -> tuple[int, int]:
    save_every_f = save_dt / dt
    save_every = int(round(save_every_f))
    if save_every < 1 or abs(save_every * dt - save_dt) > 1e-12 * max(1.0, save_dt):
        raise ValueError(
            f"save_dt={save_dt} must be an exact integer multiple of dt={dt}."
        )
    n_saves_f = ell_max / save_dt
    n_saves = int(round(n_saves_f))
    if n_saves < 1 or abs(n_saves * save_dt - ell_max) > 1e-12 * max(1.0, ell_max):
        raise ValueError(
            f"ell_max={ell_max} must be an exact integer multiple of save_dt={save_dt}."
        )
    return n_saves * save_every, save_every


def integrate_cut(
    h0: np.ndarray,
    spec: GeneratorSpec,
    dt: float,
    ell_max: float,
    save_dt: float = 0.05,
    p_dim: int = 3,
    eta_res: float = DEFAULT_ETA_RES,
    backend: str = "fast",
    use_parity_split: bool = True,
    refine_alerts: bool = True,
    max_refinements: int = 8,
    save_full_final: bool = False,
    return_even_snapshots: bool = False,
    record_channel_diagnostics: bool = False,
    cluster_tol: float = 1e-4,
) -> dict[str, Any]:
    """Integrate exact finite-matrix CUT flow from l=0 to l=ell_max.

    All checkpoints l_j = j * save_dt are exact integer multiples of dt so
    comparisons across dt, dt/2, and dt/4 occur on identical common grid points.
    """
    n_steps, save_every = _check_grid_alignment(dt, save_dt, ell_max)
    n_saves = n_steps // save_every + 1
    ells = np.array([j * save_dt for j in range(n_saves)], dtype=np.float64)

    h0 = np.asarray(h0, dtype=np.float64)
    norm0 = float(np.linalg.norm(h0, ord="fro"))
    evals0 = np.linalg.eigvalsh(h0)

    can_split = (
        use_parity_split
        and h0.shape[0] >= 4
        and is_parity_block_diagonal(h0, tol=0.0)
    )
    runner = run_rk4_sector_fast if backend == "fast" else _run_rk4_sector_numpy

    t0 = time.perf_counter()
    if can_split:
        he0, ho0, p_even, p_odd, even_idx, odd_idx = split_parity_sectors(h0, p_dim=p_dim)
        res_e = runner(he0, p_even, spec, dt, n_steps, save_every, 0.0, eta_res)
        res_o = runner(ho0, p_odd, spec, dt, n_steps, save_every, 0.0, eta_res)
        wall_int = time.perf_counter() - t0
    else:
        res_f = runner(h0, p_dim, spec, dt, n_steps, save_every, 0.0, eta_res)
        wall_int = time.perf_counter() - t0

    # Evaluate checkpoint diagnostics on exact common grid {l_j}
    residuals = np.empty(n_saves, dtype=np.float64)
    eps_spec_arr = np.empty(n_saves, dtype=np.float64)
    eps_spec_rel_arr = np.empty(n_saves, dtype=np.float64)
    eps_spec_low3_arr = np.empty(n_saves, dtype=np.float64)
    eps_frob_arr = np.empty(n_saves, dtype=np.float64)
    eps_herm_arr = np.empty(n_saves, dtype=np.float64)
    gap_ckpt_arr = np.empty(n_saves, dtype=np.float64)
    signed_gap_ckpt_arr = np.empty(n_saves, dtype=np.float64)
    w_res_arr = np.empty(n_saves, dtype=np.float64)
    r_res_arr = np.empty(n_saves, dtype=np.float64)
    ep_ckpt: list[list[float]] | None = [] if spec.objective == "block" else None
    eq_low3_ckpt: list[list[float]] | None = [] if spec.objective == "block" else None
    channel_diag_ckpt: list[dict[str, Any]] | None = (
        [] if (record_channel_diagnostics and spec.objective == "block") else None
    )

    for j in range(n_saves):
        if can_split:
            he_j = res_e["snapshots"][j]
            ho_j = res_o["snapshots"][j]
            h_j = reconstruct_from_parity(he_j, ho_j, even_idx, odd_idx)
        else:
            h_j = res_f["snapshots"][j]

        si = spectral_invariance_metrics(h_j, evals0, norm0)
        eps_spec_arr[j] = si["eps_spec"]
        eps_spec_rel_arr[j] = si["eps_spec_rel"]
        eps_spec_low3_arr[j] = si["eps_spec_low3"]
        eps_frob_arr[j] = si["eps_frob"]
        eps_herm_arr[j] = si["eps_herm"]

        if spec.objective == "full":
            residuals[j] = compute_residual_full(h_j, norm0)
            if can_split:
                ge = compute_full_diag_min_gap(he_j)
                go = compute_full_diag_min_gap(ho_j)
                gap_ckpt_arr[j] = min(ge["delta_min_coupled"], go["delta_min_coupled"])
                signed_gap_ckpt_arr[j] = gap_ckpt_arr[j]
            else:
                gf = compute_full_diag_min_gap(h_j)
                gap_ckpt_arr[j] = gf["delta_min_coupled"]
                signed_gap_ckpt_arr[j] = gap_ckpt_arr[j]
            w_res_arr[j] = float("nan")
            r_res_arr[j] = float("nan")
        else:
            if can_split:
                rd = compute_parity_sector_resonance_diagnostics(
                    he_j, ho_j, p_even, p_odd, norm0, eta_res=eta_res
                )
            else:
                rd = compute_block_resonance_diagnostics(
                    h_j, p_dim, norm0, eta_res=eta_res
                )
            residuals[j] = rd["r_target"]
            gap_ckpt_arr[j] = rd["delta_min_pq"]
            signed_gap_ckpt_arr[j] = rd["delta_signed_min_qp"]
            w_res_arr[j] = rd["w_res"]
            r_res_arr[j] = rd["r_res"]
            if ep_ckpt is not None:
                ep_ckpt.append(rd["ep_evals"])
            if eq_low3_ckpt is not None:
                eq_low3_ckpt.append(rd["eq_low3_evals"])
            if channel_diag_ckpt is not None:
                if can_split:
                    ce = compute_block_channel_diagnostics(
                        he_j, spec.name, p_even, spec.phi, spec.delta, cluster_tol=cluster_tol
                    )
                    co = compute_block_channel_diagnostics(
                        ho_j, spec.name, p_odd, spec.phi, spec.delta, cluster_tol=cluster_tol
                    )
                    channel_diag_ckpt.append(
                        {
                            "total_lyapunov_deriv": ce["total_lyapunov_deriv"] + co["total_lyapunov_deriv"],
                            "positive_channel_count": ce["positive_channel_count"] + co["positive_channel_count"],
                            "positive_channel_sum": ce["positive_channel_sum"] + co["positive_channel_sum"],
                            "inverted_channel_count": ce["inverted_channel_count"] + co["inverted_channel_count"],
                            "max_channel_contrib": max(ce["max_channel_contrib"], co["max_channel_contrib"]),
                            "min_channel_contrib": min(ce["min_channel_contrib"], co["min_channel_contrib"]),
                            "even": ce,
                            "odd": co,
                        }
                    )
                else:
                    channel_diag_ckpt.append(
                        compute_block_channel_diagnostics(
                            h_j, spec.name, p_dim, spec.phi, spec.delta, cluster_tol=cluster_tol
                        )
                    )

    if can_split:
        h_final = reconstruct_from_parity(
            res_e["m_final"], res_o["m_final"], even_idx, odd_idx
        )
        if spec.objective == "full":
            energy_info = extract_energies_objective1(h_final)
        else:
            energy_info = extract_energies_objective2_parity(
                res_e["m_final"], res_o["m_final"], p_even, p_odd
            )
        min_stage_gap_all = min(res_e["min_stage_gap_all"], res_o["min_stage_gap_all"])
        if res_e["min_stage_gap_coupled"] <= res_o["min_stage_gap_coupled"]:
            min_stage_gap_coupled = res_e["min_stage_gap_coupled"]
            min_stage_gap_ell = res_e["min_stage_gap_ell"]
        else:
            min_stage_gap_coupled = res_o["min_stage_gap_coupled"]
            min_stage_gap_ell = res_o["min_stage_gap_ell"]
        min_stage_signed_qp = min(
            res_e["min_stage_signed_qp"], res_o["min_stage_signed_qp"]
        )
        max_eta_norm = max(res_e["max_eta_norm"], res_o["max_eta_norm"])
        total_crossings = res_e["total_crossings"] + res_o["total_crossings"]
        te = res_e["tracker_diagnostics"]
        to = res_o["tracker_diagnostics"]
        tracker_diagnostics = {
            "rr_hits": te["rr_hits"] + to["rr_hits"],
            "rr_refreshes": te["rr_refreshes"] + to["rr_refreshes"],
            "rr_fallbacks_full": te["rr_fallbacks_full"] + to["rr_fallbacks_full"],
            "weyl_hits": te["weyl_hits"] + to["weyl_hits"],
            "weyl_refreshes": te["weyl_refreshes"] + to["weyl_refreshes"],
            "max_active_m": max(te["max_active_m"], to["max_active_m"]),
            "max_accepted_rho": max(te["max_accepted_rho"], to["max_accepted_rho"]),
            "max_rejected_rho": max(te["max_rejected_rho"], to["max_rejected_rho"]),
            "max_vu_ref": max(te["max_vu_ref"], to["max_vu_ref"]),
            "max_step_gap_speed_bound": max(
                te["max_step_gap_speed_bound"], to["max_step_gap_speed_bound"]
            ),
            "even": te,
            "odd": to,
        }
        raw_alerts = [("even", p_even, a) for a in res_e["alerts"]] + [
            ("odd", p_odd, a) for a in res_o["alerts"]
        ]
    else:
        h_final = res_f["m_final"]
        if spec.objective == "full":
            energy_info = extract_energies_objective1(h_final)
        else:
            energy_info = extract_energies_objective2(h_final, p_dim=p_dim)
        min_stage_gap_all = res_f["min_stage_gap_all"]
        min_stage_gap_coupled = res_f["min_stage_gap_coupled"]
        min_stage_gap_ell = res_f["min_stage_gap_ell"]
        min_stage_signed_qp = res_f["min_stage_signed_qp"]
        max_eta_norm = res_f["max_eta_norm"]
        total_crossings = res_f["total_crossings"]
        tracker_diagnostics = res_f["tracker_diagnostics"]
        raw_alerts = [("full", p_dim, a) for a in res_f["alerts"]]

    # Local bracket refinement on flagged alert/crossing steps
    refinements: list[dict[str, Any]] = []
    if refine_alerts and raw_alerts:
        # Prioritize sign-change crossing alerts (reason & 2) first
        raw_alerts.sort(key=lambda item: (-(item[2]["reason"] & 2), item[2]["ell_start"]))
        for sector_name, p_sec, alert in raw_alerts[:max_refinements]:
            ref = _refine_alert_bracket(
                alert=alert,
                p_dim=p_sec,
                spec=spec,
                dt_base=dt,
                eta_res=eta_res,
            )
            ref["sector"] = sector_name
            refinements.append(ref)

    reb_max = compute_reb_max(residuals, eps=REB_EPS)
    delta_r_max_plus = compute_delta_r_max_plus(residuals)
    ell_conv_1e8 = compute_suffix_ell_conv(ells, residuals, threshold=1e-8)

    result: dict[str, Any] = {
        "generator": spec.name,
        "objective": spec.objective,
        "phi": spec.phi,
        "delta": spec.delta,
        "n_dim": int(h0.shape[0]),
        "p_dim": int(p_dim),
        "parity_split": bool(can_split),
        "backend": backend,
        "dt": float(dt),
        "save_dt": float(save_dt),
        "ell_max": float(ell_max),
        "n_steps": int(n_steps),
        "save_every": int(save_every),
        "norm0": norm0,
        "rk4_heuristic_2_dt_eta": float(2.0 * dt * max_eta_norm),
        "max_eta_norm": float(max_eta_norm),
        "wall_time_integrate_s": float(wall_int),
        "wall_time_total_s": float(time.perf_counter() - t0),
        "ells": [float(v) for v in ells],
        "residuals": [float(v) for v in residuals],
        "r0": float(residuals[0]),
        "r_final": float(residuals[-1]),
        "reb_max": reb_max,
        "reb_eps": REB_EPS,
        "delta_r_max_plus": delta_r_max_plus,
        "ell_conv_1e8": ell_conv_1e8,
        "eps_spec_max": float(np.max(eps_spec_arr)),
        "eps_spec_rel_max": float(np.max(eps_spec_rel_arr)),
        "eps_spec_low3_max": float(np.max(eps_spec_low3_arr)),
        "eps_frob_max": float(np.max(eps_frob_arr)),
        "eps_herm_max": float(np.max(eps_herm_arr)),
        "min_stage_gap_all": float(min_stage_gap_all),
        "min_stage_gap_coupled": float(min_stage_gap_coupled),
        "min_stage_gap_ell": float(min_stage_gap_ell),
        "min_stage_signed_qp": float(min_stage_signed_qp),
        "total_sign_change_steps": int(total_crossings),
        "n_alerts_recorded": len(raw_alerts),
        "refinements": refinements,
        "gap_ckpt": [float(v) for v in gap_ckpt_arr],
        "signed_gap_ckpt": [float(v) for v in signed_gap_ckpt_arr],
        "w_res_ckpt": [None if np.isnan(v) else float(v) for v in w_res_arr],
        "r_res_ckpt": [None if np.isnan(v) else float(v) for v in r_res_arr],
        "ep_ckpt": ep_ckpt,
        "eq_low3_ckpt": eq_low3_ckpt,
        "channel_diag_ckpt": channel_diag_ckpt,
        "tracker_diagnostics": tracker_diagnostics,
        "energy_info": energy_info,
    }
    if save_full_final:
        result["h_final"] = h_final
    if return_even_snapshots and can_split:
        result["even_snapshots"] = res_e["snapshots"]
        result["p_even"] = int(p_even)
    return result


def compare_step_sizes(
    run_dt: dict[str, Any],
    run_dt2: dict[str, Any],
    run_dt4: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare trajectories and extracted energies on exact common grid points."""
    l1 = np.asarray(run_dt["ells"], dtype=np.float64)
    l2 = np.asarray(run_dt2["ells"], dtype=np.float64)
    if l1.shape != l2.shape or np.max(np.abs(l1 - l2)) > 1e-12:
        raise ValueError("Common grid mismatch between dt and dt/2 runs.")

    r1 = np.asarray(run_dt["residuals"], dtype=np.float64)
    r2 = np.asarray(run_dt2["residuals"], dtype=np.float64)
    diff_12 = float(np.max(np.abs(r1 - r2)))

    e1 = np.asarray(run_dt["energy_info"]["energies_p"], dtype=np.float64)
    e2 = np.asarray(run_dt2["energy_info"]["energies_p"], dtype=np.float64)
    e_diff_12 = float(np.max(np.abs(e1 - e2)))

    out: dict[str, Any] = {
        "dt": run_dt["dt"],
        "dt2": run_dt2["dt"],
        "dt4": None,
        "traj_diff_dt_dt2": diff_12,
        "energy_diff_dt_dt2": e_diff_12,
        "traj_diff_dt2_dt4": None,
        "energy_diff_dt2_dt4": None,
        "empirical_rk4_order": None,
        "pass_dt_dt2_traj": bool(diff_12 < 1e-9),
        "pass_dt_dt2_energy": bool(e_diff_12 < 1e-11),
        "pass_dt2_dt4_traj": None,
        "pass_dt2_dt4_energy": None,
    }

    if run_dt4 is not None:
        l4 = np.asarray(run_dt4["ells"], dtype=np.float64)
        if l1.shape != l4.shape or np.max(np.abs(l1 - l4)) > 1e-12:
            raise ValueError("Common grid mismatch between dt and dt/4 runs.")
        r4 = np.asarray(run_dt4["residuals"], dtype=np.float64)
        e4 = np.asarray(run_dt4["energy_info"]["energies_p"], dtype=np.float64)
        diff_24 = float(np.max(np.abs(r2 - r4)))
        e_diff_24 = float(np.max(np.abs(e2 - e4)))
        out["dt4"] = run_dt4["dt"]
        out["traj_diff_dt2_dt4"] = diff_24
        out["energy_diff_dt2_dt4"] = e_diff_24
        out["pass_dt2_dt4_traj"] = bool(diff_24 < 1e-10)
        out["pass_dt2_dt4_energy"] = bool(e_diff_24 < 1e-12)
        if diff_12 > 1e-13 and diff_24 > 1e-13:
            out["empirical_rk4_order"] = float(np.log2(diff_12 / diff_24))

    return out
