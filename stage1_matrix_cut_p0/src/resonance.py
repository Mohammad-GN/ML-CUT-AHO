"""Synthetic resonance stress tests R1 and R2 (approved Stage 1 protocol).

Test R1 — Isolated two-level exact-resonance test (genuine persistent stalling):
    H_2L(0) = [[E0, v], [v, E0]],  E0 = 1.0, v = 0.2,  P = |0><0|, Q = |1><1|.
    Exact persistent fixed point: eta(l) == 0, H(l) == H(0) for all l >= 0.

Test R2 — Full-matrix shifted-Q stress tests:
    Take converged H^(N*)(0) at g = 1.0, omega = 1.0. In the even-parity sector,
    apply a rank-1 spectral shift to the lowest Q-eigenstate u_0 of H_QQ(0) so
    that at l = 0:
        lambda_{even,0}^(Q)(0) = lambda_2^(P)(0) + eps_gap
    for eps_gap in {-0.2, 0.0, 1e-3, 1e-1}.
    Note: H_PP(0) has two even-parity eigenvalues (lambda_0 < lambda_2); the
    rank-1 shift moves the lowest coupled even-parity Q eigenstate right next to
    (or below) lambda_2^(P)(0) while leaving H_PP(0), H_PQ(0), and the odd
    parity sector completely untouched!
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .diagnostics import (
    DEFAULT_ETA_RES,
    classify_resonance_outcome,
    compute_block_resonance_diagnostics,
)
from .generators import GeneratorSpec
from .hamiltonian import build_aho_hamiltonian, reconstruct_from_parity, split_parity_sectors
from .integrator import compare_step_sizes, integrate_cut


def build_r1_hamiltonian(e0: float = 1.0, v: float = 0.2) -> np.ndarray:
    """Build isolated 2x2 exact-resonance Hamiltonian."""
    return np.array([[float(e0), float(v)], [float(v), float(e0)]], dtype=np.float64)


def build_r2_shifted_hamiltonian(
    n_cut: int, g: float, eps_gap: float, omega: float = 1.0, p_dim: int = 3
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build full-matrix shifted-Q Hamiltonian with lambda_Q,0^(even) = lambda_2^(P) + eps_gap."""
    h0 = build_aho_hamiltonian(n_cut=n_cut, g=g, omega=omega)
    he, ho, p_even, p_odd, even_idx, odd_idx = split_parity_sectors(h0, p_dim=p_dim)

    ep_e, up_e = np.linalg.eigh(he[:p_even, :p_even])
    eq_e, uq_e = np.linalg.eigh(he[p_even:, p_even:])
    # Verify lambda_2^(P) is the top even-parity P eigenvalue
    ep_o = np.linalg.eigvalsh(ho[:p_odd, :p_odd])
    ep_all = np.sort(np.concatenate([ep_e, ep_o]))
    lam2_p = float(ep_e[-1])
    assert abs(lam2_p - ep_all[-1]) < 1e-12, (
        f"Expected top P eigenvalue in even sector: ep_e={ep_e}, ep_o={ep_o}"
    )

    old_q0 = float(eq_e[0])
    target_q0 = lam2_p + float(eps_gap)
    shift = target_q0 - old_q0
    u0 = uq_e[:, 0]
    he_shifted = he.copy()
    he_shifted[p_even:, p_even:] = he[p_even:, p_even:] + shift * np.outer(u0, u0)
    he_shifted = 0.5 * (he_shifted + he_shifted.T)

    # Check coupling of the shifted Q eigenstate to the P eigenstate at lambda_2^(P)
    hpq_t = up_e.T @ he_shifted[:p_even, p_even:] @ uq_e
    coupling_lam2_q0 = float(abs(hpq_t[-1, 0]))
    norm0 = float(np.linalg.norm(reconstruct_from_parity(he_shifted, ho, even_idx, odd_idx)))
    rd_even = compute_block_resonance_diagnostics(he_shifted, p_even, norm0, eta_res=DEFAULT_ETA_RES)

    h_shifted = reconstruct_from_parity(he_shifted, ho, even_idx, odd_idx)
    meta = {
        "n_cut": int(n_cut),
        "g": float(g),
        "omega": float(omega),
        "eps_gap": float(eps_gap),
        "lam2_p_initial": lam2_p,
        "old_q0_even": old_q0,
        "new_q0_even": target_q0,
        "rank1_shift": float(shift),
        "coupling_lam2_q0_abs": coupling_lam2_q0,
        "initial_delta_min_pq_even": rd_even["delta_min_pq"],
        "initial_w_res_even": rd_even["w_res"],
        "initial_r_res_even": rd_even["r_res"],
        "_u0_init": u0.copy(),
    }
    return h_shifted, meta


def _strip_heavy(res: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in res.items() if k not in ("h_final", "even_snapshots")}


def _extract_shifted_channel_history(
    even_snapshots: np.ndarray, p_even: int, u0_init: np.ndarray
) -> dict[str, list[float]]:
    """Track coupling |H~_{a,alpha}(l_j)| between lam_2^(P) and the shifted Q eigenstate.

    Identifies the shifted Q eigenstate at each checkpoint by maximum overlap
    |<u_alpha(l_j) | u_prev>| to stay smooth across any Q-level reorderings.
    """
    n_saves = even_snapshots.shape[0]
    couplings: list[float] = []
    gaps_abs: list[float] = []
    gaps_signed: list[float] = []
    q_evals: list[float] = []
    p2_evals: list[float] = []

    u_track = u0_init.copy()
    for j in range(n_saves):
        he = even_snapshots[j]
        ep, up = np.linalg.eigh(he[:p_even, :p_even])
        eq, uq = np.linalg.eigh(he[p_even:, p_even:])
        overlaps = np.abs(uq.T @ u_track)
        alpha = int(np.argmax(overlaps))
        u_track = uq[:, alpha]
        hpq_t = up.T @ he[:p_even, p_even:] @ uq
        couplings.append(float(abs(hpq_t[-1, alpha])))
        sgn = float(eq[alpha] - ep[-1])
        gaps_signed.append(sgn)
        gaps_abs.append(abs(sgn))
        q_evals.append(float(eq[alpha]))
        p2_evals.append(float(ep[-1]))

    return {
        "coupling_abs": couplings,
        "gap_abs": gaps_abs,
        "gap_signed_q_minus_p2": gaps_signed,
        "q_shifted_eval": q_evals,
        "p2_eval": p2_evals,
    }


def run_test_r1(
    ell_max: float = 5.0,
    dt: float = 1e-3,
    save_dt: float = 0.05,
    eta_res: float = DEFAULT_ETA_RES,
) -> dict[str, Any]:
    """Execute Test R1 (isolated 2x2 exact resonance) with 3-level RK4 validation."""
    h_2l = build_r1_hamiltonian(e0=1.0, v=0.2)
    results: dict[str, Any] = {}

    for gen_name in ("block_swm", "block_wegner"):
        spec = GeneratorSpec(name=gen_name, phi=1.0, delta=1.0)
        r1 = integrate_cut(
            h_2l, spec, dt=dt, ell_max=ell_max, save_dt=save_dt,
            p_dim=1, eta_res=eta_res, use_parity_split=False,
            refine_alerts=True, max_refinements=4,
        )
        r2 = integrate_cut(
            h_2l, spec, dt=dt / 2, ell_max=ell_max, save_dt=save_dt,
            p_dim=1, eta_res=eta_res, use_parity_split=False,
            refine_alerts=False,
        )
        r4 = integrate_cut(
            h_2l, spec, dt=dt / 4, ell_max=ell_max, save_dt=save_dt,
            p_dim=1, eta_res=eta_res, use_parity_split=False,
            refine_alerts=False,
        )
        cmp = compare_step_sizes(r1, r2, r4)
        res_arr = np.asarray(r1["residuals"], dtype=np.float64)
        max_dev_r0 = float(np.max(np.abs(res_arr - res_arr[0])))
        classification = classify_resonance_outcome(
            r_target=r1["residuals"],
            min_stage_gap=r1["min_stage_gap_all"],
            final_gap=r1["gap_ckpt"][-1],
            initial_gap=r1["gap_ckpt"][0],
            eta_res=eta_res,
        )
        pass_checks = {
            "reb_max_lt_1e10": bool(r1["reb_max"] < 1e-10),
            "delta_r_max_plus_lt_1e14": bool(r1["delta_r_max_plus"] < 1e-14),
            "stationary_lt_1e14": bool(max_dev_r0 < 1e-14),
            "eps_spec_lt_1e12": bool(r1["eps_spec_max"] < 1e-12),
            "eps_frob_lt_1e12": bool(r1["eps_frob_max"] < 1e-12),
            "eps_herm_lt_1e14": bool(r1["eps_herm_max"] < 1e-14),
            "stage_gap_lt_1e14": bool(r1["min_stage_gap_all"] < 1e-14),
            "classified_persistent_resonant": bool(
                classification == "stalled_persistent_resonant"
            ),
            "rk4_dt_dt2_traj": bool(cmp["pass_dt_dt2_traj"]),
            "rk4_dt2_dt4_traj": bool(cmp["pass_dt2_dt4_traj"]),
        }
        results[gen_name] = {
            "run_dt": _strip_heavy(r1),
            "run_dt2_summary": {
                "dt": r2["dt"],
                "r_final": r2["r_final"],
                "eps_spec_max": r2["eps_spec_max"],
                "eps_frob_max": r2["eps_frob_max"],
                "wall_time_integrate_s": r2["wall_time_integrate_s"],
            },
            "run_dt4_summary": {
                "dt": r4["dt"],
                "r_final": r4["r_final"],
                "eps_spec_max": r4["eps_spec_max"],
                "eps_frob_max": r4["eps_frob_max"],
                "wall_time_integrate_s": r4["wall_time_integrate_s"],
            },
            "rk4_comparison": cmp,
            "max_dev_from_r0": max_dev_r0,
            "classification": classification,
            "checks": pass_checks,
            "passed_all": bool(all(pass_checks.values())),
        }

    return {
        "test": "R1_isolated_two_level_exact_resonance",
        "h0": h_2l.tolist(),
        "p_dim": 1,
        "ell_max": float(ell_max),
        "dt_base": float(dt),
        "save_dt": float(save_dt),
        "eta_res": float(eta_res),
        "results": results,
    }


def run_test_r2_case(
    n_cut: int,
    g: float,
    eps_gap: float,
    ell_max: float = 2.0,
    dt: float = 2.5e-5,
    save_dt: float = 0.05,
    do_three_level: bool = False,
    eta_res: float = DEFAULT_ETA_RES,
) -> dict[str, Any]:
    """Execute one Test R2 shifted-Q case for Block-SWM and Fixed-Sign reference."""
    h_shift, meta = build_r2_shifted_hamiltonian(
        n_cut=n_cut, g=g, eps_gap=eps_gap, omega=1.0, p_dim=3
    )
    u0_init = meta.pop("_u0_init")
    gen_results: dict[str, Any] = {}

    for gen_name in ("block_swm", "fixed_sign_pq"):
        spec = GeneratorSpec(name=gen_name, phi=1.0, delta=1.0)
        r1 = integrate_cut(
            h_shift, spec, dt=dt, ell_max=ell_max, save_dt=save_dt,
            p_dim=3, eta_res=eta_res, use_parity_split=True,
            refine_alerts=True, max_refinements=8,
            return_even_snapshots=True,
        )
        shifted_hist = _extract_shifted_channel_history(
            r1["even_snapshots"], r1["p_even"], u0_init
        )
        r2 = integrate_cut(
            h_shift, spec, dt=dt / 2, ell_max=ell_max, save_dt=save_dt,
            p_dim=3, eta_res=eta_res, use_parity_split=True,
            refine_alerts=False,
        )
        r4 = None
        if do_three_level:
            r4 = integrate_cut(
                h_shift, spec, dt=dt / 4, ell_max=ell_max, save_dt=save_dt,
                p_dim=3, eta_res=eta_res, use_parity_split=True,
                refine_alerts=False,
            )
        cmp = compare_step_sizes(r1, r2, r4)
        classification = classify_resonance_outcome(
            r_target=r1["residuals"],
            min_stage_gap=r1["min_stage_gap_all"],
            final_gap=r1["gap_ckpt"][-1],
            initial_gap=r1["gap_ckpt"][0],
            eta_res=eta_res,
        )
        checks = {
            "reb_max_lt_1e10": bool(r1["reb_max"] < 1e-10),
            "eps_spec_low3_lt_1e11": bool(r1["eps_spec_low3_max"] < 1e-11),
            "eps_spec_rel_lt_1e11": bool(r1["eps_spec_rel_max"] < 1e-11),
            "eps_frob_lt_1e11": bool(r1["eps_frob_max"] < 1e-11),
            "eps_herm_lt_1e14": bool(r1["eps_herm_max"] < 1e-14),
            "rk4_dt_dt2_traj": bool(cmp["pass_dt_dt2_traj"]),
            "rk4_dt_dt2_energy": bool(cmp["pass_dt_dt2_energy"]),
        }
        if do_three_level:
            checks["rk4_dt2_dt4_traj"] = bool(cmp["pass_dt2_dt4_traj"])
            checks["rk4_dt2_dt4_energy"] = bool(cmp["pass_dt2_dt4_energy"])

        gen_results[gen_name] = {
            "run_dt": _strip_heavy(r1),
            "shifted_channel_history": shifted_hist,
            "run_dt2_summary": {
                "dt": r2["dt"],
                "r_final": r2["r_final"],
                "eps_spec_max": r2["eps_spec_max"],
                "eps_spec_rel_max": r2["eps_spec_rel_max"],
                "eps_spec_low3_max": r2["eps_spec_low3_max"],
                "eps_frob_max": r2["eps_frob_max"],
                "wall_time_integrate_s": r2["wall_time_integrate_s"],
            },
            "run_dt4_summary": (
                {
                    "dt": r4["dt"],
                    "r_final": r4["r_final"],
                    "eps_spec_max": r4["eps_spec_max"],
                    "eps_spec_rel_max": r4["eps_spec_rel_max"],
                    "eps_spec_low3_max": r4["eps_spec_low3_max"],
                    "eps_frob_max": r4["eps_frob_max"],
                    "wall_time_integrate_s": r4["wall_time_integrate_s"],
                }
                if r4 is not None
                else None
            ),
            "rk4_comparison": cmp,
            "classification": classification,
            "checks": checks,
            "passed_block_swm_gate": bool(all(checks.values())) if gen_name == "block_swm" else None,
        }

    return {
        "eps_gap": float(eps_gap),
        "do_three_level": bool(do_three_level),
        "meta": meta,
        "generators": gen_results,
    }
