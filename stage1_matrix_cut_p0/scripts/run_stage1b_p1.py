#!/usr/bin/env python3
"""Stage 1B — P1 Restricted Physical AHO Core Benchmark (using frozen P0 code).

Authorized scope:
  - g in {0.25, 0.50, 1.00}, omega = 1.0, fixed 3D projector P = |0><0|+|1><1|+|2><2|
  - Primary generator   : block_swm (phi=1.0, delta=1.0)
  - Diagnostic baseline : fixed_sign_pq (eta = QHP - PHQ)
  - Independent ED ladder for g=0.25 (reusing verified g=0.50, 1.00)
  - Full-horizon runs (save_dt=0.05) + dense early pass (ell in [0, 0.15], save_dt=0.001)
  - record_channel_diagnostics=True, cluster_tol sensitivity in {1e-6, 1e-4, 1e-2}
  - Even-sector invariant-subspace tracking via even_snapshots (odd snapshots not
    exported by frozen P0 integrate_cut; odd-sector channel Lyapunov diagnostics
    are recorded via channel_diag_ckpt).
  - Strict preservation of all tolerances including e24 < 1e-12.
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
FROZEN_ED_PATH = REPO_ROOT / "stage1_matrix_cut" / "results" / "ed_cutoff_convergence.json"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stage1_matrix_cut_p0.src.diagnostics import (
    DEFAULT_ETA_RES,
    compute_block_channel_diagnostics,
    track_invariant_subspace_channel,
)
from stage1_matrix_cut_p0.src.generators import GeneratorSpec
from stage1_matrix_cut_p0.src.hamiltonian import (
    DEFAULT_ED_CUTOFFS,
    build_aho_hamiltonian,
    run_ed_cutoff_convergence,
    split_parity_sectors,
)
from stage1_matrix_cut_p0.src.integrator import compare_step_sizes, integrate_cut


RESULTS_DIR = P0_DIR / "results"
RUNS_DIR = RESULTS_DIR / "p1_runs"

# Step-size schedule (2-step vs 3-step refers strictly to RK4 dt schedule; P is ALWAYS 3D)
P1_SCHEDULE: dict[float, dict[str, Any]] = {
    0.25: {"dt": 1.0e-4, "ell_max": 4.0, "save_dt": 0.05, "rk4_steps_check": "2-step"},
    0.50: {"dt": 1.0e-4, "ell_max": 3.5, "save_dt": 0.05, "rk4_steps_check": "3-step"},
    1.00: {"dt": 2.5e-5, "ell_max": 3.0, "save_dt": 0.05, "rk4_steps_check": "2-step"},
}

DENSE_EARLY_ELL_MAX: float = 0.15
DENSE_EARLY_SAVE_DT: float = 0.001
CLUSTER_TOLS: tuple[float, ...] = (1e-6, 1e-4, 1e-2)


def _save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    tmp.replace(path)


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _strip_heavy(res: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in res.items() if k not in ("h_final", "even_snapshots")}


def _prepare_ed_p1() -> dict[str, Any]:
    ed_p1: dict[str, Any] = {}
    # Independently verify g=0.25 on the two-sided cutoff ladder
    ed_025 = run_ed_cutoff_convergence(
        g=0.25, omega=1.0, cutoffs=DEFAULT_ED_CUTOFFS, tol=1e-10
    )
    ed_025["source"] = "independently_verified_in_p1"
    ed_p1["0.25"] = ed_025
    print(
        f"[ED] g=0.25 (new): N*={ed_025['n_cut_star']} "
        f"(back={ed_025['diff_backward_at_star']:.2e}, eps_trunc={ed_025['eps_trunc']:.2e}) "
        f"E0..2={[round(v, 10) for v in ed_025['energies_ed']]}",
        flush=True,
    )

    # Reuse already verified g=0.50 and g=1.00 from frozen Stage 1 ED table
    frozen_ed = _load_json(FROZEN_ED_PATH)
    for g_str, key_out in (("0.5", "0.50"), ("1.0", "1.00")):
        entry = dict(frozen_ed[g_str])
        entry["source"] = "reused_from_frozen_stage1_ed"
        ed_p1[key_out] = entry
        print(
            f"[ED] g={key_out} (reused): N*={entry['n_cut_star']} "
            f"(back={entry['diff_backward_at_star']:.2e}, eps_trunc={entry['eps_trunc']:.2e}) "
            f"E0..2={[round(v, 10) for v in entry['energies_ed']]}",
            flush=True,
        )
    _save_json(RESULTS_DIR / "p1_ed_cutoff_convergence.json", ed_p1)
    return ed_p1


def _run_cluster_sensitivity(
    even_snapshots: np.ndarray,
    p_even: int,
    u0_even_init: np.ndarray,
    spec: GeneratorSpec,
    ells: list[float],
) -> dict[str, Any]:
    """Evaluate cluster_tol sensitivity at {1e-6, 1e-4, 1e-2} on saved even_snapshots."""
    by_tol: dict[str, Any] = {}
    for ctol in CLUSTER_TOLS:
        tr = track_invariant_subspace_channel(
            even_snapshots, p_dim=p_even, u_subspace_init=u0_even_init,
            p_index=-1, cluster_tol=ctol,
        )
        max_cdim = 0
        cluster_counts: list[int] = []
        for he in even_snapshots:
            cd = compute_block_channel_diagnostics(
                he, spec.name, p_even, spec.phi, spec.delta, cluster_tol=ctol
            )
            cluster_counts.append(cd["active_q_cluster_count"])
            for row in cd["active_clusters"]:
                if row["cluster_dim"] > max_cdim:
                    max_cdim = row["cluster_dim"]
        by_tol[f"{ctol:.0e}"] = {
            "cluster_tol": ctol,
            "max_cluster_dim": int(max_cdim),
            "min_active_q_clusters": int(min(cluster_counts)),
            "max_active_q_clusters": int(max(cluster_counts)),
            "tracked_cluster_dim_max": int(max(tr["cluster_dim"])),
            "tracked_coupling_init": float(tr["coupling_norm"][0]),
            "tracked_coupling_final": float(tr["coupling_norm"][-1]),
            "tracked_signed_gap_init": float(tr["signed_gap_qmin_minus_p"][0]),
            "tracked_signed_gap_final": float(tr["signed_gap_qmin_minus_p"][-1]),
            "min_subspace_overlap_fro2": float(min(tr["subspace_overlap_fro2"])),
            "tracked_history": tr,
        }

    # Compare tracked coupling norm across the 3 thresholds
    ref = np.asarray(by_tol["1e-04"]["tracked_history"]["coupling_norm"], dtype=np.float64)
    diff_1e6 = float(
        np.max(
            np.abs(
                np.asarray(by_tol["1e-06"]["tracked_history"]["coupling_norm"]) - ref
            )
        )
    )
    diff_1e2 = float(
        np.max(
            np.abs(
                np.asarray(by_tol["1e-02"]["tracked_history"]["coupling_norm"]) - ref
            )
        )
    )
    # Keep full tracked_history only for the default 1e-4 to keep JSON compact
    summary_by_tol = {}
    for k, v in by_tol.items():
        summary_by_tol[k] = {kk: vv for kk, vv in v.items() if kk != "tracked_history"}

    return {
        "cluster_tols_tested": list(CLUSTER_TOLS),
        "max_coupling_diff_1e6_vs_1e4": diff_1e6,
        "max_coupling_diff_1e2_vs_1e4": diff_1e2,
        "invariant_across_tols": bool(diff_1e6 < 1e-13 and diff_1e2 < 1e-13),
        "by_tol": summary_by_tol,
        "default_1e4_tracked_history": by_tol["1e-04"]["tracked_history"],
        "ells": ells,
    }


def _evaluate_two_tier_gates(
    r1: dict[str, Any],
    cmp: dict[str, Any],
    ed_entry: dict[str, Any],
    is_three_step: bool,
) -> dict[str, Any]:
    e_ed = np.asarray(ed_entry["energies_ed"], dtype=np.float64)
    e_p = np.asarray(r1["energy_info"]["energies_p"], dtype=np.float64)
    e_err = np.abs(e_p - e_ed)
    max_e_err = float(np.max(e_err))
    gap1_err = abs((e_p[1] - e_p[0]) - (e_ed[1] - e_ed[0]))
    gap2_err = abs((e_p[2] - e_p[0]) - (e_ed[2] - e_ed[0]))

    # Rigorous Weyl unconditional bound vs. second-order diagnostic estimate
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
    if is_three_step:
        tier1_checks["rk4_dt2_dt4_traj_lt_1e10"] = bool(cmp["pass_dt2_dt4_traj"])
        tier1_checks["rk4_dt2_dt4_energy_lt_1e12"] = bool(cmp["pass_dt2_dt4_energy"])

    tier2_checks = {
        "energy_ordering_min_q_gt_lam2_p": bool(r1["energy_info"]["no_level_swapping_ordering"]),
        "level_identity_ed_err_lt_1e10": bool(max_e_err < 1e-10),
        "ed_cutoff_eps_trunc_lt_1e10": bool(ed_entry["eps_trunc"] < 1e-10),
    }
    non_resonant_strict = bool(
        r1["min_stage_gap_all"] > 0.0
        and r1["min_stage_signed_qp"] > 0.0
        and r1["total_sign_change_steps"] == 0
    )

    tier1_pass = bool(all(tier1_checks.values()))
    tier2_pass = bool(all(tier2_checks.values()))

    return {
        "tier1_mathematical_decoupling_pass": tier1_pass,
        "tier1_checks": tier1_checks,
        "tier2_physical_low_energy_pass": tier2_pass,
        "tier2_checks": tier2_checks,
        "strictly_non_resonant_signed_gap_gt_0": non_resonant_strict,
        "weyl_unconditional_bound_final": hpq_final_frob,
        "second_order_diagnostic_estimate_final": second_order_diag_est,
        "physical_energies_p": [float(v) for v in e_p] if tier2_pass else None,
        "physical_energies_err_abs": [float(v) for v in e_err] if tier2_pass else None,
        "physical_max_energy_err": max_e_err if tier2_pass else None,
        "physical_gap_errs_abs": (
            {"E1_minus_E0": float(gap1_err), "E2_minus_E0": float(gap2_err)}
            if tier2_pass
            else None
        ),
        "raw_h_pp_evals_diagnostic_only": [float(v) for v in e_p],
        "raw_max_diff_vs_ed_diagnostic_only": max_e_err,
    }


def _worker_run_one(args: tuple[str, float, str, int, float, float, float, bool]) -> tuple[str, dict[str, Any]]:
    tag, g, gen_name, n_cut, dt, ell_max, save_dt, is_primary = args
    h0 = build_aho_hamiltonian(n_cut=n_cut, g=g, omega=1.0)
    spec = GeneratorSpec(name=gen_name, phi=1.0, delta=1.0)
    t0 = time.perf_counter()
    res = integrate_cut(
        h0, spec, dt=dt, ell_max=ell_max, save_dt=save_dt,
        p_dim=3, eta_res=DEFAULT_ETA_RES, backend="fast",
        use_parity_split=True,
        refine_alerts=is_primary, max_refinements=12,
        return_even_snapshots=is_primary,
        record_channel_diagnostics=is_primary,
        cluster_tol=1e-4,
    )
    wall = time.perf_counter() - t0
    extra: dict[str, Any] = {}
    if is_primary:
        he0, _, p_even, _, _, _ = split_parity_sectors(h0, p_dim=3)
        _, uq_e0 = np.linalg.eigh(he0[p_even:, p_even:])
        u0_even_init = uq_e0[:, 0].copy()
        extra["even_subspace_tracking_and_cluster_sensitivity"] = _run_cluster_sensitivity(
            res["even_snapshots"], p_even, u0_even_init, spec, res["ells"]
        )
        # Count local minima in dense gap trajectory to flag multiple avoided crossings
        gaps = np.asarray(res["gap_ckpt"], dtype=np.float64)
        local_mins = []
        for idx in range(1, gaps.size - 1):
            if gaps[idx] < gaps[idx - 1] and gaps[idx] <= gaps[idx + 1] and gaps[idx] < 0.1:
                local_mins.append({"ell": float(res["ells"][idx]), "gap": float(gaps[idx])})
        extra["gap_local_minima_below_0p1"] = local_mins
    print(
        f"[P1] {tag:34s} ({wall:6.1f}s) | r_end={res['r_final']:.2e} "
        f"reb={res['reb_max']:.2e} gap_min={res['min_stage_gap_all']:.2e} "
        f"xings={res['total_sign_change_steps']} alerts={res['n_alerts_recorded']} "
        f"spec_rel={res['eps_spec_rel_max']:.2e}",
        flush=True,
    )
    out = _strip_heavy(res)
    out.update(extra)
    return tag, out


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    print("=== Stage 1B-P1: Restricted Physical AHO Core Benchmark ===", flush=True)
    ed_p1 = _prepare_ed_p1()

    # Build all integration jobs (heaviest first for balanced 4-worker parallelism)
    jobs: list[tuple[str, float, str, int, float, float, float, bool]] = []
    for g in (1.00, 0.50, 0.25):
        g_key = f"{g:.2f}"
        n_cut = int(ed_p1[g_key]["n_cut_star"])
        sched = P1_SCHEDULE[g]
        dt = float(sched["dt"])
        ell_max = float(sched["ell_max"])
        save_dt = float(sched["save_dt"])
        is_3step = (sched["rk4_steps_check"] == "3-step")

        for gen_name in ("block_swm", "fixed_sign_pq"):
            if is_3step:
                jobs.append((f"full_g{g_key}_{gen_name}_dt4", g, gen_name, n_cut, dt / 4, ell_max, save_dt, False))
            jobs.append((f"full_g{g_key}_{gen_name}_dt2", g, gen_name, n_cut, dt / 2, ell_max, save_dt, False))
            jobs.append((f"full_g{g_key}_{gen_name}_dt",  g, gen_name, n_cut, dt,     ell_max, save_dt, True))
            # Dedicated dense early-window pass (ell in [0, 0.15], save_dt=0.001)
            jobs.append((
                f"dense_g{g_key}_{gen_name}_dt", g, gen_name, n_cut,
                dt, DENSE_EARLY_ELL_MAX, DENSE_EARLY_SAVE_DT, True,
            ))

    collected: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_worker_run_one, j) for j in jobs]
        for fut in as_completed(futs):
            tag, res = fut.result()
            collected[tag] = res

    # Assemble per-(g, generator) records
    cases: dict[str, Any] = {}
    for g in (0.25, 0.50, 1.00):
        g_key = f"{g:.2f}"
        sched = P1_SCHEDULE[g]
        is_3step = (sched["rk4_steps_check"] == "3-step")
        ed_entry = ed_p1[g_key]
        cases[g_key] = {}

        for gen_name in ("block_swm", "fixed_sign_pq"):
            r1 = collected[f"full_g{g_key}_{gen_name}_dt"]
            r2 = collected[f"full_g{g_key}_{gen_name}_dt2"]
            r4 = collected.get(f"full_g{g_key}_{gen_name}_dt4")
            rdense = collected[f"dense_g{g_key}_{gen_name}_dt"]

            cmp = compare_step_sizes(r1, r2, r4)
            gates = _evaluate_two_tier_gates(r1, cmp, ed_entry, is_3step)

            # Check initial & dense channel-resolved diagnostics
            ch0 = r1["channel_diag_ckpt"][0]
            pos_ckpts_dense = sum(
                1 for c in rdense["channel_diag_ckpt"] if c["positive_channel_count"] > 0
            )
            max_pos_sum_dense = max(
                c["positive_channel_sum"] for c in rdense["channel_diag_ckpt"]
            )

            case_obj = {
                "g": g,
                "omega": 1.0,
                "p_dim": 3,
                "n_cut_star": int(ed_entry["n_cut_star"]),
                "generator": gen_name,
                "role": "primary" if gen_name == "block_swm" else "diagnostic_baseline",
                "rk4_steps_check": sched["rk4_steps_check"],
                "eta_alert_note": (
                    "Stage-based factor-of-4 speed estimate across 4 RK4 stages; "
                    "numerically tested, NOT globally certified over continuous inter-stage intervals."
                ),
                "tracking_coverage_note": (
                    "Even-sector lowest Q eigenstate (and its invariant cluster) tracked via "
                    "even_snapshots; odd-sector snapshots are not exported by frozen P0 integrate_cut "
                    "(odd-sector channel Lyapunov sums are recorded at every checkpoint via channel_diag_ckpt)."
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
                "run_dt4_summary": (
                    {
                        "dt": r4["dt"], "r_final": r4["r_final"], "reb_max": r4["reb_max"],
                        "eps_spec_max": r4["eps_spec_max"], "eps_spec_rel_max": r4["eps_spec_rel_max"],
                        "eps_spec_low3_max": r4["eps_spec_low3_max"], "eps_frob_max": r4["eps_frob_max"],
                        "energies_p": r4["energy_info"]["energies_p"],
                        "tracker_diagnostics": r4["tracker_diagnostics"],
                        "wall_time_integrate_s": r4["wall_time_integrate_s"],
                    }
                    if r4 is not None
                    else None
                ),
                "dense_early_run": rdense,
                "dense_early_positive_channel_summary": {
                    "initial_total_lyapunov_deriv": ch0["total_lyapunov_deriv"],
                    "initial_positive_channel_count": ch0["positive_channel_count"],
                    "initial_positive_channel_sum": ch0["positive_channel_sum"],
                    "initial_inverted_channel_count": ch0["inverted_channel_count"],
                    "dense_ckpts_with_positive_channels": int(pos_ckpts_dense),
                    "dense_max_positive_channel_sum": float(max_pos_sum_dense),
                },
                "rk4_comparison": cmp,
                "gates": gates,
            }
            cases[g_key][gen_name] = case_obj
            _save_json(RUNS_DIR / f"p1_g{g_key}_{gen_name}.json", case_obj)

    summary = {
        "stage": "Stage 1B — P1 Restricted Physical AHO Core Benchmark",
        "omega": 1.0,
        "p_dim": 3,
        "couplings": [0.25, 0.50, 1.00],
        "ed_cutoff_convergence": ed_p1,
        "cases": cases,
        "total_wall_time_s": float(time.perf_counter() - t_start),
    }
    _save_json(RESULTS_DIR / "stage1b_p1_summary.json", summary)

    # Write CSV tables
    with (RESULTS_DIR / "stage1b_p1_block_results.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "g", "n_cut_star", "generator", "role", "rk4_steps_check", "dt", "ell_max",
            "r0", "r_final", "ell_conv_1e8", "reb_max", "delta_r_max_plus",
            "min_stage_gap_pq", "min_stage_signed_qp", "sign_change_steps",
            "tier1_pass", "tier2_pass", "strictly_non_resonant",
            "weyl_bound_final", "second_order_diag_est_final",
            "phys_max_E_err", "phys_gap1_err", "phys_gap2_err",
            "eps_spec_max", "eps_spec_rel_max", "eps_spec_low3_max", "eps_frob_max", "eps_herm_max",
            "rr_hits", "rr_refreshes", "rr_fallbacks_full", "weyl_hits", "weyl_refreshes",
            "max_active_m", "max_accepted_rho", "max_step_gap_speed_bound", "wall_dt_s",
        ])
        for g_key in ("0.25", "0.50", "1.00"):
            for gen_name in ("block_swm", "fixed_sign_pq"):
                c = cases[g_key][gen_name]
                rd = c["run_dt"]
                gt = c["gates"]
                td = rd["tracker_diagnostics"]
                w.writerow([
                    c["g"], c["n_cut_star"], gen_name, c["role"], c["rk4_steps_check"],
                    rd["dt"], rd["ell_max"],
                    f"{rd['r0']:.6e}", f"{rd['r_final']:.6e}",
                    "" if rd["ell_conv_1e8"] is None else f"{rd['ell_conv_1e8']:.4f}",
                    f"{rd['reb_max']:.3e}", f"{rd['delta_r_max_plus']:.3e}",
                    f"{rd['min_stage_gap_all']:.4e}", f"{rd['min_stage_signed_qp']:.4e}",
                    rd["total_sign_change_steps"],
                    gt["tier1_mathematical_decoupling_pass"],
                    gt["tier2_physical_low_energy_pass"],
                    gt["strictly_non_resonant_signed_gap_gt_0"],
                    f"{gt['weyl_unconditional_bound_final']:.3e}",
                    f"{gt['second_order_diagnostic_estimate_final']:.3e}",
                    "" if gt["physical_max_energy_err"] is None else f"{gt['physical_max_energy_err']:.3e}",
                    "" if gt["physical_gap_errs_abs"] is None else f"{gt['physical_gap_errs_abs']['E1_minus_E0']:.3e}",
                    "" if gt["physical_gap_errs_abs"] is None else f"{gt['physical_gap_errs_abs']['E2_minus_E0']:.3e}",
                    f"{rd['eps_spec_max']:.3e}", f"{rd['eps_spec_rel_max']:.3e}",
                    f"{rd['eps_spec_low3_max']:.3e}", f"{rd['eps_frob_max']:.3e}", f"{rd['eps_herm_max']:.3e}",
                    td["rr_hits"], td["rr_refreshes"], td["rr_fallbacks_full"],
                    td["weyl_hits"], td["weyl_refreshes"],
                    td["max_active_m"], f"{td['max_accepted_rho']:.3e}",
                    f"{td['max_step_gap_speed_bound']:.4e}", f"{rd['wall_time_integrate_s']:.2f}",
                ])

    with (RESULTS_DIR / "stage1b_p1_rk4_checks.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "g", "generator", "rk4_steps_check", "dt", "dt2", "dt4",
            "traj12", "e12", "traj24", "e24", "empirical_rk4_order",
            "pass_traj12", "pass_e12", "pass_traj24", "pass_e24",
        ])
        for g_key in ("0.25", "0.50", "1.00"):
            for gen_name in ("block_swm", "fixed_sign_pq"):
                c = cases[g_key][gen_name]
                cmp = c["rk4_comparison"]
                w.writerow([
                    c["g"], gen_name, c["rk4_steps_check"],
                    cmp["dt"], cmp["dt2"], "" if cmp["dt4"] is None else cmp["dt4"],
                    f"{cmp['traj_diff_dt_dt2']:.3e}", f"{cmp['energy_diff_dt_dt2']:.3e}",
                    "" if cmp["traj_diff_dt2_dt4"] is None else f"{cmp['traj_diff_dt2_dt4']:.3e}",
                    "" if cmp["energy_diff_dt2_dt4"] is None else f"{cmp['energy_diff_dt2_dt4']:.3e}",
                    "" if cmp["empirical_rk4_order"] is None else f"{cmp['empirical_rk4_order']:.3f}",
                    cmp["pass_dt_dt2_traj"], cmp["pass_dt_dt2_energy"],
                    "" if cmp["pass_dt2_dt4_traj"] is None else cmp["pass_dt2_dt4_traj"],
                    "" if cmp["pass_dt2_dt4_energy"] is None else cmp["pass_dt2_dt4_energy"],
                ])

    with (RESULTS_DIR / "stage1b_p1_channel_diagnostics.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "g", "generator", "init_total_lyap", "init_pos_ch_count", "init_pos_ch_sum",
            "init_inv_ch_count", "dense_ckpts_with_pos_ch", "dense_max_pos_ch_sum",
            "cluster_invariant_across_1e6_1e4_1e2", "max_coupling_diff_1e6_vs_1e4",
            "max_coupling_diff_1e2_vs_1e4", "max_cluster_dim_1e4",
            "dense_gap_local_minima_below_0p1_count",
        ])
        for g_key in ("0.25", "0.50", "1.00"):
            for gen_name in ("block_swm", "fixed_sign_pq"):
                c = cases[g_key][gen_name]
                ds = c["dense_early_positive_channel_summary"]
                cs = c["dense_early_run"]["even_subspace_tracking_and_cluster_sensitivity"]
                lmins = c["dense_early_run"]["gap_local_minima_below_0p1"]
                w.writerow([
                    c["g"], gen_name,
                    f"{ds['initial_total_lyapunov_deriv']:.6e}",
                    ds["initial_positive_channel_count"],
                    f"{ds['initial_positive_channel_sum']:.6e}",
                    ds["initial_inverted_channel_count"],
                    ds["dense_ckpts_with_positive_channels"],
                    f"{ds['dense_max_positive_channel_sum']:.6e}",
                    cs["invariant_across_tols"],
                    f"{cs['max_coupling_diff_1e6_vs_1e4']:.3e}",
                    f"{cs['max_coupling_diff_1e2_vs_1e4']:.3e}",
                    cs["by_tol"]["1e-04"]["max_cluster_dim"],
                    len(lmins),
                ])

    print(f"=== Stage 1B-P1 complete in {time.perf_counter() - t_start:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
