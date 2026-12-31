#!/usr/bin/env python3
"""Stage 1 exact finite-matrix AHO CUT benchmark driver.

Executes the approved Stage 1 validation protocol with incremental per-task
JSON checkpointing and 4-worker parallel execution (OMP_NUM_THREADS=1):
  1. Independent ED cutoff convergence ladder (N_cut = 20, 40, ..., 140)
  2. Synthetic resonance stress tests R1 and R2 (before physical sweep)
  3. Physical AHO benchmark sweep at g = {0.5, 1.0, 2.0, 4.0}, omega = 1.0:
       - Objective 2 (fixed-block): block_swm, fixed_sign_pq
       - Objective 1 (full-diag)  : mku, swm_cut (matched grid + g=0.5 refinement)
       - Unbounded quadratic-stiffness baselines: wegner, block_wegner
  4. Aggregates stage1_summary.json and CSV tables under results/

Strictly isolated inside ML_CUT_AHO/stage1_matrix_cut/.
"""

from __future__ import annotations

import argparse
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

STAGE1_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = STAGE1_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stage1_matrix_cut_p0.src.diagnostics import DEFAULT_ETA_RES
from stage1_matrix_cut_p0.src.generators import GeneratorSpec
from stage1_matrix_cut_p0.src.hamiltonian import (
    DEFAULT_ED_CUTOFFS,
    build_aho_hamiltonian,
    run_ed_cutoff_convergence,
)
from stage1_matrix_cut_p0.src.integrator import compare_step_sizes, integrate_cut
from stage1_matrix_cut_p0.src.resonance import run_test_r1, run_test_r2_case


RESULTS_DIR = STAGE1_DIR / "results"
RUNS_DIR = RESULTS_DIR / "runs"

# Approved physical AHO parameter schedule (omega = 1.0)
PHYSICAL_SCHEDULE: dict[float, dict[str, Any]] = {
    0.5: {"dt": 1.0e-4, "ell_max": 3.5, "save_dt": 0.05, "three_level": True,  "dt_weg": 5.0e-9},
    1.0: {"dt": 2.5e-5, "ell_max": 3.0, "save_dt": 0.05, "three_level": False, "dt_weg": 5.0e-10},
    2.0: {"dt": 1.25e-5, "ell_max": 2.5, "save_dt": 0.05, "three_level": False, "dt_weg": 1.25e-10},
    4.0: {"dt": 5.0e-6, "ell_max": 2.0, "save_dt": 0.05, "three_level": True,  "dt_weg": 1.25e-11},
}

R2_EPS_GAPS: tuple[tuple[float, bool], ...] = (
    (-0.2, True),
    (0.0, True),
    (1e-3, False),
    (1e-1, False),
)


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


def _run_ed_all() -> dict[str, Any]:
    out_path = RESULTS_DIR / "ed_cutoff_convergence.json"
    if out_path.exists():
        print("[ED] Reusing cached ed_cutoff_convergence.json", flush=True)
        return _load_json(out_path)
    ed_all: dict[str, Any] = {}
    for g in sorted(PHYSICAL_SCHEDULE.keys()):
        r = run_ed_cutoff_convergence(
            g=g, omega=1.0, cutoffs=DEFAULT_ED_CUTOFFS, tol=1e-10
        )
        ed_all[str(g)] = r
        print(
            f"[ED] g={g:.1f}: N*={r['n_cut_star']} "
            f"(back={r['diff_backward_at_star']:.2e}, eps_trunc={r['eps_trunc']:.2e}) "
            f"E0..2={[round(v, 10) for v in r['energies_ed']]}",
            flush=True,
        )
    _save_json(out_path, ed_all)
    return ed_all


def _worker_r2(args: tuple[int, float, float, bool]) -> tuple[str, dict[str, Any]]:
    n_cut, g, eps_gap, do_three_level = args
    cache_path = RUNS_DIR / f"r2_eps_{eps_gap:+.4f}.json"
    if cache_path.exists():
        return str(eps_gap), _load_json(cache_path)
    t0 = time.perf_counter()
    res = run_test_r2_case(
        n_cut=n_cut,
        g=g,
        eps_gap=eps_gap,
        ell_max=2.0,
        dt=2.5e-5,
        save_dt=0.05,
        do_three_level=do_three_level,
        eta_res=DEFAULT_ETA_RES,
    )
    res["wall_time_case_s"] = float(time.perf_counter() - t0)
    _save_json(cache_path, res)
    return str(eps_gap), res


def run_resonance_suite(ed_all: dict[str, Any], max_workers: int = 4) -> dict[str, Any]:
    out_path = RESULTS_DIR / "resonance_results.json"
    print("=== Step 4: Synthetic Resonance Stress Tests R1 & R2 ===", flush=True)
    r1_cache = RUNS_DIR / "r1_exact_2level.json"
    if r1_cache.exists():
        r1 = _load_json(r1_cache)
    else:
        r1 = run_test_r1(ell_max=5.0, dt=1e-3, save_dt=0.05, eta_res=DEFAULT_ETA_RES)
        _save_json(r1_cache, r1)
    for gname, gres in r1["results"].items():
        print(
            f"[R1] {gname:13s}: pass={gres['passed_all']} "
            f"cls={gres['classification']} reb={gres['run_dt']['reb_max']:.2e} "
            f"dR+={gres['run_dt']['delta_r_max_plus']:.2e} "
            f"dev0={gres['max_dev_from_r0']:.2e} spec={gres['run_dt']['eps_spec_max']:.2e}",
            flush=True,
        )

    n_cut_g1 = int(ed_all["1.0"]["n_cut_star"])
    tasks = [(n_cut_g1, 1.0, eps_gap, tri) for eps_gap, tri in R2_EPS_GAPS]
    r2_cases: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_worker_r2, t): t for t in tasks}
        for fut in as_completed(futs):
            key, res = fut.result()
            r2_cases[key] = res
            bs = res["generators"]["block_swm"]
            fs = res["generators"]["fixed_sign_pq"]
            print(
                f"[R2] eps={res['eps_gap']:+.3f} (3-lvl={res['do_three_level']}, "
                f"{res['wall_time_case_s']:.1f}s) | "
                f"BSWM: pass={bs['passed_block_swm_gate']} r_end={bs['run_dt']['r_final']:.2e} "
                f"reb={bs['run_dt']['reb_max']:.2e} cls={bs['classification']} "
                f"gap_min={bs['run_dt']['min_stage_gap_all']:.2e} xings={bs['run_dt']['total_sign_change_steps']} | "
                f"FS: r_end={fs['run_dt']['r_final']:.2e} reb={fs['run_dt']['reb_max']:.2e}",
                flush=True,
            )

    ordered_r2 = {str(e): r2_cases[str(e)] for e, _ in R2_EPS_GAPS}
    payload = {"R1": r1, "R2": ordered_r2}
    _save_json(out_path, payload)
    return payload


def _evaluate_physical_go(
    res: dict[str, Any],
    cmp: dict[str, Any],
    ed_entry: dict[str, Any],
    three_level: bool,
) -> dict[str, Any]:
    e_ed = np.asarray(ed_entry["energies_ed"], dtype=np.float64)
    e_p = np.asarray(res["energy_info"]["energies_p"], dtype=np.float64)
    e_err = np.abs(e_p - e_ed)
    max_e_err = float(np.max(e_err))
    gap_min = (
        res["min_stage_gap_coupled"]
        if res["objective"] == "full"
        else res["min_stage_gap_all"]
    )
    checks = {
        "non_resonant_stage_gap_gt_0": bool(gap_min > 0.0),
        "reb_max_lt_1e10": bool(res["reb_max"] < 1e-10),
        "converged_r_lt_1e8": bool(res["ell_conv_1e8"] is not None),
        "energy_err_lt_1e10": bool(max_e_err < 1e-10),
        "no_level_swapping_ordering": bool(res["energy_info"]["no_level_swapping_ordering"]),
        "eps_spec_low3_lt_1e11": bool(res["eps_spec_low3_max"] < 1e-11),
        "eps_spec_rel_lt_1e11": bool(res["eps_spec_rel_max"] < 1e-11),
        "eps_frob_lt_1e11": bool(res["eps_frob_max"] < 1e-11),
        "eps_herm_lt_1e14": bool(res["eps_herm_max"] < 1e-14),
        "ed_eps_trunc_lt_1e10": bool(ed_entry["eps_trunc"] < 1e-10),
        "rk4_dt_dt2_traj": bool(cmp["pass_dt_dt2_traj"]),
        "rk4_dt_dt2_energy": bool(cmp["pass_dt_dt2_energy"]),
    }
    if three_level:
        checks["rk4_dt2_dt4_traj"] = bool(cmp["pass_dt2_dt4_traj"])
        checks["rk4_dt2_dt4_energy"] = bool(cmp["pass_dt2_dt4_energy"])
    return {
        "energies_err_abs": [float(v) for v in e_err],
        "max_energy_err_abs": max_e_err,
        "checks": checks,
        "go_pass": bool(all(checks.values())),
    }


def _worker_physical_bounded(
    args: tuple[float, str, int, dict[str, Any], dict[str, Any]]
) -> tuple[str, dict[str, Any]]:
    g, gen_name, n_cut, sched, ed_entry = args
    key = f"phys_{gen_name}_g{g:.1f}"
    cache_path = RUNS_DIR / f"{key}.json"
    if cache_path.exists():
        return key, _load_json(cache_path)

    h0 = build_aho_hamiltonian(n_cut=n_cut, g=g, omega=1.0)
    spec = GeneratorSpec(name=gen_name, phi=1.0, delta=1.0)
    dt = float(sched["dt"])
    ell_max = float(sched["ell_max"])
    save_dt = float(sched["save_dt"])
    three_level = bool(sched["three_level"])

    t0 = time.perf_counter()
    r1 = integrate_cut(
        h0, spec, dt=dt, ell_max=ell_max, save_dt=save_dt,
        p_dim=3, eta_res=DEFAULT_ETA_RES, use_parity_split=True,
        refine_alerts=True, max_refinements=8,
    )
    r2 = integrate_cut(
        h0, spec, dt=dt / 2, ell_max=ell_max, save_dt=save_dt,
        p_dim=3, eta_res=DEFAULT_ETA_RES, use_parity_split=True,
        refine_alerts=False,
    )
    r4 = None
    if three_level:
        r4 = integrate_cut(
            h0, spec, dt=dt / 4, ell_max=ell_max, save_dt=save_dt,
            p_dim=3, eta_res=DEFAULT_ETA_RES, use_parity_split=True,
            refine_alerts=False,
        )
    cmp = compare_step_sizes(r1, r2, r4)
    # Use finest verified trajectory for reporting GO if dt and dt/2 agree; also report dt!
    go_dt = _evaluate_physical_go(r1, cmp, ed_entry, three_level)

    payload = {
        "g": float(g),
        "n_cut": int(n_cut),
        "generator": gen_name,
        "objective": spec.objective,
        "three_level": three_level,
        "wall_time_task_s": float(time.perf_counter() - t0),
        "run_dt": _strip_heavy(r1),
        "run_dt2_summary": {
            "dt": r2["dt"],
            "r_final": r2["r_final"],
            "reb_max": r2["reb_max"],
            "ell_conv_1e8": r2["ell_conv_1e8"],
            "eps_spec_max": r2["eps_spec_max"],
            "eps_spec_rel_max": r2["eps_spec_rel_max"],
            "eps_spec_low3_max": r2["eps_spec_low3_max"],
            "eps_frob_max": r2["eps_frob_max"],
            "eps_herm_max": r2["eps_herm_max"],
            "energies_p": r2["energy_info"]["energies_p"],
            "wall_time_integrate_s": r2["wall_time_integrate_s"],
        },
        "run_dt4_summary": (
            {
                "dt": r4["dt"],
                "r_final": r4["r_final"],
                "reb_max": r4["reb_max"],
                "ell_conv_1e8": r4["ell_conv_1e8"],
                "eps_spec_max": r4["eps_spec_max"],
                "eps_spec_rel_max": r4["eps_spec_rel_max"],
                "eps_spec_low3_max": r4["eps_spec_low3_max"],
                "eps_frob_max": r4["eps_frob_max"],
                "eps_herm_max": r4["eps_herm_max"],
                "energies_p": r4["energy_info"]["energies_p"],
                "wall_time_integrate_s": r4["wall_time_integrate_s"],
            }
            if r4 is not None
            else None
        ),
        "rk4_comparison": cmp,
        "go_eval": go_dt,
    }
    _save_json(cache_path, payload)
    return key, payload


def _run_obj1_refinement_diagnosis(ed_all: dict[str, Any]) -> dict[str, Any]:
    out_path = RUNS_DIR / "obj1_dt_refinement_g0.5.json"
    if out_path.exists():
        print("[Obj1-Ref] Reusing cached obj1_dt_refinement_g0.5.json", flush=True)
        return _load_json(out_path)

    n_cut = int(ed_all["0.5"]["n_cut_star"])
    h0 = build_aho_hamiltonian(n_cut=n_cut, g=0.5, omega=1.0)
    dts = (1.0e-5, 5.0e-6, 2.5e-6, 1.25e-6, 6.25e-7)
    ell_max = 0.05
    save_dt = 0.01
    out: dict[str, Any] = {"g": 0.5, "n_cut": n_cut, "ell_max": ell_max, "save_dt": save_dt, "generators": {}}

    for gen_name in ("mku", "swm_cut"):
        spec = GeneratorSpec(name=gen_name, phi=1.0, delta=1.0)
        rows = []
        for dt in dts:
            r = integrate_cut(
                h0, spec, dt=dt, ell_max=ell_max, save_dt=save_dt,
                p_dim=3, eta_res=DEFAULT_ETA_RES, use_parity_split=True,
                refine_alerts=False,
            )
            implied_steps_l35 = int(round(3.5 / dt))
            implied_time_l35_s = float(r["wall_time_integrate_s"] * (3.5 / ell_max))
            row = {
                "dt": dt,
                "n_steps": r["n_steps"],
                "r_final": r["r_final"],
                "eps_spec_max": r["eps_spec_max"],
                "eps_spec_rel_max": r["eps_spec_rel_max"],
                "eps_spec_low3_max": r["eps_spec_low3_max"],
                "eps_frob_max": r["eps_frob_max"],
                "eps_herm_max": r["eps_herm_max"],
                "rk4_heuristic_2_dt_eta": r["rk4_heuristic_2_dt_eta"],
                "min_stage_gap_all": r["min_stage_gap_all"],
                "min_stage_gap_ell": r["min_stage_gap_ell"],
                "wall_time_s": r["wall_time_integrate_s"],
                "implied_steps_ell_3p5": implied_steps_l35,
                "implied_time_ell_3p5_s": implied_time_l35_s,
            }
            rows.append(row)
            print(
                f"[Obj1-Ref] {gen_name:7s} dt={dt:.2e}: "
                f"spec_rel={row['eps_spec_rel_max']:.2e} frob={row['eps_frob_max']:.2e} "
                f"2dteta={row['rk4_heuristic_2_dt_eta']:.2e} "
                f"min_gap={row['min_stage_gap_all']:.2e} ({row['wall_time_s']:.2f}s)",
                flush=True,
            )
        out["generators"][gen_name] = rows

    _save_json(out_path, out)
    return out


def _run_wegner_stiffness(ed_all: dict[str, Any]) -> dict[str, Any]:
    out_path = RUNS_DIR / "wegner_stiffness_analysis.json"
    if out_path.exists():
        print("[Wegner] Reusing cached wegner_stiffness_analysis.json", flush=True)
        return _load_json(out_path)

    out: dict[str, Any] = {}
    for g in sorted(PHYSICAL_SCHEDULE.keys()):
        sched = PHYSICAL_SCHEDULE[g]
        n_cut = int(ed_all[str(g)]["n_cut_star"])
        h0 = build_aho_hamiltonian(n_cut=n_cut, g=g, omega=1.0)
        d0 = np.diag(h0)
        d_diff = np.abs(d0[:, None] - d0[None, :])
        np.fill_diagonal(d_diff, np.inf)
        max_de = float(np.max(d0) - np.min(d0))
        min_de_even = float(
            np.min(np.abs(np.diff(np.sort(d0[0::2]))))
        )
        ep0 = np.linalg.eigvalsh(h0[:3, :3])
        eq0 = np.linalg.eigvalsh(h0[3:, 3:])
        max_dlam_pq = float(np.max(np.abs(ep0[:, None] - eq0[None, :])))
        min_dlam_pq = float(np.min(np.abs(ep0[:, None] - eq0[None, :])))
        # Even-sector min gap for Block-Wegner
        ep_e = np.linalg.eigvalsh(h0[np.ix_([0, 2], [0, 2])])
        ev_q = np.arange(4, n_cut, 2)
        eq_e = np.linalg.eigvalsh(h0[np.ix_(ev_q, ev_q)])
        min_dlam_pq_even = float(np.min(np.abs(ep_e[:, None] - eq_e[None, :])))

        dt_weg = float(sched["dt_weg"])
        save_dt = 200.0 * dt_weg
        ell_max = 2000.0 * dt_weg
        three_level = bool(sched["three_level"])

        entry: dict[str, Any] = {
            "g": g,
            "n_cut": n_cut,
            "max_diag_diff": max_de,
            "min_diag_diff_even": min_de_even,
            "wegner_stiffness_rate_max": max_de ** 2,
            "wegner_stiffness_ratio": (max_de / max(min_de_even, 1e-30)) ** 2,
            "max_dlam_pq": max_dlam_pq,
            "min_dlam_pq": min_dlam_pq,
            "min_dlam_pq_even": min_dlam_pq_even,
            "block_wegner_stiffness_rate_max": max_dlam_pq ** 2,
            "block_wegner_stiffness_ratio": (max_dlam_pq / max(min_dlam_pq, 1e-30)) ** 2,
            "dt_weg": dt_weg,
            "ell_max_short": ell_max,
            "save_dt_short": save_dt,
            "short_window_runs": {},
        }

        for gen_name in ("wegner", "block_wegner"):
            spec = GeneratorSpec(name=gen_name, phi=1.0, delta=1.0)
            r1 = integrate_cut(
                h0, spec, dt=dt_weg, ell_max=ell_max, save_dt=save_dt,
                p_dim=3, eta_res=DEFAULT_ETA_RES, use_parity_split=True,
                refine_alerts=False,
            )
            r2 = integrate_cut(
                h0, spec, dt=dt_weg / 2, ell_max=ell_max, save_dt=save_dt,
                p_dim=3, eta_res=DEFAULT_ETA_RES, use_parity_split=True,
                refine_alerts=False,
            )
            r4 = None
            if three_level:
                r4 = integrate_cut(
                    h0, spec, dt=dt_weg / 4, ell_max=ell_max, save_dt=save_dt,
                    p_dim=3, eta_res=DEFAULT_ETA_RES, use_parity_split=True,
                    refine_alerts=False,
                )
            cmp = compare_step_sizes(r1, r2, r4)
            # Lower-bound flow time to reach 1e-8 from slowest damping rate
            # R ~ exp(-gap_min^2 * l) => l_conv >= ln(r0 / 1e-8) / gap_min^2
            # Wait: for Block-Wegner in exact matrix space, slow mode is min_dlam_pq^2;
            # for Wegner, min_de_even^2.
            slow_gap = min_de_even if gen_name == "wegner" else min_dlam_pq
            l_est = float(np.log(max(r1["r0"], 1e-7) / 1e-8) / max(slow_gap ** 2, 1e-30))
            steps_est = float(l_est / dt_weg)
            time_est_s = float(steps_est * (r1["wall_time_integrate_s"] / r1["n_steps"]))

            entry["short_window_runs"][gen_name] = {
                "r0": r1["r0"],
                "r_final": r1["r_final"],
                "reb_max": r1["reb_max"],
                "delta_r_max_plus": r1["delta_r_max_plus"],
                "eps_spec_max": r1["eps_spec_max"],
                "eps_spec_rel_max": r1["eps_spec_rel_max"],
                "eps_spec_low3_max": r1["eps_spec_low3_max"],
                "eps_frob_max": r1["eps_frob_max"],
                "eps_herm_max": r1["eps_herm_max"],
                "rk4_heuristic_2_dt_eta": r1["rk4_heuristic_2_dt_eta"],
                "wall_time_2000_steps_s": r1["wall_time_integrate_s"],
                "rk4_comparison": cmp,
                "estimated_ell_conv_1e8": l_est,
                "estimated_steps_to_1e8": steps_est,
                "estimated_wall_time_to_1e8_s": time_est_s,
                "go_verdict": "NO-GO (quadratic stiffness in explicit fixed-step RK4)",
            }
            print(
                f"[Wegner] g={g:.1f} {gen_name:12s} dt={dt_weg:.2e}: "
                f"reb={r1['reb_max']:.2e} spec_rel={r1['eps_spec_rel_max']:.2e} "
                f"ord={cmp['empirical_rk4_order']} est_steps={steps_est:.2e} "
                f"({r1['wall_time_integrate_s']:.2f}s/2k st)",
                flush=True,
            )
        out[str(g)] = entry

    _save_json(out_path, out)
    return out


def _write_csv_tables(
    ed_all: dict[str, Any],
    res_data: dict[str, Any] | None,
    phys_data: dict[str, Any] | None,
    weg_data: dict[str, Any] | None,
) -> None:
    # 1. ED cutoff table
    with (RESULTS_DIR / "ed_cutoff_convergence.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["g", "omega", "n_cut", "E0", "E1", "E2", "diff_backward", "diff_forward", "is_selected"])
        for g_str in sorted(ed_all.keys(), key=float):
            ed = ed_all[g_str]
            for row in ed["table"]:
                w.writerow([
                    ed["g"], ed["omega"], row["n_cut"],
                    f"{row['energies'][0]:.15f}",
                    f"{row['energies'][1]:.15f}",
                    f"{row['energies'][2]:.15f}",
                    "" if row["diff_backward"] is None else f"{row['diff_backward']:.3e}",
                    "" if row["diff_forward"] is None else f"{row['diff_forward']:.3e}",
                    row["is_selected"],
                ])

    # 2. Resonance R1/R2 CSV
    if res_data is not None:
        with (RESULTS_DIR / "resonance_r1_r2.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow([
                "test", "eps_gap", "generator", "dt", "ell_max",
                "r0", "r_final", "reb_max", "delta_r_max_plus",
                "min_stage_gap", "final_gap", "w_res_init", "w_res_final",
                "eps_spec_max", "eps_spec_rel_max", "eps_frob_max", "eps_herm_max",
                "sign_change_steps", "classification", "pass_gate", "wall_time_s",
            ])
            r1 = res_data["R1"]
            for gname, gres in r1["results"].items():
                rd = gres["run_dt"]
                w.writerow([
                    "R1", 0.0, gname, rd["dt"], rd["ell_max"],
                    f"{rd['r0']:.6e}", f"{rd['r_final']:.6e}",
                    f"{rd['reb_max']:.3e}", f"{rd['delta_r_max_plus']:.3e}",
                    f"{rd['min_stage_gap_all']:.3e}", f"{rd['gap_ckpt'][-1]:.3e}",
                    f"{rd['w_res_ckpt'][0]:.6f}", f"{rd['w_res_ckpt'][-1]:.6f}",
                    f"{rd['eps_spec_max']:.3e}", f"{rd['eps_spec_rel_max']:.3e}",
                    f"{rd['eps_frob_max']:.3e}", f"{rd['eps_herm_max']:.3e}",
                    rd["total_sign_change_steps"], gres["classification"],
                    gres["passed_all"], f"{rd['wall_time_integrate_s']:.3f}",
                ])
            for eps_str, case in res_data["R2"].items():
                for gname, gres in case["generators"].items():
                    rd = gres["run_dt"]
                    w.writerow([
                        "R2", case["eps_gap"], gname, rd["dt"], rd["ell_max"],
                        f"{rd['r0']:.6e}", f"{rd['r_final']:.6e}",
                        f"{rd['reb_max']:.3e}", f"{rd['delta_r_max_plus']:.3e}",
                        f"{rd['min_stage_gap_all']:.3e}", f"{rd['gap_ckpt'][-1]:.3e}",
                        f"{rd['w_res_ckpt'][0]:.6f}", f"{rd['w_res_ckpt'][-1]:.6f}",
                        f"{rd['eps_spec_max']:.3e}", f"{rd['eps_spec_rel_max']:.3e}",
                        f"{rd['eps_frob_max']:.3e}", f"{rd['eps_herm_max']:.3e}",
                        rd["total_sign_change_steps"], gres["classification"],
                        gres["passed_block_swm_gate"], f"{rd['wall_time_integrate_s']:.3f}",
                    ])

    # 3. Objective 1 & Objective 2 physical CSVs + RK4 convergence CSV
    if phys_data is not None:
        header = [
            "g", "n_cut", "generator", "dt", "ell_max", "r0", "r_final",
            "reb_max", "delta_r_max_plus", "ell_conv_1e8",
            "E0_err", "E1_err", "E2_err", "max_E_err",
            "no_level_swapping", "min_stage_gap", "min_stage_gap_ell",
            "sign_change_steps", "eps_spec_max", "eps_spec_rel_max",
            "eps_spec_low3_max", "eps_frob_max", "eps_herm_max",
            "rk4_heuristic_2dt_eta", "go_pass", "wall_time_s",
        ]
        f1 = (RESULTS_DIR / "physical_aho_objective1.csv").open("w", newline="", encoding="utf-8")
        f2 = (RESULTS_DIR / "physical_aho_objective2.csv").open("w", newline="", encoding="utf-8")
        fk = (RESULTS_DIR / "rk4_convergence_checks.csv").open("w", newline="", encoding="utf-8")
        w1, w2, wk = csv.writer(f1), csv.writer(f2), csv.writer(fk)
        w1.writerow(header)
        w2.writerow(header)
        wk.writerow([
            "g", "generator", "objective", "dt", "dt2", "dt4",
            "traj_diff_dt_dt2", "energy_diff_dt_dt2",
            "traj_diff_dt2_dt4", "energy_diff_dt2_dt4",
            "empirical_rk4_order", "pass_dt_dt2_traj", "pass_dt_dt2_energy",
            "pass_dt2_dt4_traj", "pass_dt2_dt4_energy",
        ])
        for key in sorted(phys_data.keys()):
            item = phys_data[key]
            rd = item["run_dt"]
            ge = item["go_eval"]
            mg = rd["min_stage_gap_coupled"] if item["objective"] == "full" else rd["min_stage_gap_all"]
            row = [
                item["g"], item["n_cut"], item["generator"], rd["dt"], rd["ell_max"],
                f"{rd['r0']:.6e}", f"{rd['r_final']:.6e}",
                f"{rd['reb_max']:.3e}", f"{rd['delta_r_max_plus']:.3e}",
                "" if rd["ell_conv_1e8"] is None else f"{rd['ell_conv_1e8']:.4f}",
                f"{ge['energies_err_abs'][0]:.3e}",
                f"{ge['energies_err_abs'][1]:.3e}",
                f"{ge['energies_err_abs'][2]:.3e}",
                f"{ge['max_energy_err_abs']:.3e}",
                rd["energy_info"]["no_level_swapping_ordering"],
                f"{mg:.3e}", f"{rd['min_stage_gap_ell']:.6f}",
                rd["total_sign_change_steps"],
                f"{rd['eps_spec_max']:.3e}", f"{rd['eps_spec_rel_max']:.3e}",
                f"{rd['eps_spec_low3_max']:.3e}", f"{rd['eps_frob_max']:.3e}",
                f"{rd['eps_herm_max']:.3e}", f"{rd['rk4_heuristic_2_dt_eta']:.3e}",
                ge["go_pass"], f"{rd['wall_time_integrate_s']:.3f}",
            ]
            (w1 if item["objective"] == "full" else w2).writerow(row)
            cmp = item["rk4_comparison"]
            wk.writerow([
                item["g"], item["generator"], item["objective"],
                cmp["dt"], cmp["dt2"], "" if cmp["dt4"] is None else cmp["dt4"],
                f"{cmp['traj_diff_dt_dt2']:.3e}", f"{cmp['energy_diff_dt_dt2']:.3e}",
                "" if cmp["traj_diff_dt2_dt4"] is None else f"{cmp['traj_diff_dt2_dt4']:.3e}",
                "" if cmp["energy_diff_dt2_dt4"] is None else f"{cmp['energy_diff_dt2_dt4']:.3e}",
                "" if cmp["empirical_rk4_order"] is None else f"{cmp['empirical_rk4_order']:.3f}",
                cmp["pass_dt_dt2_traj"], cmp["pass_dt_dt2_energy"],
                "" if cmp["pass_dt2_dt4_traj"] is None else cmp["pass_dt2_dt4_traj"],
                "" if cmp["pass_dt2_dt4_energy"] is None else cmp["pass_dt2_dt4_energy"],
            ])
        f1.close()
        f2.close()
        fk.close()

    # 4. Wegner stiffness CSV
    if weg_data is not None:
        with (RESULTS_DIR / "wegner_stiffness_analysis.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow([
                "g", "n_cut", "generator", "max_gap", "min_gap", "stiffness_ratio",
                "dt_weg", "ell_max_short", "r0", "r_final", "reb_max",
                "eps_spec_rel_max", "eps_frob_max", "empirical_rk4_order",
                "wall_time_2k_steps_s", "est_steps_to_1e8", "est_wall_time_to_1e8_s",
            ])
            for g_str in sorted(weg_data.keys(), key=float):
                e = weg_data[g_str]
                for gname, sr in e["short_window_runs"].items():
                    max_g = e["max_diag_diff"] if gname == "wegner" else e["max_dlam_pq"]
                    min_g = e["min_diag_diff_even"] if gname == "wegner" else e["min_dlam_pq"]
                    srat = e["wegner_stiffness_ratio"] if gname == "wegner" else e["block_wegner_stiffness_ratio"]
                    ord_v = sr["rk4_comparison"]["empirical_rk4_order"]
                    w.writerow([
                        e["g"], e["n_cut"], gname, f"{max_g:.3e}", f"{min_g:.3e}", f"{srat:.3e}",
                        e["dt_weg"], e["ell_max_short"], f"{sr['r0']:.6e}", f"{sr['r_final']:.6e}",
                        f"{sr['reb_max']:.3e}", f"{sr['eps_spec_rel_max']:.3e}",
                        f"{sr['eps_frob_max']:.3e}", "" if ord_v is None else f"{ord_v:.3f}",
                        f"{sr['wall_time_2000_steps_s']:.3f}",
                        f"{sr['estimated_steps_to_1e8']:.3e}",
                        f"{sr['estimated_wall_time_to_1e8_s']:.3e}",
                    ])


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 finite-matrix AHO CUT benchmark")
    parser.add_argument("--only-resonance", action="store_true")
    parser.add_argument("--only-physical", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    ed_all = _run_ed_all()

    res_data = None
    if not args.only_physical:
        res_data = run_resonance_suite(ed_all, max_workers=args.workers)
    elif (RESULTS_DIR / "resonance_results.json").exists():
        res_data = _load_json(RESULTS_DIR / "resonance_results.json")

    phys_data = None
    obj1_ref = None
    weg_data = None
    if not args.only_resonance:
        print("=== Step 5: Physical AHO Parameter Sweep ===", flush=True)
        # Order heavier tasks first so 4-worker load stays balanced
        bounded_gens = ("block_swm", "fixed_sign_pq", "swm_cut", "mku")
        tasks = []
        for g in (4.0, 2.0, 1.0, 0.5):
            sched = PHYSICAL_SCHEDULE[g]
            n_cut = int(ed_all[str(g)]["n_cut_star"])
            for gname in bounded_gens:
                tasks.append((g, gname, n_cut, sched, ed_all[str(g)]))

        phys_data = {}
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(_worker_physical_bounded, t): t for t in tasks}
            for fut in as_completed(futs):
                key, item = fut.result()
                phys_data[key] = item
                rd = item["run_dt"]
                ge = item["go_eval"]
                print(
                    f"[Phys] g={item['g']:.1f} {item['generator']:13s} "
                    f"({item['wall_time_task_s']:6.1f}s) | "
                    f"r_end={rd['r_final']:.2e} lconv={rd['ell_conv_1e8']} "
                    f"reb={rd['reb_max']:.2e} maxE={ge['max_energy_err_abs']:.2e} "
                    f"swap_ok={rd['energy_info']['no_level_swapping_ordering']} "
                    f"spec_rel={rd['eps_spec_rel_max']:.2e} frob={rd['eps_frob_max']:.2e} "
                    f"GO={ge['go_pass']}",
                    flush=True,
                )

        obj1_ref = _run_obj1_refinement_diagnosis(ed_all)
        weg_data = _run_wegner_stiffness(ed_all)

        summary = {
            "ed_cutoff_convergence": ed_all,
            "resonance": res_data,
            "physical_bounded": phys_data,
            "objective1_refinement_g05": obj1_ref,
            "wegner_stiffness": weg_data,
            "total_driver_wall_time_s": float(time.perf_counter() - t_start),
        }
        _save_json(RESULTS_DIR / "stage1_summary.json", summary)

    _write_csv_tables(ed_all, res_data, phys_data, weg_data)
    print(f"=== Done in {time.perf_counter() - t_start:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
