#!/usr/bin/env python3
"""Stage 2A Phase II — Approach A: Variational Squeezed-Oscillator Reference Basis.

Restartable runner for g in {1.0, 2.0, 4.0}, omega = 1.0, p = 3 (p_even=2, p_odd=1).
Uses Block-SWM (phi=1.0, delta=1.0) with 2-step RK4 checks and strict tolerances.
Saves each case independently in stage2a_reference_buffer/results/approach_a/.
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

STAGE2A_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = STAGE2A_DIR.parent
FROZEN_ED_PATH = REPO_ROOT / "stage1_matrix_cut" / "results" / "ed_cutoff_convergence.json"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stage2a_reference_buffer.src.flow_runner import run_block_swm_case
from stage2a_reference_buffer.src.squeezed_basis import (
    build_squeezed_aho_hamiltonian,
    run_squeezed_ed_cutoff_convergence,
    solve_variational_omega_tilde,
)

RESULTS_DIR = STAGE2A_DIR / "results"
OUT_DIR = RESULTS_DIR / "approach_a"

COUPLINGS: tuple[float, ...] = (1.0, 2.0, 4.0)
# Generous horizons so R_target reaches well below 1e-10 (at N*_sq=60, dt=1e-4 takes ~15s!)
ELL_MAX_BY_G: dict[float, float] = {1.0: 3.0, 2.0: 3.0, 4.0: 3.0}


def _save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    tmp.replace(path)


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _worker_run_a(args: tuple[float, int, float, list[float], float, bool]) -> tuple[str, dict[str, Any]]:
    g, n_cut, ell_max, ed_bare_ref, ed_sq_eps, is_cutoff_check = args
    tag = f"a_g{g:.1f}_N{n_cut}" + ("_cutcheck" if is_cutoff_check else "")
    out_path = OUT_DIR / f"{tag}.json"
    if out_path.exists():
        print(f"[Approach A] Reusing existing {out_path.name}", flush=True)
        return tag, _load_json(out_path)

    var_info = solve_variational_omega_tilde(g, omega=1.0)
    wt = var_info["omega_tilde_star"]
    h_sq = build_squeezed_aho_hamiltonian(n_cut=n_cut, g=g, omega=1.0, omega_tilde=wt)
    # Use dt=1e-4 for N=60 (dt*||H_QQ|| <= 0.31) and dt=5e-5 for N=80 cutoff check
    dt_ov = 1.0e-4 if n_cut <= 60 else 5.0e-5
    res = run_block_swm_case(
        h_sq,
        p_buf=3,
        ed_low3_ref=ed_bare_ref,
        ed_eps_trunc=ed_sq_eps,
        ell_max=ell_max,
        save_dt=0.05,
        dt_override=dt_ov,
        run_dense_if_inverted=True,
        case_label=tag,
    )
    res["g"] = float(g)
    res["omega"] = 1.0
    res["variational_info"] = var_info
    res["is_cutoff_sensitivity_check"] = bool(is_cutoff_check)
    _save_json(out_path, res)
    gt = res["gates"]
    print(
        f"[Approach A] {tag:22s} ({res['wall_time_case_total_s']:5.1f}s) | "
        f"wt*={wt:.4f} N={n_cut} inv={res['init_separation']['total_inverted_buf_all']} "
        f"r_end={res['run_dt']['r_final']:.2e} ell8={res['run_dt']['ell_conv_1e8']} "
        f"T1={gt['tier1_pass']} T2={gt['tier2_pass']} "
        f"maxE_err={gt['raw_max_diff_vs_ed_diagnostic_only']:.2e}",
        flush=True,
    )
    return tag, res


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print("=== Stage 2A Phase II — Approach A: Variational Squeezed Basis ===", flush=True)

    frozen_ed = _load_json(FROZEN_ED_PATH)
    squeezed_ed: dict[str, Any] = {}
    jobs: list[tuple[float, int, float, list[float], float, bool]] = []

    for g in COUPLINGS:
        g_key = f"{g:.1f}"
        ed_sq = run_squeezed_ed_cutoff_convergence(g=g, omega=1.0, tol=1e-10)
        ed_bare = frozen_ed[g_key]
        diff_sq_vs_bare = float(
            np.max(
                np.abs(
                    np.asarray(ed_sq["energies_ed"], dtype=np.float64)
                    - np.asarray(ed_bare["energies_ed"], dtype=np.float64)
                )
            )
        )
        ed_sq["bare_fock_n_cut_star"] = int(ed_bare["n_cut_star"])
        ed_sq["bare_fock_energies_ed"] = ed_bare["energies_ed"]
        ed_sq["max_diff_squeezed_vs_bare_ed"] = diff_sq_vs_bare
        squeezed_ed[g_key] = ed_sq
        print(
            f"[ED-Sq] g={g_key}: N*_sq={ed_sq['n_cut_star']} (bare N*={ed_bare['n_cut_star']}) "
            f"eps_trunc={ed_sq['eps_trunc']:.2e} |sq-bare|={diff_sq_vs_bare:.2e}",
            flush=True,
        )
        # Main run at N*_sq
        jobs.append((g, int(ed_sq["n_cut_star"]), ELL_MAX_BY_G[g], ed_bare["energies_ed"], float(ed_sq["eps_trunc"]), False))
        # Cutoff-sensitivity verification run at N*_sq + 20 for g=4.0
        if g == 4.0:
            jobs.append((g, int(ed_sq["n_cut_star"]) + 20, ELL_MAX_BY_G[g], ed_bare["energies_ed"], float(ed_sq["eps_trunc"]), True))

    _save_json(RESULTS_DIR / "approach_a_squeezed_ed_convergence.json", squeezed_ed)

    collected: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_worker_run_a, j) for j in jobs]
        for fut in as_completed(futs):
            tag, res = fut.result()
            collected[tag] = res

    summary = {
        "stage": "Stage 2A Phase II — Approach A (Variational Squeezed Basis)",
        "couplings": list(COUPLINGS),
        "p_dim": 3,
        "squeezed_ed_convergence": squeezed_ed,
        "cases": collected,
        "total_wall_time_s": float(time.perf_counter() - t0),
    }
    _save_json(RESULTS_DIR / "approach_a_summary.json", summary)

    # Write CSV summary
    with (RESULTS_DIR / "approach_a_results.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "g", "n_cut", "is_cutoff_check", "omega_tilde_star", "g_over_wt3",
            "dt", "ell_max", "inv_init_all", "d_e_init", "d_o_init",
            "eps_e_init", "eps_o_init", "r0", "r_final", "ell_conv_1e8", "reb_max",
            "pos_lyap_ckpts", "traj12", "e12_phys", "eps_spec_low3", "eps_spec_rel",
            "eps_frob", "eps_herm", "d_e_final", "d_o_final", "d_gt_2eps_final",
            "matched_branches", "tier1_pass", "tier2_pass", "max_E_err_vs_bare_ED",
            "gap1_err", "gap2_err", "wall_dt_s", "wall_total_s",
        ])
        for tag in sorted(collected.keys()):
            c = collected[tag]
            vi = c["variational_info"]
            ins = c["init_separation"]
            fns = c["final_separation"]
            rd = c["run_dt"]
            cmp = c["rk4_comparison"]
            gt = c["gates"]
            w.writerow([
                c["g"], c["n_cut"], c["is_cutoff_sensitivity_check"],
                f"{vi['omega_tilde_star']:.6f}", f"{vi['g_eff_over_wt3']:.6f}",
                c["dt"], c["ell_max"], ins["total_inverted_buf_all"],
                f"{ins['even']['d_s']:.4f}", f"{ins['odd']['d_s']:.4f}",
                f"{ins['even']['epsilon_s_op2']:.4f}", f"{ins['odd']['epsilon_s_op2']:.4f}",
                f"{rd['r0']:.6e}", f"{rd['r_final']:.6e}",
                "" if rd["ell_conv_1e8"] is None else f"{rd['ell_conv_1e8']:.4f}",
                f"{rd['reb_max']:.3e}", rd["channel_diag_summary"]["pos_lyap_ckpts_full"],
                f"{cmp['traj12']:.3e}", f"{cmp['e12_phys']:.3e}",
                f"{rd['eps_spec_low3_max']:.3e}", f"{rd['eps_spec_rel_max']:.3e}",
                f"{rd['eps_frob_max']:.3e}", f"{rd['eps_herm_max']:.3e}",
                f"{fns['even']['d_s']:.4f}", f"{fns['odd']['d_s']:.4f}",
                fns["both_sectors_d_s_gt_2eps"],
                str(c["branch_matching"]["matched_phys_low3_branches"]),
                gt["tier1_pass"], gt["tier2_pass"],
                f"{gt['raw_max_diff_vs_ed_diagnostic_only']:.3e}",
                "" if gt["physical_gap_errs_abs"] is None else f"{gt['physical_gap_errs_abs']['E1_minus_E0']:.3e}",
                "" if gt["physical_gap_errs_abs"] is None else f"{gt['physical_gap_errs_abs']['E2_minus_E0']:.3e}",
                f"{rd['wall_time_integrate_s']:.2f}", f"{c['wall_time_case_total_s']:.2f}",
            ])

    print(f"=== Approach A complete in {time.perf_counter() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
