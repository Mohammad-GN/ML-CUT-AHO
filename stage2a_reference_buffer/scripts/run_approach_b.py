#!/usr/bin/env python3
"""Stage 2A Phase III — Approach B: Enlarged Low-Energy Buffer Projector.

Restartable runner testing p_buf in {3, 5, 7, 9} (fixed physical ranks p_even=2, p_odd=1)
at g in {1.0, 2.0, 4.0}, omega = 1.0 using Block-SWM (phi=1.0, delta=1.0) with 2-step RK4 checks.
Saves each completed (g, p_buf) case independently in stage2a_reference_buffer/results/approach_b/.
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

STAGE2A_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = STAGE2A_DIR.parent
FROZEN_ED_PATH = REPO_ROOT / "stage1_matrix_cut" / "results" / "ed_cutoff_convergence.json"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stage1_matrix_cut_p0.src.hamiltonian import build_aho_hamiltonian
from stage2a_reference_buffer.src.buffer_projector import BUFFER_CANDIDATES
from stage2a_reference_buffer.src.flow_runner import run_block_swm_case

RESULTS_DIR = STAGE2A_DIR / "results"
OUT_DIR = RESULTS_DIR / "approach_b"

# Schedule per coupling: dt chosen for RK4 stability & accuracy (dt * ||H_QQ||_2 < 1.0)
B_SCHEDULE: dict[float, dict[str, Any]] = {
    1.0: {"dt": 2.5e-5, "ell_max": 2.5, "save_dt": 0.05},
    2.0: {"dt": 1.25e-5, "ell_max": 2.0, "save_dt": 0.05},
    4.0: {"dt": 5.0e-6, "ell_max": 1.2, "save_dt": 0.05},
}


def _save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    tmp.replace(path)


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _worker_run_b(args: tuple[float, int, int, float, float, float, list[float], float]) -> tuple[str, dict[str, Any]]:
    g, p_buf, n_cut, dt, ell_max, save_dt, ed_ref, ed_eps = args
    tag = f"b_g{g:.1f}_p{p_buf}_N{n_cut}"
    out_path = OUT_DIR / f"{tag}.json"
    if out_path.exists():
        print(f"[Approach B] Reusing existing {out_path.name}", flush=True)
        return tag, _load_json(out_path)

    h_bare = build_aho_hamiltonian(n_cut=n_cut, g=g, omega=1.0)
    # Run dense inverted-channel tracking only for p_buf=3 (where physical channels invert)
    # or p_buf=5 at g=4.0 (where 1 physical channel inverts); all cases record full checkpoint
    # channel Lyapunov diagnostics via record_channel_diagnostics=True.
    run_dense = bool(p_buf == 3 or (g >= 4.0 and p_buf == 5))
    res = run_block_swm_case(
        h_bare,
        p_buf=p_buf,
        ed_low3_ref=ed_ref,
        ed_eps_trunc=ed_eps,
        ell_max=ell_max,
        save_dt=save_dt,
        dt_override=dt,
        run_dense_if_inverted=run_dense,
        case_label=tag,
    )
    res["g"] = float(g)
    res["omega"] = 1.0
    _save_json(out_path, res)
    gt = res["gates"]
    bm = res["branch_matching"]
    fns = res["final_separation"]
    print(
        f"[Approach B] {tag:22s} ({res['wall_time_case_total_s']:6.1f}s) | "
        f"inv_init=(all:{res['init_separation']['total_inverted_buf_all']:2d},phys:{res['init_separation']['total_inverted_phys_only']}) "
        f"r_end={res['run_dt']['r_final']:.2e} ell8={res['run_dt']['ell_conv_1e8']} "
        f"d>2eps={fns['both_sectors_d_s_gt_2eps']} phys={bm['matched_phys_low3_branches']} "
        f"T1={gt['tier1_pass']} T2={gt['tier2_pass']} "
        f"maxE_err={gt['raw_max_diff_vs_ed_diagnostic_only']:.2e}",
        flush=True,
    )
    return tag, res


def rebuild_summary_and_csv(frozen_ed: dict[str, Any]) -> None:
    """Aggregate all completed Approach B JSONs into summary JSON and CSV."""
    collected: dict[str, dict[str, Any]] = {}
    for p in sorted(OUT_DIR.glob("b_g*.json")):
        obj = _load_json(p)
        collected[obj["case_label"]] = obj

    # Non-circular smallest valid buffer selection per coupling (using ONLY non-ED criteria,
    # then reporting post-hoc ED agreement separately!)
    selection_by_g: dict[str, Any] = {}
    for g in (1.0, 2.0, 4.0):
        g_key = f"{g:.1f}"
        nc = int(frozen_ed[g_key]["n_cut_star"])
        smallest_noncirc_valid = None
        smallest_tier2_pass = None
        smallest_both_t1_t2 = None
        for pb in BUFFER_CANDIDATES:
            tag = f"b_g{g_key}_p{pb}_N{nc}"
            if tag not in collected:
                continue
            c = collected[tag]
            rd = c["run_dt"]
            fns = c["final_separation"]
            gt = c["gates"]
            # Pure non-circular mathematical decoupling + sector separation criterion (NO ED!)
            noncirc_ok = bool(
                rd["ell_conv_1e8"] is not None
                and rd["reb_max"] < 1e-10
                and fns["both_sectors_d_s_gt_2eps"]
                and fns["alternating_parity_order"]
            )
            if noncirc_ok and smallest_noncirc_valid is None:
                smallest_noncirc_valid = pb
            if gt["tier2_pass"] and smallest_tier2_pass is None:
                smallest_tier2_pass = pb
            if gt["tier1_pass"] and gt["tier2_pass"] and smallest_both_t1_t2 is None:
                smallest_both_t1_t2 = pb
        selection_by_g[g_key] = {
            "n_cut_star": nc,
            "smallest_noncircular_separated_p_buf": smallest_noncirc_valid,
            "smallest_posthoc_tier2_pass_p_buf": smallest_tier2_pass,
            "smallest_both_tier1_and_tier2_pass_p_buf": smallest_both_t1_t2,
        }

    summary = {
        "stage": "Stage 2A Phase III — Approach B (Enlarged Low-Energy Buffer Projector)",
        "buffer_candidates": list(BUFFER_CANDIDATES),
        "selection_by_g": selection_by_g,
        "cases": collected,
    }
    _save_json(RESULTS_DIR / "approach_b_summary.json", summary)

    with (RESULTS_DIR / "approach_b_results.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "g", "n_cut", "p_buf", "p_even_buf", "p_odd_buf", "dt", "ell_max",
            "inv_init_all", "inv_init_phys", "d_e_init", "d_o_init",
            "eps_e_init", "eps_o_init", "r0", "r_final", "ell_conv_1e8", "reb_max",
            "pos_lyap_ckpts", "traj12", "e12_buf", "e12_phys",
            "eps_spec_low3", "eps_spec_rel", "eps_frob", "eps_herm",
            "d_e_final", "d_o_final", "eps_e_final", "eps_o_final",
            "d_gt_2eps_final", "quad_bound_final",
            "matched_phys_branches", "matched_all_buf_branches",
            "tier1_pass", "tier2_pass", "max_E_err_vs_bare_ED",
            "gap1_err", "gap2_err", "wall_dt_s", "wall_total_s",
        ])
        for g in (1.0, 2.0, 4.0):
            g_key = f"{g:.1f}"
            nc = int(frozen_ed[g_key]["n_cut_star"])
            for pb in BUFFER_CANDIDATES:
                tag = f"b_g{g_key}_p{pb}_N{nc}"
                if tag not in collected:
                    continue
                c = collected[tag]
                ins = c["init_separation"]
                fns = c["final_separation"]
                rd = c["run_dt"]
                cmp = c["rk4_comparison"]
                gt = c["gates"]
                bm = c["branch_matching"]
                w.writerow([
                    c["g"], c["n_cut"], pb, c["p_even_buf"], c["p_odd_buf"],
                    c["dt"], c["ell_max"],
                    ins["total_inverted_buf_all"], ins["total_inverted_phys_only"],
                    f"{ins['even']['d_s']:.4f}", f"{ins['odd']['d_s']:.4f}",
                    f"{ins['even']['epsilon_s_op2']:.4f}", f"{ins['odd']['epsilon_s_op2']:.4f}",
                    f"{rd['r0']:.6e}", f"{rd['r_final']:.6e}",
                    "" if rd["ell_conv_1e8"] is None else f"{rd['ell_conv_1e8']:.4f}",
                    f"{rd['reb_max']:.3e}", rd["channel_diag_summary"]["pos_lyap_ckpts_full"],
                    f"{cmp['traj12']:.3e}", f"{cmp['e12_buf']:.3e}", f"{cmp['e12_phys']:.3e}",
                    f"{rd['eps_spec_low3_max']:.3e}", f"{rd['eps_spec_rel_max']:.3e}",
                    f"{rd['eps_frob_max']:.3e}", f"{rd['eps_herm_max']:.3e}",
                    f"{fns['even']['d_s']:.4f}", f"{fns['odd']['d_s']:.4f}",
                    f"{fns['even']['epsilon_s_op2']:.3e}", f"{fns['odd']['epsilon_s_op2']:.3e}",
                    fns["both_sectors_d_s_gt_2eps"],
                    "" if fns["max_rigorous_quad_bound"] is None else f"{fns['max_rigorous_quad_bound']:.3e}",
                    str(bm["matched_phys_low3_branches"]),
                    str(bm["matched_all_buf_branches"]),
                    gt["tier1_pass"], gt["tier2_pass"],
                    f"{gt['raw_max_diff_vs_ed_diagnostic_only']:.3e}",
                    "" if gt["physical_gap_errs_abs"] is None else f"{gt['physical_gap_errs_abs']['E1_minus_E0']:.3e}",
                    "" if gt["physical_gap_errs_abs"] is None else f"{gt['physical_gap_errs_abs']['E2_minus_E0']:.3e}",
                    f"{rd['wall_time_integrate_s']:.2f}", f"{c['wall_time_case_total_s']:.2f}",
                ])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--couplings", type=float, nargs="+", default=[1.0, 2.0, 4.0])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"=== Stage 2A Phase III — Approach B (couplings={args.couplings}) ===", flush=True)

    frozen_ed = _load_json(FROZEN_ED_PATH)
    jobs: list[tuple[float, int, int, float, float, float, list[float], float]] = []
    for g in args.couplings:
        g_key = f"{g:.1f}"
        ed_entry = frozen_ed[g_key]
        nc = int(ed_entry["n_cut_star"])
        sched = B_SCHEDULE[g]
        for pb in BUFFER_CANDIDATES:
            jobs.append((
                g, pb, nc,
                float(sched["dt"]), float(sched["ell_max"]), float(sched["save_dt"]),
                ed_entry["energies_ed"], float(ed_entry["eps_trunc"]),
            ))

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_worker_run_b, j) for j in jobs]
        for fut in as_completed(futs):
            fut.result()

    rebuild_summary_and_csv(frozen_ed)
    print(f"=== Approach B batch complete in {time.perf_counter() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
