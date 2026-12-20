#!/usr/bin/env python3
"""Reproducible Milestone 3A — Track A Cross-Coupling Validation.

Runs identical Track A optimization (w_final=1.0, w_traj=0.0, lambda_reg=0.0,
dt=5e-3, n_steps=200 [l_T=1.0], L-BFGS lr=0.5, max_iters=30) across
g in {0.1, 0.5, 1.0, 2.0} at omega=1.0 from two deterministic initializations:
  1. MKU initialization: u_0 = (0.0, 0.0) -> alpha = (1, 1, 1)
  2. Nonzero initialization: u_alt = (-0.3, 0.25)

Then performs identical long-time no-grad validation (l_max=10.0, dt=1e-3,
10,000 steps) comparing:
  - Conventional MKU: alpha = (1, 1, 1)
  - Independently optimized alpha*(g)
  - Transferred alpha*(0.5) (without reoptimization)

and evaluates diagnostic diagonal energies E_0, E_1, E_2 against converged ED.

Usage (from ML_CUT_AHO/):
    .venv/bin/python scripts/run_track_a_validation.py --device cpu
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mlcut_aho.bridge import ensure_reference_importable
from mlcut_aho.optimize import (
    TrackAConfig,
    optimize_track_a,
    validate_long_time_no_grad,
)
from mlcut_aho.torch_cut import TorchCUTSystem, resolve_device

COUPLINGS: tuple[float, ...] = (0.1, 0.5, 1.0, 2.0)
ALT_INIT_U: tuple[float, float] = (-0.3, 0.25)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Track A cross-coupling validation across g in {0.1, 0.5, 1.0, 2.0}."
    )
    parser.add_argument("--device", type=str, default="auto", help="'auto', 'cpu', or 'cuda'.")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=PROJECT_ROOT / "docs" / "track_a_validation_results.json",
        help="Optional path to save structured JSON validation results.",
    )
    args = parser.parse_args()

    device = resolve_device(args.device)
    data_dir = PROJECT_ROOT / "data" / "reference" / "degree4"
    system = TorchCUTSystem.from_directory(data_dir, device=device)

    ensure_reference_importable()
    from anharmonic_cut.spectrum.ed import ExactDiagonalizationSolver

    ed_solver = ExactDiagonalizationSolver()

    # Exact same Track A hyperparameters as the g=0.5, w_traj=0.0 pilot
    base_kwargs = dict(
        omega=1.0,
        dt=5e-3,
        n_steps=200,
        w_final=1.0,
        w_traj=0.0,
        lambda_reg=0.0,
        optimizer="lbfgs",
        max_iters=30,
        lr=0.5,
        grad_tol=1e-10,
    )

    opt_mku_init: dict[float, Any] = {}
    opt_alt_init: dict[float, Any] = {}
    ed_refs: dict[float, Any] = {}

    t_start = time.perf_counter()
    print("=== Phase 1: Independent Track A Optimization Across Couplings ===")
    for g in COUPLINGS:
        cfg = TrackAConfig(g=g, **base_kwargs)
        t0 = time.perf_counter()
        res_mku = optimize_track_a(system, cfg, initial_u=(0.0, 0.0))
        t1 = time.perf_counter()
        res_alt = optimize_track_a(system, cfg, initial_u=ALT_INIT_U)
        t2 = time.perf_counter()

        opt_mku_init[g] = res_mku
        opt_alt_init[g] = res_alt
        ed_refs[g] = ed_solver.solve_converged(omega=1.0, g=g, levels=(0, 1, 2), tol=1e-10)

        alpha_diff = float(
            np.max(np.abs(np.array(res_mku.optimized_alpha) - np.array(res_alt.optimized_alpha)))
        )
        print(
            f"g={g:.1f} | MKU-init ({t1 - t0:.1f}s): loss {res_mku.initial_loss:.4e} -> {res_mku.final_loss:.4e}, "
            f"alpha*={[round(x, 5) for x in res_mku.optimized_alpha]}, |grad|={res_mku.history[-1].grad_norm_inf:.2e}, "
            f"status={res_mku.status_message}"
        )
        print(
            f"      | ALT-init ({t2 - t1:.1f}s): loss {res_alt.initial_loss:.4e} -> {res_alt.final_loss:.4e}, "
            f"alpha*={[round(x, 5) for x in res_alt.optimized_alpha]}, |grad|={res_alt.history[-1].grad_norm_inf:.2e}, "
            f"max|d_alpha|={alpha_diff:.3e}"
        )

    alpha_transfer = opt_mku_init[0.5].optimized_alpha
    print(f"\nTransferred generator alpha*(0.5) = {[round(x, 6) for x in alpha_transfer]}")

    print("\n=== Phase 2: Long-Time No-Grad Validation (l_max=10.0, dt=1e-3, 10000 steps) ===")
    summary: dict[str, Any] = {
        "device": str(device),
        "hyperparameters": base_kwargs,
        "alt_init_u": list(ALT_INIT_U),
        "alpha_transfer_from_g0p5": list(alpha_transfer),
        "couplings": {},
    }

    for g in COUPLINGS:
        res_mku = opt_mku_init[g]
        res_alt = opt_alt_init[g]
        ed_res = ed_refs[g]
        e_ed = np.array(ed_res.energies, dtype=np.float64)

        val_mku = validate_long_time_no_grad(
            system, (1.0, 1.0, 1.0), g=g, omega=1.0, dt=1e-3, l_max=10.0
        )
        val_opt = validate_long_time_no_grad(
            system, res_mku.optimized_alpha, g=g, omega=1.0, dt=1e-3, l_max=10.0
        )
        val_tr = validate_long_time_no_grad(
            system, alpha_transfer, g=g, omega=1.0, dt=1e-3, l_max=10.0
        )

        step_diff_opt = abs(val_opt.rod_checkpoints[1.0] - res_mku.optimized_rod_final)
        step_diff_mku = abs(val_mku.rod_checkpoints[1.0] - res_mku.initial_rod_final)

        def _pack_val(v: Any) -> dict[str, Any]:
            e_arr = np.array(v.final_energies, dtype=np.float64)
            abs_err = np.abs(e_arr - e_ed)
            return {
                "alpha": list(v.alpha),
                "finite": v.finite,
                "diverged": v.diverged,
                "rod_checkpoints": {str(k): val for k, val in v.rod_checkpoints.items()},
                "l_conv_1e6": v.l_conv_1e6,
                "l_conv_1e8": v.l_conv_1e8,
                "per_channel_abs_at_l1": list(v.per_channel_abs_at_l1),
                "per_channel_abs_final": list(v.per_channel_abs_final),
                "final_energies": list(v.final_energies),
                "abs_energy_errors_vs_ed": [float(x) for x in abs_err],
            }

        summary["couplings"][f"{g:.1f}"] = {
            "g": g,
            "omega": 1.0,
            "ed_n_fock": ed_res.n_fock,
            "ed_max_error": float(ed_res.max_error),
            "ed_energies": [float(x) for x in e_ed],
            "opt_mku_init": {
                "initial_loss": res_mku.initial_loss,
                "final_loss": res_mku.final_loss,
                "optimized_u": list(res_mku.optimized_u),
                "optimized_alpha": list(res_mku.optimized_alpha),
                "final_grad_inf": res_mku.history[-1].grad_norm_inf,
                "iterations": res_mku.history[-1].iteration,
                "status": res_mku.status_message,
                "step_size_diff_l1": step_diff_opt,
            },
            "opt_alt_init": {
                "initial_loss": res_alt.initial_loss,
                "final_loss": res_alt.final_loss,
                "optimized_u": list(res_alt.optimized_u),
                "optimized_alpha": list(res_alt.optimized_alpha),
                "final_grad_inf": res_alt.history[-1].grad_norm_inf,
                "iterations": res_alt.history[-1].iteration,
                "status": res_alt.status_message,
                "max_alpha_diff_vs_mku_init": float(
                    np.max(
                        np.abs(np.array(res_mku.optimized_alpha) - np.array(res_alt.optimized_alpha))
                    )
                ),
            },
            "mku_step_size_diff_l1": step_diff_mku,
            "validation_mku": _pack_val(val_mku),
            "validation_opt": _pack_val(val_opt),
            "validation_transfer": _pack_val(val_tr),
        }

        print(f"\n--- g = {g:.1f} (ED N_fock={ed_res.n_fock}, err={ed_res.max_error:.2e}) ---")
        for label, v in (("MKU ", val_mku), ("OPT ", val_opt), ("TR  ", val_tr)):
            e_arr = np.array(v.final_energies, dtype=np.float64)
            de = np.abs(e_arr - e_ed)
            print(
                f"  {label}: ROD(1,2,5,10)=({v.rod_checkpoints[1.0]:.3e}, {v.rod_checkpoints[2.0]:.3e}, "
                f"{v.rod_checkpoints[5.0]:.3e}, {v.rod_checkpoints[10.0]:.3e}) | "
                f"l(1e-6)={v.l_conv_1e6}, l(1e-8)={v.l_conv_1e8} | "
                f"|dE|=({de[0]:.2e}, {de[1]:.2e}, {de[2]:.2e})"
            )
            print(
                f"        |h_off|(l=1)={[f'{x:.3e}' for x in v.per_channel_abs_at_l1]} | "
                f"|h_off|(l=10)={[f'{x:.3e}' for x in v.per_channel_abs_final]}"
            )
        print(
            f"  Step-size diff at l=1.0 (dt=5e-3 vs 1e-3): MKU={step_diff_mku:.3e}, OPT={step_diff_opt:.3e}"
        )

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    with args.json_out.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")

    print(f"\nValidation complete in {time.perf_counter() - t_start:.1f}s. Saved: {args.json_out}")


if __name__ == "__main__":
    main()
