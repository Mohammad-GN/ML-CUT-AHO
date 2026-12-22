#!/usr/bin/env python3
"""Stage B bounded convergence experiment for DeepCUTOrderTruncation(M=4).

1. Verifies exact MKU baseline discrepancies (alpha_c = 1) against anharmonic_cut.
2. Runs bounded grouped-weight log-ROD optimization (Adam, 40 steps, dt=5e-3,
   l_T=1.0) at g in {0.5, 1.0} (omega=1.0) over the 8 (|Delta n|, O_min) groups.
3. Validates MKU vs. optimized grouped weights under torch.no_grad() to l=10.0
   (dt=1e-3, 10,000 steps), reporting total & per-group residuals, independent ED
   energies (diagnostic only), runtime, and memory usage.

Usage (from ML_CUT_AHO/):
    .venv/bin/python -u scripts/run_stage_b_o4_experiment.py --device cpu
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import sys
import time
import tracemalloc
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mlcut_aho.bridge import ensure_reference_importable
from mlcut_aho.sparse_cut import (
    GroupedSoftmaxGenerator,
    TorchSparseCUTSystem,
    compute_diagonal_energies_sparse,
    compute_per_group_residuals_sparse,
    compute_rod_rep_sparse,
    compute_rod_weighted_sparse,
    compute_sparse_log_rod_loss,
    evaluate_mku_eta_sparse,
    evaluate_sparse_rhs_torch,
    integrate_rk4_sparse_torch,
    rk4_step_sparse_torch,
)
from mlcut_aho.torch_cut import DEFAULT_DTYPE, resolve_device


def _read_proc_memory_mb() -> dict[str, float]:
    out: dict[str, float] = {}
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith(("VmRSS:", "VmHWM:")):
                key, val = line.split(":", 1)
                out[key] = float(val.strip().split()[0]) / 1024.0
    return out


def _validate_sparse_long_time(
    system: TorchSparseCUTSystem,
    term_alpha: torch.Tensor,
    *,
    g: float,
    omega: float = 1.0,
    dt: float = 1e-3,
    l_max: float = 10.0,
    checkpoints: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 5.0, 10.0),
    div_limit: float = 1e2,
) -> dict[str, Any]:
    n_steps = int(round(l_max / dt))
    ckpt_steps = {int(round(ell / dt)): float(ell) for ell in checkpoints}
    step_l1 = int(round(1.0 / dt))

    def gen(y: torch.Tensor, ell: torch.Tensor) -> torch.Tensor:
        del ell
        return term_alpha * y.index_select(-1, system.off_diagonal_indices)

    rod_ckpts: dict[str, float] = {}
    grp_l1: list[float] = []
    l_conv_1e6: float | None = None
    l_conv_1e8: float | None = None
    finite = True
    diverged = False

    with torch.no_grad():
        y = system.initial_coefficients(g=g, omega=omega)
        dt_t = torch.tensor(float(dt), dtype=DEFAULT_DTYPE, device=system.device)
        rod0 = float(compute_rod_weighted_sparse(system, y).cpu().item())
        if 0 in ckpt_steps:
            rod_ckpts["0.0"] = rod0

        for step in range(1, n_steps + 1):
            y = rk4_step_sparse_torch(system, y, (step - 1) * dt, dt_t, generator_fn=gen)
            if not bool(torch.all(torch.isfinite(y)).cpu().item()):
                finite = False
                diverged = True
                break
            rod_val = float(compute_rod_weighted_sparse(system, y).cpu().item())
            if (not math.isfinite(rod_val)) or rod_val > div_limit:
                diverged = True
                break
            cur_ell = step * dt
            if l_conv_1e6 is None and rod_val < 1e-6:
                l_conv_1e6 = cur_ell
            if l_conv_1e8 is None and rod_val < 1e-8:
                l_conv_1e8 = cur_ell
            if step == step_l1:
                grp_l1 = [float(x) for x in compute_per_group_residuals_sparse(system, y).cpu().tolist()]
            if step in ckpt_steps:
                rod_ckpts[str(ckpt_steps[step])] = rod_val

        grp_fin = [float(x) for x in compute_per_group_residuals_sparse(system, y).cpu().tolist()]
        e_fin = [float(x) for x in compute_diagonal_energies_sparse(system, y, (0, 1, 2)).cpu().tolist()]

    return {
        "finite": finite,
        "diverged": diverged,
        "rod_checkpoints": rod_ckpts,
        "l_conv_1e6": l_conv_1e6,
        "l_conv_1e8": l_conv_1e8,
        "per_group_res_at_l1": grp_l1,
        "per_group_res_at_l10": grp_fin,
        "final_energies": e_fin,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage B M=4 DeepCUT verification and pilot.")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=PROJECT_ROOT / "docs" / "stage_b_o4_results.json",
    )
    args = parser.parse_args()

    tracemalloc.start()
    t_total_start = time.perf_counter()

    device = resolve_device(args.device)
    data_dir = PROJECT_ROOT / "data" / "reference" / "deepcut_o4"
    sys_t = TorchSparseCUTSystem.from_directory(data_dir, device=device)

    ensure_reference_importable()
    from anharmonic_cut.algebra import HermitianSymmetry
    from anharmonic_cut.flow import FlowEquationBuilder
    from anharmonic_cut.generators import MKUGenerator
    from anharmonic_cut.integrator import FlowConfig, RK4Integrator
    from anharmonic_cut.integrator.rhs import get_compiled_rhs
    from anharmonic_cut.model import QuarticOscillatorModel
    from anharmonic_cut.rod import RODConvention
    from anharmonic_cut.spectrum import EffectiveHamiltonian
    from anharmonic_cut.spectrum.ed import ExactDiagonalizationSolver
    from anharmonic_cut.truncations import DeepCUTOrderTruncation

    ref_sys = FlowEquationBuilder().build(
        model=QuarticOscillatorModel(omega=Fraction(1, 1)),
        generator=MKUGenerator(),
        truncation=DeepCUTOrderTruncation(max_order=4),
        symmetry=HermitianSymmetry(),
    )
    compiled_rhs = get_compiled_rhs(ref_sys)
    ed_solver = ExactDiagonalizationSolver()

    # 1. Exact MKU baseline reproduction metrics
    h0_abs_max, h0_rel_max = 0.0, 0.0
    rhs_abs_max, rhs_rel_max = 0.0, 0.0
    for g in (0.1, 0.5, 1.0):
        h0_t = sys_t.initial_coefficients(g=g, omega=1.0)
        h0_r = np.array(ref_sys.initial_values_float(g=g, omega=1.0), dtype=np.float64)
        diff_h0 = np.abs(h0_t.cpu().numpy() - h0_r)
        h0_abs_max = max(h0_abs_max, float(np.max(diff_h0)))
        h0_rel_max = max(h0_rel_max, float(np.max(diff_h0 / np.maximum(np.abs(h0_r), 1.0))))

        dh_t = evaluate_sparse_rhs_torch(sys_t, evaluate_mku_eta_sparse(sys_t, h0_t), h0_t).cpu().numpy()
        dh_r = compiled_rhs(h0_r)
        diff_rhs = np.abs(dh_t - dh_r)
        rhs_abs_max = max(rhs_abs_max, float(np.max(diff_rhs)))
        rhs_rel_max = max(rhs_rel_max, float(np.max(diff_rhs / np.maximum(np.abs(dh_r), 1.0))))

    h0_500 = sys_t.initial_coefficients(g=0.5, omega=1.0)
    _, traj_t = integrate_rk4_sparse_torch(sys_t, h0_500, dt=1e-3, n_steps=500, return_trajectory=True)
    ref_500 = RK4Integrator("python").integrate_at_coupling(
        ref_sys,
        g=0.5,
        omega=1.0,
        config=FlowConfig(
            l_start=0.0,
            l_max=0.5,
            step_size=1e-3,
            rod_convention=RODConvention.WEIGHTED,
            rod_tol=0.0,
            div_limit=1e6,
            record_history=True,
            record_stride=1,
            record_coefficients=True,
            record_order_resolved=False,
        ),
    )
    assert ref_500.coefficients_history is not None
    traj_diff = np.abs(traj_t.cpu().numpy() - ref_500.coefficients_history)
    eff_500 = EffectiveHamiltonian.from_flow_result(ref_sys, ref_500)
    e_t_500 = compute_diagonal_energies_sparse(sys_t, traj_t[-1], (0, 1, 2)).cpu().numpy()
    e_r_500 = np.array(eff_500.diagonal_energies((0, 1, 2)), dtype=np.float64)
    rod_w_diff = abs(float(compute_rod_weighted_sparse(sys_t, traj_t[-1]).cpu().item()) - ref_500.final_rod.rod_weighted)
    rod_r_diff = abs(float(compute_rod_rep_sparse(sys_t, traj_t[-1]).cpu().item()) - ref_500.final_rod.rod_rep)

    baseline_check = {
        "h0_max_abs": h0_abs_max,
        "h0_max_rel": h0_rel_max,
        "rhs_max_abs": rhs_abs_max,
        "rhs_max_rel": rhs_rel_max,
        "rk4_500_max_abs": float(np.max(traj_diff)),
        "rk4_500_max_rel": float(np.max(traj_diff / np.maximum(np.abs(ref_500.coefficients_history), 1.0))),
        "rod_w_500_abs": rod_w_diff,
        "rod_rep_500_abs": rod_r_diff,
        "energy_500_max_abs": float(np.max(np.abs(e_t_500 - e_r_500))),
    }
    print("=== 1. Exact MKU Baseline Reproduction (M=4, N=15, P=9, nnz=178) ===", flush=True)
    for k, v in baseline_check.items():
        print(f"  {k:22s}: {v:.3e}", flush=True)

    # 2. Bounded grouped-weight log-ROD optimization at g in {0.5, 1.0}
    experiments: dict[str, Any] = {}
    for g in (0.5, 1.0):
        print(f"\n=== 2. Grouped-Weight Log-ROD Pilot at g={g:.1f}, omega=1.0 ===", flush=True)
        t0 = time.perf_counter()
        h0 = sys_t.initial_coefficients(g=g, omega=1.0)
        gen = GroupedSoftmaxGenerator(sys_t)
        opt = torch.optim.Adam([gen.u], lr=0.08)

        init_loss_t, init_h_fin = compute_sparse_log_rod_loss(
            sys_t, h0, gen.term_alpha(), dt=5e-3, n_steps=200
        )
        init_loss = float(init_loss_t.detach().cpu().item())
        init_rod = float(compute_rod_weighted_sparse(sys_t, init_h_fin).detach().cpu().item())

        for step_idx in range(1, 41):
            prev_u = gen.u.detach().clone()
            opt.zero_grad()
            loss, h_fin = compute_sparse_log_rod_loss(
                sys_t, h0, gen.term_alpha(), dt=5e-3, n_steps=200
            )
            if not torch.isfinite(loss):
                with torch.no_grad():
                    gen.u.copy_(prev_u)
                print(f"  [STOP] non-finite loss at iter {step_idx}", flush=True)
                break
            loss.backward()
            opt.step()

        with torch.no_grad():
            fin_loss_t, fin_h_fin = compute_sparse_log_rod_loss(
                sys_t, h0, gen.term_alpha(), dt=5e-3, n_steps=200
            )
            fin_loss = float(fin_loss_t.cpu().item())
            fin_rod = float(compute_rod_weighted_sparse(sys_t, fin_h_fin).cpu().item())
            alpha_c = [float(x) for x in gen.group_alpha().cpu().tolist()]
            alpha_p = gen.term_alpha().detach()
        opt_time = time.perf_counter() - t0

        t_val0 = time.perf_counter()
        val_mku = _validate_sparse_long_time(sys_t, torch.ones(9, dtype=DEFAULT_DTYPE, device=device), g=g)
        val_opt = _validate_sparse_long_time(sys_t, alpha_p, g=g)
        val_time = time.perf_counter() - t_val0

        ed_res = ed_solver.solve_converged(omega=1.0, g=g, levels=(0, 1, 2), tol=1e-10)
        e_ed = np.array(ed_res.energies, dtype=np.float64)
        de_mku = np.abs(np.array(val_mku["final_energies"]) - e_ed)
        de_opt = np.abs(np.array(val_opt["final_energies"]) - e_ed)

        experiments[f"{g:.1f}"] = {
            "g": g,
            "omega": 1.0,
            "opt_time_s": opt_time,
            "val_time_s": val_time,
            "initial_loss": init_loss,
            "final_loss": fin_loss,
            "initial_rod_l1": init_rod,
            "optimized_rod_l1": fin_rod,
            "optimized_group_alpha": alpha_c,
            "optimized_term_alpha": [float(x) for x in alpha_p.cpu().tolist()],
            "term_weighted_mean_alpha": float(torch.mean(alpha_p).cpu().item()),
            "ed_n_fock": ed_res.n_fock,
            "ed_energies": [float(x) for x in e_ed],
            "validation_mku": {**val_mku, "abs_energy_errors_vs_ed": [float(x) for x in de_mku]},
            "validation_opt": {**val_opt, "abs_energy_errors_vs_ed": [float(x) for x in de_opt]},
        }

        print(f"  Opt ({opt_time:.1f}s): loss {init_loss:.4f} -> {fin_loss:.4f} | ROD(1) {init_rod:.3e} -> {fin_rod:.3e}", flush=True)
        print(f"  Group alpha_c (C=8, term-mean={float(torch.mean(alpha_p)):.15f}): {[round(x, 4) for x in alpha_c]}", flush=True)
        print(
            f"  Long-time MKU ({val_time/2:.1f}s): ROD(1,2,5,10)=({val_mku['rod_checkpoints']['1.0']:.3e}, {val_mku['rod_checkpoints']['2.0']:.3e}, "
            f"{val_mku['rod_checkpoints']['5.0']:.3e}, {val_mku['rod_checkpoints']['10.0']:.3e}) | l(1e-6)={val_mku['l_conv_1e6']}, l(1e-8)={val_mku['l_conv_1e8']}",
            flush=True,
        )
        print(
            f"  Long-time OPT ({val_time/2:.1f}s): diverged={val_opt['diverged']} | "
            f"ROD(1,2,5,10)=({val_opt['rod_checkpoints'].get('1.0', float('nan')):.3e}, "
            f"{val_opt['rod_checkpoints'].get('2.0', float('nan')):.3e}, "
            f"{val_opt['rod_checkpoints'].get('5.0', float('nan')):.3e}, "
            f"{val_opt['rod_checkpoints'].get('10.0', float('nan')):.3e}) | "
            f"l(1e-6)={val_opt['l_conv_1e6']}, l(1e-8)={val_opt['l_conv_1e8']}",
            flush=True,
        )
        print(f"  ED |dE(0,1,2)|: MKU={[f'{x:.3e}' for x in de_mku]} | OPT={[f'{x:.3e}' for x in de_opt]}", flush=True)

    _, peak_py_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    proc_mem = _read_proc_memory_mb()
    total_time = time.perf_counter() - t_total_start

    output = {
        "device": str(device),
        "dimensions": {"N": sys_t.num_operators, "P": sys_t.num_generators, "C": sys_t.num_groups, "nnz": sys_t.nnz},
        "baseline_reproduction": baseline_check,
        "experiments": experiments,
        "performance": {
            "total_time_s": total_time,
            "tracemalloc_peak_mb": peak_py_bytes / (1024.0 * 1024.0),
            **proc_mem,
        },
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"\nDone in {total_time:.1f}s | tracemalloc peak={peak_py_bytes/(1024*1024):.2f} MB | {proc_mem}", flush=True)
    print(f"Saved: {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
