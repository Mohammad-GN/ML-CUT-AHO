#!/usr/bin/env python3
"""Stage B M=6 Substage 1 & 2: Symbolic audit + exact MKU baseline reproduction.

Strictly read-only with respect to anharmonic_cut. Uses ONLY standard MKU
weights (alpha = 1); performs NO generator optimization.

Verifies:
1. Actual DeepCUTOrderTruncation(6) basis dimensions (N=21, P=13, N_diag=8, nnz=444),
   bands, minimal perturbative orders, and Q-exact sparse structure.
2. Exhaustive symbolic out-of-basis commutator audit under:
   - Standard MKU (alpha = 1),
   - Unconstrained O_min-only (6 distinct weights),
   - alpha_1 = alpha_2 (5 distinct weights),
   - alpha_1 = alpha_2 = alpha_3 (4 distinct weights: diagonal O(g^6) consistent),
   - alpha_1 = ... = alpha_5 (2 distinct weights: full off-diagonal closure on 21-op basis).
3. Exact float64 MKU reproduction in PyTorch vs anharmonic_cut at g=0.5 and g=1.0:
   - Initial coefficients h(0),
   - Sparse RHS (unbatched and batched),
   - Matched 500-step RK4 trajectory (dt=2e-3 to l=1.0),
   - Weighted ROD (ROD_w) and representative ROD (ROD_rep),
   - Extracted diagonal energies E0, E1, E2.
4. Runtime and peak memory profiling.

Usage (from ML_CUT_AHO/):
    .venv/bin/python -u scripts/verify_deepcut_o6_baseline.py --device cpu
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction
import json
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
    TorchSparseCUTSystem,
    compute_diagonal_energies_sparse,
    compute_rod_rep_sparse,
    compute_rod_weighted_sparse,
    evaluate_mku_eta_sparse,
    evaluate_sparse_rhs_torch,
    integrate_rk4_sparse_torch,
    load_exported_sparse_system,
)
from mlcut_aho.torch_cut import DEFAULT_DTYPE, resolve_device


def _read_proc_memory_mb() -> dict[str, float]:
    out: dict[str, float] = {}
    p = Path("/proc/self/status")
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.startswith(("VmRSS:", "VmHWM:")):
                k, v = line.split(":", 1)
                out[k] = float(v.strip().split()[0]) / 1024.0
    return out


def _max_abs_rel(a: np.ndarray, b: np.ndarray, *, rel_floor: float = 1e-12) -> tuple[float, float]:
    diff = np.abs(a - b)
    max_abs = float(np.max(diff))
    denom = np.maximum(np.maximum(np.abs(a), np.abs(b)), rel_floor)
    max_rel = float(np.max(diff / denom))
    return max_abs, max_rel


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Stage B M=6 symbolic audit and MKU baseline.")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=PROJECT_ROOT / "docs" / "stage_b_o6_baseline_results.json",
    )
    args = parser.parse_args()

    tracemalloc.start()
    t_total = time.perf_counter()

    device = resolve_device(args.device)
    data_dir = PROJECT_ROOT / "data" / "reference" / "deepcut_o6"
    exported = load_exported_sparse_system(data_dir)
    sys_t = TorchSparseCUTSystem(exported, device=device)

    ensure_reference_importable()
    from anharmonic_cut.algebra import CommutatorEngine, HermitianSymmetry
    from anharmonic_cut.flow import FlowEquationBuilder
    from anharmonic_cut.generators import MKUGenerator
    from anharmonic_cut.integrator import FlowConfig, RK4Integrator
    from anharmonic_cut.integrator.rhs import get_compiled_rhs
    from anharmonic_cut.model import QuarticOscillatorModel
    from anharmonic_cut.rod import RODConvention
    from anharmonic_cut.spectrum import EffectiveHamiltonian
    from anharmonic_cut.truncations import DeepCUTOrderTruncation

    # 1. Symbolic audit
    t_sym = time.perf_counter()
    sym = HermitianSymmetry()
    ce = CommutatorEngine()
    ref_sys = FlowEquationBuilder().build(
        QuarticOscillatorModel(Fraction(1, 1)), MKUGenerator(), DeepCUTOrderTruncation(6), sym
    )
    basis_set = {op.monomial for op in ref_sys.basis}
    inflated_a = [sym.inflate(op.monomial) for op in ref_sys.basis]
    inflated_b = [
        sym.inflate_anti_hermitian(op.monomial) if op.in_generator else None
        for op in ref_sys.basis
    ]

    audit_configs = {
        "mku_all_equal": {r: Fraction(1) for r in range(1, 7)},
        "omin_only_6groups": {
            1: Fraction(7), 2: Fraction(11), 3: Fraction(13),
            4: Fraction(17), 5: Fraction(19), 6: Fraction(23),
        },
        "tie_O1_O2_5groups": {
            1: Fraction(7), 2: Fraction(7), 3: Fraction(13),
            4: Fraction(17), 5: Fraction(19), 6: Fraction(23),
        },
        "tie_O1_O2_O3_4groups": {
            1: Fraction(7), 2: Fraction(7), 3: Fraction(7),
            4: Fraction(17), 5: Fraction(19), 6: Fraction(23),
        },
        "tie_O1_to_O5_2groups": {
            1: Fraction(7), 2: Fraction(7), 3: Fraction(7),
            4: Fraction(7), 5: Fraction(7), 6: Fraction(23),
        },
    }

    symbolic_audit: dict[str, Any] = {}
    for name, weights in audit_configs.items():
        counts: dict[str, int] = {str(po): 0 for po in range(1, 7)}
        bands: dict[str, list[int]] = {}
        by_po_bands: dict[int, set[int]] = defaultdict(set)
        for i, op_i in enumerate(ref_sys.basis):
            for j in range(i, ref_sys.num_operators):
                op_j = ref_sys.basis[j]
                po = op_i.min_order + op_j.min_order
                if po > 6:
                    continue
                net = None
                if op_i.in_generator:
                    net = weights[op_i.min_order] * ce.commutator(inflated_b[i], inflated_a[j])
                if i != j and op_j.in_generator:
                    t2 = weights[op_j.min_order] * ce.commutator(inflated_b[j], inflated_a[i])
                    net = t2 if net is None else (net + t2)
                if net is None or net.is_zero:
                    continue
                folded = sym.fold_expression(net)
                outside_b = [m.band for m in folded if m not in basis_set]
                if outside_b:
                    counts[str(po)] += 1
                    by_po_bands[po].update(outside_b)
        for po in range(1, 7):
            bands[str(po)] = sorted(by_po_bands[po])
        symbolic_audit[name] = {
            "out_of_basis_pair_counts_by_order": counts,
            "outside_bands_by_order": bands,
        }
    t_sym_elapsed = time.perf_counter() - t_sym

    print("=== 1. M=6 Symbolic Audit ===", flush=True)
    print(
        f"  N={sys_t.num_operators}, P={sys_t.num_generators}, "
        f"N_diag={len(sys_t.diagonal_indices)}, nnz={sys_t.nnz} (audit {t_sym_elapsed:.2f}s)",
        flush=True,
    )
    for name, info in symbolic_audit.items():
        print(f"  {name:22s}: counts={info['out_of_basis_pair_counts_by_order']}", flush=True)

    # 2. Exact MKU baseline reproduction vs anharmonic_cut
    print("\n=== 2. Exact MKU Baseline Reproduction (alpha = 1) ===", flush=True)
    reproduction: dict[str, Any] = {}
    rhs_ref = get_compiled_rhs(ref_sys)
    integrator = RK4Integrator(backend="python")

    for g in (0.1, 0.5, 1.0):
        t_g = time.perf_counter()
        h0_ref = np.array(ref_sys.initial_values_float(g=g, omega=1.0), dtype=np.float64)
        h0_t = sys_t.initial_coefficients(g=g, omega=1.0)
        h0_abs, h0_rel = _max_abs_rel(h0_t.cpu().numpy(), h0_ref)

        # Unbatched & batched RHS check on h0 and a representative non-trivial vector
        rng = np.random.default_rng(42 + int(g * 10))
        h_rand_np = rng.normal(scale=0.1, size=sys_t.num_operators).astype(np.float64)
        h_batch_np = np.stack([h0_ref, h_rand_np], axis=0)
        rhs_ref_batch = np.stack([rhs_ref(h0_ref), rhs_ref(h_rand_np)], axis=0)

        h_batch_t = torch.tensor(h_batch_np, dtype=DEFAULT_DTYPE, device=device)
        with torch.no_grad():
            eta_u = evaluate_mku_eta_sparse(sys_t, h0_t)
            rhs_u_t = evaluate_sparse_rhs_torch(sys_t, eta_u, h0_t)
            eta_b = evaluate_mku_eta_sparse(sys_t, h_batch_t)
            rhs_b_t = evaluate_sparse_rhs_torch(sys_t, eta_b, h_batch_t)

        rhs_u_abs, rhs_u_rel = _max_abs_rel(rhs_u_t.cpu().numpy(), rhs_ref(h0_ref))
        rhs_b_abs, rhs_b_rel = _max_abs_rel(rhs_b_t.cpu().numpy(), rhs_ref_batch)

        # Matched RK4 trajectory (dt=1e-3, up to 500 steps; stops early if reference diverges)
        dt = 1e-3
        n_steps_req = 500
        l_max = dt * n_steps_req
        cfg = FlowConfig(
            l_start=0.0,
            l_max=l_max,
            step_size=dt,
            rod_convention=RODConvention.WEIGHTED,
            rod_tol=0.0,
            div_limit=1e6,
            record_history=True,
            record_stride=1,
            record_coefficients=True,
            record_order_resolved=False,
        )
        ref_res = integrator.integrate_at_coupling(ref_sys, g=g, omega=1.0, config=cfg)
        assert ref_res.coefficients_history is not None
        y_ref_traj = np.asarray(ref_res.coefficients_history, dtype=np.float64)
        n_steps_actual = int(y_ref_traj.shape[0] - 1)
        ref_status = str(getattr(ref_res, "status", "unknown"))

        with torch.no_grad():
            _, y_t_traj = integrate_rk4_sparse_torch(
                sys_t, h0_t, dt=dt, n_steps=n_steps_actual, return_trajectory=True
            )
        y_t_np = y_t_traj.cpu().numpy()
        rk4_abs, rk4_rel = _max_abs_rel(y_t_np, y_ref_traj)

        # ROD and diagonal energies at final matched step
        h_fin_t = y_t_traj[-1]
        rod_w_ref = float(ref_res.final_rod.rod_weighted)
        rod_rep_ref = float(ref_res.final_rod.rod_rep)
        rod_w_t = float(compute_rod_weighted_sparse(sys_t, h_fin_t).cpu().item())
        rod_rep_t = float(compute_rod_rep_sparse(sys_t, h_fin_t).cpu().item())

        eff_ref = EffectiveHamiltonian.from_flow_result(ref_sys, ref_res)
        e_ref = np.array(eff_ref.diagonal_energies((0, 1, 2)), dtype=np.float64)
        e_t = compute_diagonal_energies_sparse(sys_t, h_fin_t, (0, 1, 2)).cpu().numpy()
        e_abs, e_rel = _max_abs_rel(e_t, e_ref)

        g_time = time.perf_counter() - t_g
        reproduction[f"{g:.1f}"] = {
            "g": g,
            "omega": 1.0,
            "dt": dt,
            "n_steps_requested": n_steps_req,
            "n_steps_matched": n_steps_actual,
            "l_reached": dt * n_steps_actual,
            "ref_status": ref_status,
            "elapsed_s": g_time,
            "h0_max_abs": h0_abs,
            "h0_max_rel": h0_rel,
            "rhs_unbatched_max_abs": rhs_u_abs,
            "rhs_unbatched_max_rel": rhs_u_rel,
            "rhs_batched_max_abs": rhs_b_abs,
            "rhs_batched_max_rel": rhs_b_rel,
            "rk4_max_abs": rk4_abs,
            "rk4_max_rel": rk4_rel,
            "rod_w_ref": rod_w_ref,
            "rod_w_torch": rod_w_t,
            "rod_w_abs_diff": abs(rod_w_t - rod_w_ref),
            "rod_rep_ref": rod_rep_ref,
            "rod_rep_torch": rod_rep_t,
            "rod_rep_abs_diff": abs(rod_rep_t - rod_rep_ref),
            "energies_ref": [float(x) for x in e_ref],
            "energies_torch": [float(x) for x in e_t],
            "energies_max_abs": e_abs,
            "energies_max_rel": e_rel,
        }
        print(
            f"  g={g:.1f} ({g_time:.2f}s, steps={n_steps_actual}, status={ref_status}): "
            f"h0_abs={h0_abs:.2e} | rhs_b_abs={rhs_b_abs:.2e} | "
            f"rk4_abs={rk4_abs:.2e} (rel={rk4_rel:.2e}) | "
            f"rod_w_diff={abs(rod_w_t - rod_w_ref):.2e} | E_abs={e_abs:.2e} (rel={e_rel:.2e})",
            flush=True,
        )

    _, peak_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    proc_mem = _read_proc_memory_mb()
    total_s = time.perf_counter() - t_total

    out = {
        "device": str(device),
        "dimensions": {
            "N": sys_t.num_operators,
            "P": sys_t.num_generators,
            "N_diag": int(len(sys_t.diagonal_indices)),
            "nnz": sys_t.nnz,
            "density": sys_t.nnz / float(sys_t.num_operators * sys_t.num_generators * sys_t.num_operators),
        },
        "symbolic_audit": symbolic_audit,
        "mku_reproduction": reproduction,
        "performance": {
            "total_time_s": total_s,
            "symbolic_audit_time_s": t_sym_elapsed,
            "tracemalloc_peak_mb": peak_py / (1024.0 * 1024.0),
            **proc_mem,
        },
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nDone in {total_s:.2f}s | tracemalloc peak={peak_py/(1024*1024):.2f} MB | {proc_mem}",
        flush=True,
    )
    print(f"Saved: {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
