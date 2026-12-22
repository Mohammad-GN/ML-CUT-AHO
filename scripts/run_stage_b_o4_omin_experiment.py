#!/usr/bin/env python3
"""Stage B Option 1: Band-preserving O_min-only grouping experiment on DeepCUTOrderTruncation(M=4).

1. Exhaustively checks all unordered commutator pairs (O_min(i) + O_min(j) <= 4)
   symbolically over Q under O_min-only weights (verifying [B1,A5]+[B2,A4] cancellation
   at O(g^2) and listing every out-of-basis pair at O(g^3) and O(g^4)).
2. Verifies perturbative-order consistency across multiple small g values
   g in {0.00125, 0.0025, 0.005, 0.01} with pairwise log-log slopes.
3. Runs bounded O_min-only log-ROD optimization (Adam, 40 steps, dt=5e-3, l_T=1.0)
   at g=0.5 (and g=1.0 only if g=0.5 is stable), followed by torch.no_grad()
   long-time validation to l=10.0 (dt=1e-3, 10,000 steps) and ED energy diagnostics.

Usage (from ML_CUT_AHO/):
    .venv/bin/python -u scripts/run_stage_b_o4_omin_experiment.py --device cpu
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
    build_omin_group_ids,
    compute_diagonal_energies_sparse,
    compute_per_group_residuals_sparse,
    compute_rod_weighted_sparse,
    compute_sparse_log_rod_loss,
    integrate_rk4_sparse_torch,
    rk4_step_sparse_torch,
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


def _validate_long_time(
    system: TorchSparseCUTSystem,
    term_alpha: torch.Tensor,
    omin_gids: torch.Tensor,
    *,
    g: float,
    omega: float = 1.0,
    dt: float = 1e-3,
    l_max: float = 10.0,
    div_limit: float = 1e2,
) -> dict[str, Any]:
    n_steps = int(round(l_max / dt))
    checkpoints = (0.0, 0.5, 1.0, 2.0, 5.0, 10.0)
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
        rod_ckpts["0.0"] = float(compute_rod_weighted_sparse(system, y).cpu().item())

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
                grp_l1 = [
                    float(x)
                    for x in compute_per_group_residuals_sparse(
                        system, y, group_ids=omin_gids, num_groups=4
                    ).cpu().tolist()
                ]
            if step in ckpt_steps:
                rod_ckpts[str(ckpt_steps[step])] = rod_val

        grp_fin = [
            float(x)
            for x in compute_per_group_residuals_sparse(
                system, y, group_ids=omin_gids, num_groups=4
            ).cpu().tolist()
        ]
        e_fin = [
            float(x) for x in compute_diagonal_energies_sparse(system, y, (0, 1, 2)).cpu().tolist()
        ]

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
    parser = argparse.ArgumentParser(description="Run Stage B Option 1 O_min-only experiment on M=4.")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=PROJECT_ROOT / "docs" / "stage_b_o4_omin_results.json",
    )
    args = parser.parse_args()

    tracemalloc.start()
    t_total = time.perf_counter()

    device = resolve_device(args.device)
    sys_t = TorchSparseCUTSystem.from_directory(
        PROJECT_ROOT / "data" / "reference" / "deepcut_o4", device=device
    )
    omin_gids, omin_orders = build_omin_group_ids(sys_t)

    ensure_reference_importable()
    from anharmonic_cut.algebra import CommutatorEngine, HermitianSymmetry
    from anharmonic_cut.flow import FlowEquationBuilder
    from anharmonic_cut.generators import MKUGenerator
    from anharmonic_cut.model import QuarticOscillatorModel
    from anharmonic_cut.spectrum.ed import ExactDiagonalizationSolver
    from anharmonic_cut.truncations import DeepCUTOrderTruncation

    ed_solver = ExactDiagonalizationSolver()

    # 1. Exhaustive symbolic out-of-band commutator check under O_min-only weights
    sym = HermitianSymmetry()
    ce = CommutatorEngine()
    ref_sys = FlowEquationBuilder().build(
        QuarticOscillatorModel(Fraction(1, 1)), MKUGenerator(), DeepCUTOrderTruncation(4), sym
    )
    basis_set = {op.monomial for op in ref_sys.basis}
    inflated_a = [sym.inflate(op.monomial) for op in ref_sys.basis]
    inflated_b = [
        sym.inflate_anti_hermitian(op.monomial) if op.in_generator else None
        for op in ref_sys.basis
    ]
    primes = {1: Fraction(7), 2: Fraction(11), 3: Fraction(13), 4: Fraction(17)}
    out_of_basis = []
    for i, op_i in enumerate(ref_sys.basis):
        for j in range(i, ref_sys.num_operators):
            op_j = ref_sys.basis[j]
            po = op_i.min_order + op_j.min_order
            if po > 4:
                continue
            net = None
            if op_i.in_generator:
                net = primes[op_i.min_order] * ce.commutator(inflated_b[i], inflated_a[j])
            if i != j and op_j.in_generator:
                t2 = primes[op_j.min_order] * ce.commutator(inflated_b[j], inflated_a[i])
                net = t2 if net is None else (net + t2)
            if net is None or net.is_zero:
                continue
            folded = sym.fold_expression(net)
            outside = {str(m): {"band": m.band, "degree": m.degree, "coeff_at_prime_weights": str(c)} for m, c in folded.items() if m not in basis_set}
            if outside:
                out_of_basis.append({"pair_order": po, "i": i, "j": j, "O_i": op_i.min_order, "O_j": op_j.min_order, "outside_terms": outside})

    print(f"=== 1. Symbolic Out-of-Band Audit (O_min-only) ===", flush=True)
    print(f"  Out-of-basis pairs at O(g^2): {sum(1 for x in out_of_basis if x['pair_order'] <= 2)}", flush=True)
    print(f"  Out-of-basis pairs at O(g^3): {sum(1 for x in out_of_basis if x['pair_order'] == 3)}", flush=True)
    print(f"  Out-of-basis pairs at O(g^4): {sum(1 for x in out_of_basis if x['pair_order'] == 4)}", flush=True)

    # 2. Multi-point weak-coupling perturbative-order consistency check
    test_gen = GroupedSoftmaxGenerator(sys_t, group_ids=omin_gids, initial_u=[0.25, -0.15, 0.10])
    test_alpha_p = test_gen.term_alpha().detach()
    mku_alpha_p = torch.ones(9, dtype=DEFAULT_DTYPE, device=device)
    g_small = [0.00125, 0.0025, 0.005, 0.01]
    pert_rows = []
    with torch.no_grad():
        for g in g_small:
            h0 = sys_t.initial_coefficients(g=g, omega=1.0)
            _, hm = integrate_rk4_sparse_torch(
                sys_t, h0, dt=2e-3, n_steps=5000,
                generator_fn=lambda y, l: mku_alpha_p * y.index_select(-1, sys_t.off_diagonal_indices),
            )
            _, hg = integrate_rk4_sparse_torch(
                sys_t, h0, dt=2e-3, n_steps=5000,
                generator_fn=lambda y, l: test_alpha_p * y.index_select(-1, sys_t.off_diagonal_indices),
            )
            em = compute_diagonal_energies_sparse(sys_t, hm, (0, 1, 2)).cpu().numpy()
            eg = compute_diagonal_energies_sparse(sys_t, hg, (0, 1, 2)).cpu().numpy()
            pert_rows.append({
                "g": g,
                "rod_mku": float(compute_rod_weighted_sparse(sys_t, hm).cpu().item()),
                "rod_grp": float(compute_rod_weighted_sparse(sys_t, hg).cpu().item()),
                "abs_diff_E": [float(x) for x in np.abs(eg - em)],
            })

    slopes = []
    for idx in range(len(pert_rows) - 1):
        r0, r1 = pert_rows[idx], pert_rows[idx + 1]
        log_dg = math.log(r1["g"] / r0["g"])
        slopes.append({
            "g_range": [r0["g"], r1["g"]],
            "slopes_E0_E1_E2": [
                math.log(r1["abs_diff_E"][k] / r0["abs_diff_E"][k]) / log_dg for k in range(3)
            ],
        })
    print("\n=== 2. Perturbative-Order Consistency Slopes (O_min-only vs MKU) ===", flush=True)
    for sl in slopes:
        print(f"  g={sl['g_range']}: slopes(E0,E1,E2) = {[round(x, 3) for x in sl['slopes_E0_E1_E2']]}", flush=True)

    # 3. Bounded O_min-only optimization at g=0.5 (and g=1.0 only if g=0.5 is stable)
    experiments: dict[str, Any] = {}
    for g in (0.5, 1.0):
        if g == 1.0 and experiments["0.5"]["validation_opt"]["diverged"]:
            print("\nSkipping g=1.0 because g=0.5 diverged.", flush=True)
            break

        print(f"\n=== 3. O_min-Only 4-Group Log-ROD Optimization at g={g:.1f}, omega=1.0 ===", flush=True)
        t0 = time.perf_counter()
        h0 = sys_t.initial_coefficients(g=g, omega=1.0)
        gen = GroupedSoftmaxGenerator(sys_t, group_ids=omin_gids)
        opt = torch.optim.Adam([gen.u], lr=0.08)

        init_loss_t, init_h = compute_sparse_log_rod_loss(
            sys_t, h0, gen.term_alpha(), dt=5e-3, n_steps=200
        )
        init_loss = float(init_loss_t.detach().cpu().item())
        init_rod = float(compute_rod_weighted_sparse(sys_t, init_h).detach().cpu().item())

        opt_stopped_nonfinite = False
        for it in range(1, 41):
            prev_u = gen.u.detach().clone()
            opt.zero_grad()
            loss, _ = compute_sparse_log_rod_loss(
                sys_t, h0, gen.term_alpha(), dt=5e-3, n_steps=200
            )
            if not torch.isfinite(loss):
                with torch.no_grad():
                    gen.u.copy_(prev_u)
                opt_stopped_nonfinite = True
                print(f"  [STOP] non-finite loss at iter {it}; restored previous u", flush=True)
                break
            loss.backward()
            opt.step()

        with torch.no_grad():
            fin_loss_t, fin_h = compute_sparse_log_rod_loss(
                sys_t, h0, gen.term_alpha(), dt=5e-3, n_steps=200
            )
            fin_loss = float(fin_loss_t.cpu().item())
            fin_rod = float(compute_rod_weighted_sparse(sys_t, fin_h).cpu().item())
            alpha_c = [float(x) for x in gen.group_alpha().cpu().tolist()]
            alpha_p = gen.term_alpha().detach()
        opt_time = time.perf_counter() - t0

        t_v = time.perf_counter()
        val_mku = _validate_long_time(sys_t, mku_alpha_p, omin_gids, g=g)
        val_opt = _validate_long_time(sys_t, alpha_p, omin_gids, g=g)
        val_time = time.perf_counter() - t_v

        ed_res = ed_solver.solve_converged(omega=1.0, g=g, levels=(0, 1, 2), tol=1e-10)
        e_ed = np.array(ed_res.energies, dtype=np.float64)
        de_mku = np.abs(np.array(val_mku["final_energies"]) - e_ed)
        de_opt = np.abs(np.array(val_opt["final_energies"]) - e_ed)

        experiments[f"{g:.1f}"] = {
            "g": g,
            "omega": 1.0,
            "opt_time_s": opt_time,
            "val_time_s": val_time,
            "opt_stopped_nonfinite": opt_stopped_nonfinite,
            "initial_loss": init_loss,
            "final_loss": fin_loss,
            "initial_rod_l1": init_rod,
            "optimized_rod_l1": fin_rod,
            "optimized_group_alpha_O1_to_O4": alpha_c,
            "optimized_term_alpha": [float(x) for x in alpha_p.cpu().tolist()],
            "term_weighted_mean_alpha": float(torch.mean(alpha_p).cpu().item()),
            "ed_n_fock": ed_res.n_fock,
            "ed_energies": [float(x) for x in e_ed],
            "validation_mku": {**val_mku, "abs_energy_errors_vs_ed": [float(x) for x in de_mku]},
            "validation_opt": {**val_opt, "abs_energy_errors_vs_ed": [float(x) for x in de_opt]},
        }

        print(f"  Opt ({opt_time:.1f}s): loss {init_loss:.4f} -> {fin_loss:.4f} | ROD(1) {init_rod:.3e} -> {fin_rod:.3e}", flush=True)
        print(f"  Group alpha (O1..O4, term-mean={float(torch.mean(alpha_p)):.15f}): {[round(x, 4) for x in alpha_c]}", flush=True)
        print(
            f"  MKU ({val_time/2:.1f}s): ROD(1,2,5,10)=({val_mku['rod_checkpoints']['1.0']:.3e}, {val_mku['rod_checkpoints']['2.0']:.3e}, "
            f"{val_mku['rod_checkpoints']['5.0']:.3e}, {val_mku['rod_checkpoints']['10.0']:.3e}) | l(1e-6)={val_mku['l_conv_1e6']}, l(1e-8)={val_mku['l_conv_1e8']}",
            flush=True,
        )
        print(
            f"  OPT ({val_time/2:.1f}s): diverged={val_opt['diverged']} | ROD(1,2,5,10)=({val_opt['rod_checkpoints'].get('1.0', float('nan')):.3e}, "
            f"{val_opt['rod_checkpoints'].get('2.0', float('nan')):.3e}, {val_opt['rod_checkpoints'].get('5.0', float('nan')):.3e}, "
            f"{val_opt['rod_checkpoints'].get('10.0', float('nan')):.3e}) | l(1e-6)={val_opt['l_conv_1e6']}, l(1e-8)={val_opt['l_conv_1e8']}",
            flush=True,
        )
        print(f"  Per-group res at l=1.0 : MKU={[f'{x:.2e}' for x in val_mku['per_group_res_at_l1']]} | OPT={[f'{x:.2e}' for x in val_opt['per_group_res_at_l1']]}", flush=True)
        print(f"  ED |dE(0,1,2)|: MKU={[f'{x:.3e}' for x in de_mku]} | OPT={[f'{x:.3e}' for x in de_opt]}", flush=True)

    _, peak_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    proc_mem = _read_proc_memory_mb()
    total_s = time.perf_counter() - t_total

    result = {
        "device": str(device),
        "grouping": "O_min_only",
        "orders": list(omin_orders),
        "group_sizes": [3, 2, 2, 2],
        "symbolic_out_of_basis_pairs": out_of_basis,
        "perturbative_order_check": {
            "test_group_alpha": [float(x) for x in test_gen.group_alpha().detach().cpu().tolist()],
            "rows": pert_rows,
            "pairwise_slopes": slopes,
        },
        "experiments": experiments,
        "performance": {
            "total_time_s": total_s,
            "tracemalloc_peak_mb": peak_py / (1024.0 * 1024.0),
            **proc_mem,
        },
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"\nDone in {total_s:.1f}s | tracemalloc peak={peak_py/(1024*1024):.2f} MB | {proc_mem}", flush=True)
    print(f"Saved: {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
