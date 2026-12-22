#!/usr/bin/env python3
"""Stage B M=6 bounded optimization & divergence study.

Uses ONLY the constrained 4-group diagonal-order-preserving parameterization:
    Group 0: O_min in {1, 2, 3} (7 terms, alpha_1 == alpha_2 == alpha_3)
    Group 1: O_min == 4         (2 terms)
    Group 2: O_min == 5         (2 terms)
    Group 3: O_min == 6         (2 terms)

Preserves all M=4 implementations/results and existing M=6 baseline results.

Stages:
1. Perturbative consistency verification (symbolic check + multi-point small-g
   log-log slopes for |E_n(alpha_4grp) - E_n(MKU)| approaching O(g^7)).
2. First M=6 optimization at g=0.5, omega=1.0:
   - Multi-horizon log-ROD at ell in {1, 2, 5}, lambda_grp = 0.0,
   - Cosine-decayed Adam (0.06 -> 0.005, 30 iters) + 4-step L-BFGS strong-Wolfe polish,
   - Long-time validation to ell=10.0 at dt=1e-3 and step-size halving dt=5e-4,
   - Independent ED validation for E0, E1, E2 (never used in loss).
3. MKU divergence diagnostic at g=1.0 under step-size halving:
   - dt in {2e-3, 1e-3, 5e-4, 2.5e-4}, comparing divergence location and coefficient
     growth at fixed ell checkpoints to separate RK4 instability from ODE singularity.
4. Conditional bounded exploratory optimization at g=1.0 (only if g=0.5 succeeds
   and MKU divergence at g=1.0 is persistent under step-size halving):
   - Safe pre-divergence horizons ell in {0.05, 0.10, 0.15}, dt_opt=2e-3,
   - Tested from both MKU init (u=0) and warm-start from g=0.5 optimum,
   - Long-time stability test past the MKU divergence point (up to ell=5.0).

Usage (from ML_CUT_AHO/):
    .venv/bin/python -u scripts/run_stage_b_o6_experiment.py --device cpu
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
from typing import Any, Sequence

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mlcut_aho.bridge import ensure_reference_importable
from mlcut_aho.sparse_cut import (
    GroupedSoftmaxGenerator,
    TorchSparseCUTSystem,
    build_diagonal_order_preserving_group_ids,
    compute_diagonal_energies_sparse,
    compute_per_group_residuals_sparse,
    compute_rod_weighted_sparse,
    compute_sparse_multihorizon_loss,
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


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _validate_long_time(
    system: TorchSparseCUTSystem,
    term_alpha: torch.Tensor,
    gids: torch.Tensor,
    *,
    g: float,
    omega: float = 1.0,
    dt: float = 1e-3,
    l_max: float = 10.0,
    div_limit: float = 1e2,
    checkpoints: tuple[float, ...] = (0.0, 1.0, 2.0, 5.0, 10.0),
    grp_ckpts_ell: tuple[float, ...] = (1.0, 2.0, 5.0, 10.0),
) -> dict[str, Any]:
    n_steps = int(round(l_max / dt))
    ckpt_steps = {int(round(ell / dt)): float(ell) for ell in checkpoints}
    grp_steps = {int(round(ell / dt)): float(ell) for ell in grp_ckpts_ell}

    def gen(y: torch.Tensor, ell: torch.Tensor) -> torch.Tensor:
        del ell
        return term_alpha * y.index_select(-1, system.off_diagonal_indices)

    rod_ckpts: dict[str, float] = {}
    per_group_ckpts: dict[str, list[float]] = {}
    l_conv_1e6: float | None = None
    l_conv_1e8: float | None = None
    l_div: float | None = None
    finite = True
    diverged = False

    with torch.no_grad():
        y = system.initial_coefficients(g=g, omega=omega)
        dt_t = torch.tensor(float(dt), dtype=DEFAULT_DTYPE, device=system.device)
        rod_ckpts["0.0"] = float(compute_rod_weighted_sparse(system, y).cpu().item())

        for step in range(1, n_steps + 1):
            y = rk4_step_sparse_torch(system, y, (step - 1) * dt, dt_t, generator_fn=gen)
            cur_ell = step * dt
            if not bool(torch.all(torch.isfinite(y)).cpu().item()):
                finite = False
                diverged = True
                l_div = cur_ell
                break
            rod_val = float(compute_rod_weighted_sparse(system, y).cpu().item())
            if (not math.isfinite(rod_val)) or rod_val > div_limit:
                diverged = True
                l_div = cur_ell
                break
            if l_conv_1e6 is None and rod_val < 1e-6:
                l_conv_1e6 = cur_ell
            if l_conv_1e8 is None and rod_val < 1e-8:
                l_conv_1e8 = cur_ell
            if step in ckpt_steps:
                rod_ckpts[str(ckpt_steps[step])] = rod_val
            if step in grp_steps:
                per_group_ckpts[str(grp_steps[step])] = [
                    float(x)
                    for x in compute_per_group_residuals_sparse(
                        system, y, group_ids=gids, num_groups=4
                    ).cpu().tolist()
                ]

        e_fin = [
            float(x) for x in compute_diagonal_energies_sparse(system, y, (0, 1, 2)).cpu().tolist()
        ]

    return {
        "dt": dt,
        "l_max": l_max,
        "finite": finite,
        "diverged": diverged,
        "l_div": l_div,
        "rod_checkpoints": rod_ckpts,
        "per_group_checkpoints": per_group_ckpts,
        "l_conv_1e6": l_conv_1e6,
        "l_conv_1e8": l_conv_1e8,
        "final_energies": e_fin,
    }


def _optimize_cosine_plus_lbfgs(
    system: TorchSparseCUTSystem,
    gids: torch.Tensor,
    *,
    g: float,
    horizons: tuple[float, ...],
    lambda_group: float = 0.0,
    initial_u: Sequence[float] | None = None,
    opt_dt: float = 1e-2,
    adam_iters: int = 30,
    lr_init: float = 0.06,
    lr_min: float = 0.005,
    lbfgs_steps: int = 4,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    h0 = system.initial_coefficients(g=g, omega=1.0)
    gen = GroupedSoftmaxGenerator(system, group_ids=gids, initial_u=initial_u)
    init_alpha = [float(x) for x in gen.group_alpha().detach().cpu().tolist()]

    opt = torch.optim.Adam([gen.u], lr=lr_init)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=adam_iters, eta_min=lr_min)

    with torch.no_grad():
        init_loss_t, _ = compute_sparse_multihorizon_loss(
            system, h0, gen.term_alpha(),
            group_ids=gids, num_groups=4, horizons=horizons,
            lambda_group=lambda_group, dt=opt_dt,
        )
        init_loss = float(init_loss_t.cpu().item())

    best_loss = init_loss
    best_u = gen.u.detach().clone()
    adam_history: list[float] = [init_loss]
    stopped_nonfinite = False

    for _ in range(1, adam_iters + 1):
        prev_u = gen.u.detach().clone()
        opt.zero_grad()
        loss, _ = compute_sparse_multihorizon_loss(
            system, h0, gen.term_alpha(),
            group_ids=gids, num_groups=4, horizons=horizons,
            lambda_group=lambda_group, dt=opt_dt,
        )
        if not torch.isfinite(loss):
            with torch.no_grad():
                gen.u.copy_(prev_u)
            stopped_nonfinite = True
            break
        lv = float(loss.detach().cpu().item())
        adam_history.append(lv)
        if lv < best_loss:
            best_loss = lv
            best_u = gen.u.detach().clone()
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        gen.u.copy_(best_u)
    adam_best_loss = best_loss
    adam_last_5_range = float(max(adam_history[-5:]) - min(adam_history[-5:]))

    lbfgs_history: list[float] = [adam_best_loss]
    if lbfgs_steps > 0 and not stopped_nonfinite:
        lbfgs = torch.optim.LBFGS(
            [gen.u],
            lr=1.0,
            max_iter=lbfgs_steps,
            max_eval=lbfgs_steps * 2,
            history_size=10,
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            lbfgs.zero_grad()
            loss_c, _ = compute_sparse_multihorizon_loss(
                system, h0, gen.term_alpha(),
                group_ids=gids, num_groups=4, horizons=horizons,
                lambda_group=lambda_group, dt=opt_dt,
            )
            if torch.isfinite(loss_c):
                loss_c.backward()
            return loss_c

        prev_u_lb = gen.u.detach().clone()
        try:
            lbfgs.step(closure)
        except Exception:
            with torch.no_grad():
                gen.u.copy_(prev_u_lb)

        with torch.no_grad():
            lb_loss_t, _ = compute_sparse_multihorizon_loss(
                system, h0, gen.term_alpha(),
                group_ids=gids, num_groups=4, horizons=horizons,
                lambda_group=lambda_group, dt=opt_dt,
            )
            lb_loss = float(lb_loss_t.cpu().item())
            if math.isfinite(lb_loss) and lb_loss < best_loss:
                best_loss = lb_loss
                best_u = gen.u.detach().clone()
                lbfgs_history.append(lb_loss)
            else:
                gen.u.copy_(best_u)
                lbfgs_history.append(best_loss)

    with torch.no_grad():
        gen.u.copy_(best_u)
        alpha_c = [float(x) for x in gen.group_alpha().cpu().tolist()]
        alpha_p = gen.term_alpha().detach()
        u_fin = [float(x) for x in gen.u.cpu().tolist()]
    opt_time = time.perf_counter() - t0

    return {
        "opt_time_s": opt_time,
        "initial_u": [0.0, 0.0, 0.0] if initial_u is None else [float(x) for x in initial_u],
        "initial_group_alpha": init_alpha,
        "final_u": u_fin,
        "optimized_group_alpha": alpha_c,
        "optimized_term_alpha": [float(x) for x in alpha_p.cpu().tolist()],
        "term_weighted_mean_alpha": float(torch.mean(alpha_p).cpu().item()),
        "initial_loss": init_loss,
        "adam_best_loss": adam_best_loss,
        "final_loss": best_loss,
        "adam_last_5_loss_range": adam_last_5_range,
        "adam_loss_history": adam_history,
        "lbfgs_loss_history": lbfgs_history,
        "stopped_nonfinite": stopped_nonfinite,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage B M=6 4-group experiment.")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=PROJECT_ROOT / "docs" / "stage_b_o6_opt_results.json",
    )
    args = parser.parse_args()

    tracemalloc.start()
    t_total = time.perf_counter()

    device = resolve_device(args.device)
    sys_t = TorchSparseCUTSystem.from_directory(
        PROJECT_ROOT / "data" / "reference" / "deepcut_o6", device=device
    )
    gids, group_specs = build_diagonal_order_preserving_group_ids(sys_t, max_order=6)
    mku_alpha_p = torch.ones(sys_t.num_generators, dtype=DEFAULT_DTYPE, device=device)

    ensure_reference_importable()
    from anharmonic_cut.algebra import CommutatorEngine, HermitianSymmetry
    from anharmonic_cut.flow import FlowEquationBuilder
    from anharmonic_cut.generators import MKUGenerator
    from anharmonic_cut.model import QuarticOscillatorModel
    from anharmonic_cut.spectrum.ed import ExactDiagonalizationSolver
    from anharmonic_cut.truncations import DeepCUTOrderTruncation

    ed_solver = ExactDiagonalizationSolver()
    ed_05 = ed_solver.solve_converged(omega=1.0, g=0.5, levels=(0, 1, 2), tol=1e-10)
    ed_10 = ed_solver.solve_converged(omega=1.0, g=1.0, levels=(0, 1, 2), tol=1e-10)
    e_ed_05 = np.array(ed_05.energies, dtype=np.float64)
    e_ed_10 = np.array(ed_10.energies, dtype=np.float64)

    result: dict[str, Any] = {
        "device": str(device),
        "max_order": 6,
        "group_specs": [list(s) for s in group_specs],
        "group_sizes": [7, 2, 2, 2],
        "ed_reference": {
            "0.5": {"n_fock": ed_05.n_fock, "energies": [float(x) for x in e_ed_05]},
            "1.0": {"n_fock": ed_10.n_fock, "energies": [float(x) for x in e_ed_10]},
        },
    }

    # 1. Perturbative-order consistency verification (symbolic + numerical slopes)
    print("=== 1. M=6 4-Group Perturbative-Order Consistency Check ===", flush=True)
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
    w_4grp = {1: Fraction(7), 2: Fraction(7), 3: Fraction(7), 4: Fraction(17), 5: Fraction(19), 6: Fraction(23)}
    sym_counts = {str(po): 0 for po in range(1, 7)}
    for i, op_i in enumerate(ref_sys.basis):
        for j in range(i, ref_sys.num_operators):
            op_j = ref_sys.basis[j]
            po = op_i.min_order + op_j.min_order
            if po > 6:
                continue
            net = None
            if op_i.in_generator:
                net = w_4grp[op_i.min_order] * ce.commutator(inflated_b[i], inflated_a[j])
            if i != j and op_j.in_generator:
                t2 = w_4grp[op_j.min_order] * ce.commutator(inflated_b[j], inflated_a[i])
                net = t2 if net is None else (net + t2)
            if net is None or net.is_zero:
                continue
            folded = sym.fold_expression(net)
            if any(m not in basis_set for m in folded):
                sym_counts[str(po)] += 1
    print(f"  Symbolic out-of-basis pairs by order (4-group): {sym_counts}", flush=True)

    # High-precision numerical slopes across small g values
    test_gen = GroupedSoftmaxGenerator(sys_t, group_ids=gids, initial_u=[0.20, -0.15, 0.10])
    test_alpha_p = test_gen.term_alpha().detach()
    g_small = [0.02, 0.03, 0.04, 0.06, 0.08]
    pert_rows = []
    with torch.no_grad():
        for g_val in g_small:
            h0 = sys_t.initial_coefficients(g=g_val, omega=1.0)
            _, hm = integrate_rk4_sparse_torch(
                sys_t, h0, dt=2e-3, n_steps=5000,  # ell = 10.0
                generator_fn=lambda y, l: mku_alpha_p * y.index_select(-1, sys_t.off_diagonal_indices),
            )
            _, hg = integrate_rk4_sparse_torch(
                sys_t, h0, dt=2e-3, n_steps=5000,
                generator_fn=lambda y, l: test_alpha_p * y.index_select(-1, sys_t.off_diagonal_indices),
            )
            em = compute_diagonal_energies_sparse(sys_t, hm, (0, 1, 2)).cpu().numpy()
            eg = compute_diagonal_energies_sparse(sys_t, hg, (0, 1, 2)).cpu().numpy()
            pert_rows.append({
                "g": g_val,
                "rod_mku": float(compute_rod_weighted_sparse(sys_t, hm).cpu().item()),
                "rod_4grp": float(compute_rod_weighted_sparse(sys_t, hg).cpu().item()),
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
        print(
            f"  g={slopes[-1]['g_range']}: slopes(E0,E1,E2)={[round(x, 3) for x in slopes[-1]['slopes_E0_E1_E2']]} "
            f"| |dE0|={r0['abs_diff_E'][0]:.2e}->{r1['abs_diff_E'][0]:.2e}",
            flush=True,
        )

    result["perturbative_check"] = {
        "symbolic_out_of_basis_counts": sym_counts,
        "test_group_alpha": [float(x) for x in test_gen.group_alpha().detach().cpu().tolist()],
        "rows": pert_rows,
        "pairwise_slopes": slopes,
    }
    _save_json(args.json_out, result)

    # 2. First M=6 optimization at g=0.5, omega=1.0
    print("\n=== 2. M=6 4-Group Multi-Horizon Optimization at g=0.5, omega=1.0 ===", flush=True)
    val_mku_05 = _validate_long_time(sys_t, mku_alpha_p, gids, g=0.5, dt=1e-3, l_max=10.0)
    val_mku_05["abs_energy_errors_vs_ed"] = [
        float(x) for x in np.abs(np.array(val_mku_05["final_energies"]) - e_ed_05)
    ]
    rc_m = val_mku_05["rod_checkpoints"]
    print(
        f"  MKU (dt=1e-3): div={val_mku_05['diverged']} | l(1e-6)={val_mku_05['l_conv_1e6']}, "
        f"l(1e-8)={val_mku_05['l_conv_1e8']} | ROD(1,2,5,10)=({rc_m.get('1.0', float('nan')):.3e}, "
        f"{rc_m.get('2.0', float('nan')):.3e}, {rc_m.get('5.0', float('nan')):.3e}, {rc_m.get('10.0', float('nan')):.3e}) | "
        f"|dE|={[f'{x:.3e}' for x in val_mku_05['abs_energy_errors_vs_ed']]}",
        flush=True,
    )

    # Check if dt_opt=1e-2 is finite for MKU at g=0.5 up to ell=5.0; fallback to 5e-3 if needed
    opt_dt_05 = 1e-2
    with torch.no_grad():
        h0_05 = sys_t.initial_coefficients(g=0.5, omega=1.0)
        chk_loss, _ = compute_sparse_multihorizon_loss(
            sys_t, h0_05, mku_alpha_p, group_ids=gids, num_groups=4,
            horizons=(1.0, 2.0, 5.0), lambda_group=0.0, dt=opt_dt_05,
        )
        if not torch.isfinite(chk_loss):
            opt_dt_05 = 5e-3
    print(f"  Using opt_dt={opt_dt_05} for g=0.5 optimization", flush=True)

    opt_05 = _optimize_cosine_plus_lbfgs(
        sys_t, gids, g=0.5, horizons=(1.0, 2.0, 5.0), lambda_group=0.0, opt_dt=opt_dt_05
    )
    alpha_p_05 = torch.tensor(opt_05["optimized_term_alpha"], dtype=DEFAULT_DTYPE, device=device)
    val_opt_05_1e3 = _validate_long_time(sys_t, alpha_p_05, gids, g=0.5, dt=1e-3, l_max=10.0)
    val_opt_05_1e3["abs_energy_errors_vs_ed"] = [
        float(x) for x in np.abs(np.array(val_opt_05_1e3["final_energies"]) - e_ed_05)
    ]
    val_opt_05_5e4 = _validate_long_time(sys_t, alpha_p_05, gids, g=0.5, dt=5e-4, l_max=10.0)
    val_opt_05_5e4["abs_energy_errors_vs_ed"] = [
        float(x) for x in np.abs(np.array(val_opt_05_5e4["final_energies"]) - e_ed_05)
    ]
    de_step_05 = [
        float(abs(a - b))
        for a, b in zip(val_opt_05_1e3["final_energies"], val_opt_05_5e4["final_energies"])
    ]
    rc_o = val_opt_05_1e3["rod_checkpoints"]
    print(
        f"  OPT ({opt_05['opt_time_s']:.1f}s): loss {opt_05['initial_loss']:.4f} -> "
        f"Adam {opt_05['adam_best_loss']:.4f} -> LBFGS {opt_05['final_loss']:.4f} "
        f"(last5={opt_05['adam_last_5_loss_range']:.4f})",
        flush=True,
    )
    print(
        f"    alpha={[round(x, 4) for x in opt_05['optimized_group_alpha']]} "
        f"(term-mean={opt_05['term_weighted_mean_alpha']:.15f})",
        flush=True,
    )
    print(
        f"    dt=1e-3: div={val_opt_05_1e3['diverged']} | l(1e-6)={val_opt_05_1e3['l_conv_1e6']}, "
        f"l(1e-8)={val_opt_05_1e3['l_conv_1e8']} | ROD(1,2,5,10)=({rc_o.get('1.0', float('nan')):.3e}, "
        f"{rc_o.get('2.0', float('nan')):.3e}, {rc_o.get('5.0', float('nan')):.3e}, {rc_o.get('10.0', float('nan')):.3e})",
        flush=True,
    )
    print(
        f"    dt=5e-4: l(1e-6)={val_opt_05_5e4['l_conv_1e6']}, l(1e-8)={val_opt_05_5e4['l_conv_1e8']} | "
        f"max |dE_step|={max(de_step_05):.3e} | |dE_ED|={[f'{x:.3e}' for x in val_opt_05_1e3['abs_energy_errors_vs_ed']]}",
        flush=True,
    )
    print(
        f"    per-group(l=5.0) MKU={[f'{x:.2e}' for x in val_mku_05['per_group_checkpoints'].get('5.0', [])]} | "
        f"OPT={[f'{x:.2e}' for x in val_opt_05_1e3['per_group_checkpoints'].get('5.0', [])]}",
        flush=True,
    )
    print(
        f"    per-group(l=10.0) MKU={[f'{x:.2e}' for x in val_mku_05['per_group_checkpoints'].get('10.0', [])]} | "
        f"OPT={[f'{x:.2e}' for x in val_opt_05_1e3['per_group_checkpoints'].get('10.0', [])]}",
        flush=True,
    )

    result["g05_experiment"] = {
        "opt_dt": opt_dt_05,
        "validation_mku_dt_1e3": val_mku_05,
        "optimization": opt_05,
        "validation_opt_dt_1e3": val_opt_05_1e3,
        "validation_opt_dt_5e4": val_opt_05_5e4,
        "max_abs_energy_diff_step_halving": max(de_step_05),
    }
    _save_json(args.json_out, result)

    # 3. MKU divergence diagnostic at g=1.0 under step-size halving
    print("\n=== 3. M=6 MKU Divergence Diagnostic at g=1.0 (Step-Size Halving) ===", flush=True)
    div_diag: list[dict[str, Any]] = []
    probe_ells = (0.05, 0.10, 0.15, 0.18, 0.20, 0.21, 0.22)
    for dt_d in (2e-3, 1e-3, 5e-4, 2.5e-4):
        n_st = int(round(0.30 / dt_d))
        probe_steps = {int(round(e / dt_d)): e for e in probe_ells}
        l_div_1e2: float | None = None
        l_div_1e6: float | None = None
        rod_probes: dict[str, float] = {}
        max_h_probes: dict[str, float] = {}
        with torch.no_grad():
            y = sys_t.initial_coefficients(g=1.0, omega=1.0)
            dt_t = torch.tensor(dt_d, dtype=DEFAULT_DTYPE, device=device)
            for s in range(1, n_st + 1):
                y = rk4_step_sparse_torch(
                    sys_t, y, (s - 1) * dt_d, dt_t,
                    generator_fn=lambda st, l: mku_alpha_p * st.index_select(-1, sys_t.off_diagonal_indices),
                )
                cur_ell = s * dt_d
                if not bool(torch.all(torch.isfinite(y)).cpu().item()):
                    if l_div_1e2 is None:
                        l_div_1e2 = cur_ell
                    if l_div_1e6 is None:
                        l_div_1e6 = cur_ell
                    break
                rv = float(compute_rod_weighted_sparse(sys_t, y).cpu().item())
                mh = float(torch.max(torch.abs(y)).cpu().item())
                if l_div_1e2 is None and rv > 1e2:
                    l_div_1e2 = cur_ell
                if l_div_1e6 is None and rv > 1e6:
                    l_div_1e6 = cur_ell
                if s in probe_steps:
                    key = f"{probe_steps[s]:.2f}"
                    rod_probes[key] = rv
                    max_h_probes[key] = mh
                if rv > 1e8:
                    break
        row_d = {
            "dt": dt_d,
            "l_div_rod_1e2": l_div_1e2,
            "l_div_rod_1e6": l_div_1e6,
            "rod_at_probes": rod_probes,
            "max_abs_h_at_probes": max_h_probes,
        }
        div_diag.append(row_d)
        print(
            f"  dt={dt_d:7.4f}: l(ROD>1e2)={l_div_1e2}, l(ROD>1e6)={l_div_1e6} | "
            f"ROD(0.10,0.15,0.20,0.21)=({rod_probes.get('0.10', float('nan')):.3e}, "
            f"{rod_probes.get('0.15', float('nan')):.3e}, {rod_probes.get('0.20', float('nan')):.3e}, "
            f"{rod_probes.get('0.21', float('nan')):.3e})",
            flush=True,
        )

    result["g1_mku_divergence_diagnostic"] = div_diag
    _save_json(args.json_out, result)

    # 4. Conditional exploratory optimization at g=1.0
    g05_ok = (not val_opt_05_1e3["diverged"]) and (val_opt_05_1e3["l_conv_1e8"] is not None)
    div_persistent = all(d["l_div_rod_1e2"] is not None for d in div_diag) and (
        max(d["l_div_rod_1e2"] for d in div_diag) - min(d["l_div_rod_1e2"] for d in div_diag) < 0.01
    )
    g1_exploratory: dict[str, Any] = {
        "g05_ok": g05_ok,
        "mku_div_persistent": div_persistent,
        "ran": False,
        "runs": {},
    }

    if g05_ok and div_persistent:
        g1_exploratory["ran"] = True
        print("\n=== 4. Exploratory M=6 4-Group Optimization at g=1.0 (Pre-Divergence Horizons) ===", flush=True)
        for tag, init_u in (
            ("mku_init", None),
            ("warm_from_g05", opt_05["final_u"]),
        ):
            opt_10 = _optimize_cosine_plus_lbfgs(
                sys_t,
                gids,
                g=1.0,
                horizons=(0.05, 0.10, 0.15),
                lambda_group=0.0,
                initial_u=init_u,
                opt_dt=2e-3,
                adam_iters=30,
                lr_init=0.06,
                lr_min=0.005,
                lbfgs_steps=4,
            )
            alpha_p_10 = torch.tensor(opt_10["optimized_term_alpha"], dtype=DEFAULT_DTYPE, device=device)
            val_10 = _validate_long_time(
                sys_t,
                alpha_p_10,
                gids,
                g=1.0,
                dt=5e-4,
                l_max=5.0,
                div_limit=1e2,
                checkpoints=(0.0, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0),
                grp_ckpts_ell=(0.1, 0.2, 1.0, 5.0),
            )
            val_10["abs_energy_errors_vs_ed"] = [
                float(x) for x in np.abs(np.array(val_10["final_energies"]) - e_ed_10)
            ]
            g1_exploratory["runs"][tag] = {
                "optimization": opt_10,
                "validation_dt_5e4_l5": val_10,
            }
            print(
                f"  [{tag}] ({opt_10['opt_time_s']:.1f}s): loss {opt_10['initial_loss']:.4f} -> "
                f"{opt_10['final_loss']:.4f} | alpha={[round(x, 4) for x in opt_10['optimized_group_alpha']]}",
                flush=True,
            )
            print(
                f"    val(dt=5e-4, l_max=5.0): diverged={val_10['diverged']}, l_div={val_10['l_div']} | "
                f"l(1e-6)={val_10['l_conv_1e6']}, l(1e-8)={val_10['l_conv_1e8']} | "
                f"ROD_ckpts={ {k: f'{v:.3e}' for k, v in val_10['rod_checkpoints'].items()} }",
                flush=True,
            )
            if not val_10["diverged"]:
                print(
                    f"    ED |dE(0,1,2)|={[f'{x:.3e}' for x in val_10['abs_energy_errors_vs_ed']]}",
                    flush=True,
                )

    result["g1_exploratory"] = g1_exploratory
    _, peak_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    proc_mem = _read_proc_memory_mb()
    total_s = time.perf_counter() - t_total
    result["performance"] = {
        "total_time_s": total_s,
        "tracemalloc_peak_mb": peak_py / (1024.0 * 1024.0),
        **proc_mem,
    }
    _save_json(args.json_out, result)
    print(
        f"\nDone in {total_s:.1f}s | tracemalloc peak={peak_py/(1024*1024):.2f} MB | {proc_mem}",
        flush=True,
    )
    print(f"Saved: {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
