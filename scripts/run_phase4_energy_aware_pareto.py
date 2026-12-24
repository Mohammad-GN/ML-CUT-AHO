#!/usr/bin/env python3
"""Phase 4: Controlled Energy-Aware Constrained / Pareto Experiment (M=4 and M=6).

Strictly preserves all Stage A/B source files and results. Uses existing
``mlcut_aho.sparse_cut`` read-only and saves all new outputs to:
    docs/phase4_energy_aware_pareto_results.json

Compares at identical algebraic constraints and identical ell=10 (dt=1e-3) validation:
  1. MKU baseline (alpha = 1)
  2. Existing multi-horizon ROD-only OPT (ell in {1, 2, 5}, lambda_grp = 0)
  3. Energy-aware Pareto OPT (mu_conv in {0.0, 0.05, 0.50}) with:
       - Bounded term-weighted mean-1 generator: alpha_c >= 0.5 algebraically,
         smooth barrier + strict filter for alpha_c <= 2.0, exact MKU at u=0.
       - Dimensionless omega-normalized spectral loss (E0, E1, E2 + Delta_E1, Delta_E2)
         normalized by MKU spectral loss at each (M, g).
       - Soft convergence hinge penalty + MKU anchor regularization (reported separately).
       - Strict post-optimization acceptance filter evaluated at ell=10 (dt=1e-3).

Tested points:
  - M=4 (4 groups: (3, 2, 2, 2)): g in {0.25, 0.50, 1.00}
  - M=6 (4 groups: (7, 2, 2, 2), alpha_1=alpha_2=alpha_3): g in {0.25, 0.50, 0.625}

Usage (from ML_CUT_AHO/):
    .venv/bin/python -u scripts/run_phase4_energy_aware_pareto.py
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
import tracemalloc
from typing import Any

import numpy as np
import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mlcut_aho.optimize import orthonormal_zero_sum_basis
from mlcut_aho.sparse_cut import (
    GroupedSoftmaxGenerator,
    TorchSparseCUTSystem,
    build_diagonal_order_preserving_group_ids,
    compute_diagonal_energies_sparse,
    compute_per_group_residuals_sparse,
    compute_rod_squared_weighted_sparse,
    compute_rod_weighted_sparse,
    compute_sparse_multihorizon_loss,
    integrate_rk4_sparse_torch,
    rk4_step_sparse_torch,
)
from mlcut_aho.torch_cut import DEFAULT_DTYPE


class BoundedGroupedSoftmaxGenerator(nn.Module):
    """Diagonal-order-preserving grouped generator with algebraic lower bound alpha_min=0.5.

    alpha_c(u) = alpha_min + (1 - alpha_min) * P * exp(z_c) / sum_q (m_q * exp(z_q)),
    where z = B @ u (sum(z) = 0). Strictly guarantees:
      - alpha_c > alpha_min (0.5) for all c,
      - (1/P) * sum_c m_c * alpha_c == 1.0 identically,
      - alpha_c(0) == 1.0 identically (exact MKU at u = 0),
      - anti-Hermiticity, parity, and diagonal fixed-point preservation.
    Upper bound alpha_c <= alpha_max (2.0) is enforced via smooth barrier + hard filter.
    """

    basis: torch.Tensor
    group_ids: torch.Tensor
    group_sizes: torch.Tensor
    off_diagonal_indices: torch.Tensor

    def __init__(
        self,
        system: TorchSparseCUTSystem,
        group_ids: torch.Tensor,
        *,
        alpha_min: float = 0.5,
        alpha_max: float = 2.0,
    ) -> None:
        super().__init__()
        p_total = system.num_generators
        gids = group_ids.to(device=system.device, dtype=torch.int64).clone()
        c_groups = int(torch.max(gids).item()) + 1
        basis = orthonormal_zero_sum_basis(c_groups, device=system.device, dtype=DEFAULT_DTYPE)
        counts = torch.bincount(gids, minlength=c_groups).to(dtype=DEFAULT_DTYPE, device=system.device)

        self.register_buffer("basis", basis)
        self.register_buffer("group_ids", gids)
        self.register_buffer("group_sizes", counts)
        self.register_buffer("off_diagonal_indices", system.off_diagonal_indices.clone())
        self._num_generators = p_total
        self._num_groups = c_groups
        self._alpha_min = float(alpha_min)
        self._alpha_max = float(alpha_max)
        self.u = nn.Parameter(torch.zeros(c_groups - 1, dtype=DEFAULT_DTYPE, device=system.device))

    def group_alpha(self) -> torch.Tensor:
        z = torch.matmul(self.basis, self.u)
        z_shift = z - torch.max(z)
        exp_z = torch.exp(z_shift)
        denom = torch.sum(self.group_sizes * exp_z)
        raw = float(self._num_generators) * exp_z / denom
        return self._alpha_min + (1.0 - self._alpha_min) * raw

    def term_alpha(self) -> torch.Tensor:
        return self.group_alpha().index_select(0, self.group_ids)

    def upper_bound_barrier(self, strength: float = 100.0) -> torch.Tensor:
        excess = torch.relu(self.group_alpha() - self._alpha_max)
        return float(strength) * torch.sum(excess * excess)


def _compute_energy_aware_loss_components(
    system: TorchSparseCUTSystem,
    h0: torch.Tensor,
    gen: BoundedGroupedSoftmaxGenerator,
    e_ed_t: torch.Tensor,
    *,
    mku_spec_scale: float,
    mku_log_rod5_sq: float,
    mu_conv: float,
    lambda_reg: float = 1e-3,
    omega: float = 1.0,
    dt: float = 1e-2,
    l_opt: float = 5.0,
    log_eps: float = 1e-30,
) -> dict[str, torch.Tensor]:
    n_steps = int(round(l_opt / dt))
    term_alpha = gen.term_alpha()
    eps_t = torch.tensor(float(log_eps), dtype=DEFAULT_DTYPE, device=h0.device)

    def g_fn(y: torch.Tensor, ell: torch.Tensor) -> torch.Tensor:
        del ell
        return term_alpha * y.index_select(-1, system.off_diagonal_indices)

    _, h_fin = integrate_rk4_sparse_torch(
        system, h0, dt=dt, n_steps=n_steps, generator_fn=g_fn, return_trajectory=False
    )
    e_pred = compute_diagonal_energies_sparse(system, h_fin, (0, 1, 2))
    d_abs = (e_pred - e_ed_t) / float(omega)
    l_abs = torch.mean(d_abs * d_abs)

    gap_pred = torch.stack([e_pred[1] - e_pred[0], e_pred[2] - e_pred[0]])
    gap_ed = torch.stack([e_ed_t[1] - e_ed_t[0], e_ed_t[2] - e_ed_t[0]])
    d_gap = (gap_pred - gap_ed) / float(omega)
    l_gap = torch.mean(d_gap * d_gap)

    l_spec_raw = l_abs + l_gap
    l_spec_norm = l_spec_raw / float(max(mku_spec_scale, 1e-30))

    rod5_sq = compute_rod_squared_weighted_sparse(system, h_fin)
    log_rod5_sq = torch.log(rod5_sq + eps_t)
    p_conv = torch.relu(log_rod5_sq - float(mku_log_rod5_sq))

    r_mku = float(lambda_reg) * torch.sum(gen.u * gen.u)
    b_upper = gen.upper_bound_barrier(strength=100.0)

    total = l_spec_norm + float(mu_conv) * p_conv + r_mku + b_upper
    return {
        "total": total,
        "l_spec_norm": l_spec_norm,
        "l_abs": l_abs,
        "l_gap": l_gap,
        "p_conv": p_conv,
        "r_mku": r_mku,
        "b_upper": b_upper,
    }


def _validate_ell10(
    system: TorchSparseCUTSystem,
    term_alpha: torch.Tensor,
    gids: torch.Tensor,
    e_ed: np.ndarray,
    *,
    g: float,
    dt: float = 1e-3,
    l_max: float = 10.0,
    div_limit: float = 1e2,
) -> dict[str, Any]:
    n_steps = int(round(l_max / dt))
    ckpt_steps = {int(round(e / dt)): float(e) for e in (1.0, 2.0, 5.0, 10.0)}

    def g_fn(y: torch.Tensor, ell: torch.Tensor) -> torch.Tensor:
        del ell
        return term_alpha * y.index_select(-1, system.off_diagonal_indices)

    rod_ckpts: dict[str, float] = {}
    pg_ckpts: dict[str, list[float]] = {}
    l_conv_1e6: float | None = None
    l_conv_1e8: float | None = None
    l_div: float | None = None
    diverged = False
    finite = True

    with torch.no_grad():
        y = system.initial_coefficients(g=g, omega=1.0)
        dt_t = torch.tensor(float(dt), dtype=DEFAULT_DTYPE, device=system.device)
        for step in range(1, n_steps + 1):
            y = rk4_step_sparse_torch(system, y, (step - 1) * dt, dt_t, generator_fn=g_fn)
            cur_ell = step * dt
            if not bool(torch.all(torch.isfinite(y)).cpu().item()):
                finite = False
                diverged = True
                l_div = cur_ell
                break
            rv = float(compute_rod_weighted_sparse(system, y).cpu().item())
            if (not math.isfinite(rv)) or rv > div_limit:
                diverged = True
                l_div = cur_ell
                break
            if l_conv_1e6 is None and rv < 1e-6:
                l_conv_1e6 = cur_ell
            if l_conv_1e8 is None and rv < 1e-8:
                l_conv_1e8 = cur_ell
            if step in ckpt_steps:
                k_s = str(ckpt_steps[step])
                rod_ckpts[k_s] = rv
                pg_ckpts[k_s] = [
                    float(x)
                    for x in compute_per_group_residuals_sparse(
                        system, y, group_ids=gids, num_groups=4
                    ).cpu().tolist()
                ]
        e_fin = (
            [float(x) for x in compute_diagonal_energies_sparse(system, y, (0, 1, 2)).cpu().tolist()]
            if not diverged
            else [None, None, None]
        )

    if diverged:
        status = "divergent_finite_ell"
        abs_e = None
        gap_e = None
        late_growth = True
    else:
        r5 = rod_ckpts.get("5.0", 1.0)
        r10 = rod_ckpts.get("10.0", 1.0)
        pg10 = pg_ckpts.get("10.0", [1.0] * 4)
        late_growth = bool(r10 > r5 * (1.0 + 1e-6) and r10 > 1e-14)
        converged = (r10 < 1e-8) and (max(pg10) < 1e-8) and (not late_growth)
        status = "stable_converged" if converged else "finite_not_converged"
        e_arr = np.array(e_fin, dtype=np.float64)
        abs_e = [float(x) for x in np.abs(e_arr - e_ed)]
        g_pred = np.array([e_arr[1] - e_arr[0], e_arr[2] - e_arr[0]])
        g_ed = np.array([e_ed[1] - e_ed[0], e_ed[2] - e_ed[0]])
        gap_e = [float(x) for x in np.abs(g_pred - g_ed)]

    return {
        "dt": dt,
        "status": status,
        "finite": finite,
        "diverged": diverged,
        "l_div": l_div,
        "late_time_growth": late_growth,
        "rod_checkpoints": rod_ckpts,
        "per_group_checkpoints": pg_ckpts,
        "l_conv_1e6": l_conv_1e6,
        "l_conv_1e8": l_conv_1e8,
        "final_energies": e_fin,
        "abs_energy_errors": abs_e,
        "abs_gap_errors": gap_e,
    }


def _check_acceptance(
    val: dict[str, Any],
    val_mku: dict[str, Any],
    group_alpha: list[float],
    term_alpha: list[float],
    *,
    ell_tol: float = 0.05,
) -> dict[str, Any]:
    bounds_ok = all(0.5 - 1e-12 <= a <= 2.0 + 1e-12 for a in group_alpha)
    mean_ok = abs(float(np.mean(term_alpha)) - 1.0) < 1e-12
    conv_ok = val["status"] == "stable_converged" and (not val["late_time_growth"])
    l6_ok = (
        val["l_conv_1e6"] is not None
        and val_mku["l_conv_1e6"] is not None
        and val["l_conv_1e6"] <= val_mku["l_conv_1e6"] + ell_tol
    )
    l8_ok = (
        val["l_conv_1e8"] is not None
        and val_mku["l_conv_1e8"] is not None
        and val["l_conv_1e8"] <= val_mku["l_conv_1e8"] + ell_tol
    )
    accepted = bounds_ok and mean_ok and conv_ok and l6_ok and l8_ok
    return {
        "accepted": accepted,
        "bounds_ok": bounds_ok,
        "mean_one_ok": mean_ok,
        "converged_no_late_growth": conv_ok,
        "l6_no_worse_than_mku": l6_ok,
        "l8_no_worse_than_mku": l8_ok,
        "ell_tol": ell_tol,
    }


def _optimize_rod_only(
    system: TorchSparseCUTSystem,
    gids: torch.Tensor,
    *,
    g: float,
    adam_iters: int = 30,
    lbfgs_steps: int = 4,
    opt_dt: float = 1e-2,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    h0 = system.initial_coefficients(g=g, omega=1.0)
    gen = GroupedSoftmaxGenerator(system, group_ids=gids)
    opt = torch.optim.Adam([gen.u], lr=0.06)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=adam_iters, eta_min=0.005)

    with torch.no_grad():
        init_t, _ = compute_sparse_multihorizon_loss(
            system, h0, gen.term_alpha(), group_ids=gids, num_groups=4,
            horizons=(1.0, 2.0, 5.0), lambda_group=0.0, dt=opt_dt,
        )
        best_loss = float(init_t.cpu().item())
    best_u = gen.u.detach().clone()

    for _ in range(adam_iters):
        prev_u = gen.u.detach().clone()
        opt.zero_grad()
        loss, _ = compute_sparse_multihorizon_loss(
            system, h0, gen.term_alpha(), group_ids=gids, num_groups=4,
            horizons=(1.0, 2.0, 5.0), lambda_group=0.0, dt=opt_dt,
        )
        if not torch.isfinite(loss):
            with torch.no_grad():
                gen.u.copy_(prev_u)
            break
        lv = float(loss.detach().cpu().item())
        if lv < best_loss:
            best_loss = lv
            best_u = gen.u.detach().clone()
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        gen.u.copy_(best_u)
    lbfgs = torch.optim.LBFGS(
        [gen.u], lr=1.0, max_iter=lbfgs_steps, max_eval=lbfgs_steps * 2,
        history_size=8, line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        lbfgs.zero_grad()
        lc, _ = compute_sparse_multihorizon_loss(
            system, h0, gen.term_alpha(), group_ids=gids, num_groups=4,
            horizons=(1.0, 2.0, 5.0), lambda_group=0.0, dt=opt_dt,
        )
        if torch.isfinite(lc):
            lc.backward()
        return lc

    try:
        lbfgs.step(closure)
    except Exception:
        with torch.no_grad():
            gen.u.copy_(best_u)

    with torch.no_grad():
        lb_t, _ = compute_sparse_multihorizon_loss(
            system, h0, gen.term_alpha(), group_ids=gids, num_groups=4,
            horizons=(1.0, 2.0, 5.0), lambda_group=0.0, dt=opt_dt,
        )
        lb_v = float(lb_t.cpu().item())
        if math.isfinite(lb_v) and lb_v < best_loss:
            best_loss = lb_v
            best_u = gen.u.detach().clone()
        gen.u.copy_(best_u)
        a_grp = [float(x) for x in gen.group_alpha().cpu().tolist()]
        a_term = [float(x) for x in gen.term_alpha().cpu().tolist()]
    return {
        "opt_time_s": time.perf_counter() - t0,
        "final_loss": best_loss,
        "group_alpha": a_grp,
        "term_alpha": a_term,
    }


def _optimize_energy_aware(
    system: TorchSparseCUTSystem,
    gids: torch.Tensor,
    e_ed_t: torch.Tensor,
    *,
    g: float,
    mu_conv: float,
    lambda_reg: float = 1e-3,
    adam_iters: int = 20,
    lbfgs_steps: int = 3,
    opt_dt: float = 1e-2,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    h0 = system.initial_coefficients(g=g, omega=1.0)
    gen = BoundedGroupedSoftmaxGenerator(system, gids, alpha_min=0.5, alpha_max=2.0)

    # Evaluate MKU baseline reference at l_opt=5.0 for scale-free normalization & hinge anchor
    with torch.no_grad():
        mku_alpha = gen.term_alpha().clone()
        _, h_mku5 = integrate_rk4_sparse_torch(
            system, h0, dt=opt_dt, n_steps=int(round(5.0 / opt_dt)),
            generator_fn=lambda y, l: mku_alpha * y.index_select(-1, system.off_diagonal_indices),
            return_trajectory=False,
        )
        e_mku5 = compute_diagonal_energies_sparse(system, h_mku5, (0, 1, 2))
        d_abs0 = e_mku5 - e_ed_t
        g_mku0 = torch.stack([e_mku5[1] - e_mku5[0], e_mku5[2] - e_mku5[0]])
        g_ed0 = torch.stack([e_ed_t[1] - e_ed_t[0], e_ed_t[2] - e_ed_t[0]])
        mku_spec_scale = float((torch.mean(d_abs0 ** 2) + torch.mean((g_mku0 - g_ed0) ** 2)).cpu().item())
        mku_log_rod5_sq = float(
            torch.log(compute_rod_squared_weighted_sparse(system, h_mku5) + 1e-30).cpu().item()
        )

    opt = torch.optim.Adam([gen.u], lr=0.08)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=adam_iters, eta_min=0.005)

    with torch.no_grad():
        c0 = _compute_energy_aware_loss_components(
            system, h0, gen, e_ed_t,
            mku_spec_scale=mku_spec_scale, mku_log_rod5_sq=mku_log_rod5_sq,
            mu_conv=mu_conv, lambda_reg=lambda_reg, dt=opt_dt,
        )
        init_loss = float(c0["total"].cpu().item())

    best_loss = init_loss
    best_u = gen.u.detach().clone()
    stopped_nonfinite = False

    for _ in range(adam_iters):
        prev_u = gen.u.detach().clone()
        opt.zero_grad()
        comps = _compute_energy_aware_loss_components(
            system, h0, gen, e_ed_t,
            mku_spec_scale=mku_spec_scale, mku_log_rod5_sq=mku_log_rod5_sq,
            mu_conv=mu_conv, lambda_reg=lambda_reg, dt=opt_dt,
        )
        loss = comps["total"]
        if not torch.isfinite(loss):
            with torch.no_grad():
                gen.u.copy_(prev_u)
            stopped_nonfinite = True
            break
        lv = float(loss.detach().cpu().item())
        if lv < best_loss:
            best_loss = lv
            best_u = gen.u.detach().clone()
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        gen.u.copy_(best_u)

    if lbfgs_steps > 0 and not stopped_nonfinite:
        lbfgs = torch.optim.LBFGS(
            [gen.u], lr=1.0, max_iter=lbfgs_steps, max_eval=lbfgs_steps * 2,
            history_size=8, line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            lbfgs.zero_grad()
            lc = _compute_energy_aware_loss_components(
                system, h0, gen, e_ed_t,
                mku_spec_scale=mku_spec_scale, mku_log_rod5_sq=mku_log_rod5_sq,
                mu_conv=mu_conv, lambda_reg=lambda_reg, dt=opt_dt,
            )["total"]
            if torch.isfinite(lc):
                lc.backward()
            return lc

        try:
            lbfgs.step(closure)
        except Exception:
            with torch.no_grad():
                gen.u.copy_(best_u)

        with torch.no_grad():
            lb_c = _compute_energy_aware_loss_components(
                system, h0, gen, e_ed_t,
                mku_spec_scale=mku_spec_scale, mku_log_rod5_sq=mku_log_rod5_sq,
                mu_conv=mu_conv, lambda_reg=lambda_reg, dt=opt_dt,
            )
            lb_v = float(lb_c["total"].cpu().item())
            if math.isfinite(lb_v) and lb_v < best_loss:
                best_loss = lb_v
                best_u = gen.u.detach().clone()

    with torch.no_grad():
        gen.u.copy_(best_u)
        fin_c = _compute_energy_aware_loss_components(
            system, h0, gen, e_ed_t,
            mku_spec_scale=mku_spec_scale, mku_log_rod5_sq=mku_log_rod5_sq,
            mu_conv=mu_conv, lambda_reg=lambda_reg, dt=opt_dt,
        )
        a_grp = [float(x) for x in gen.group_alpha().cpu().tolist()]
        a_term = [float(x) for x in gen.term_alpha().cpu().tolist()]

    return {
        "opt_time_s": time.perf_counter() - t0,
        "mu_conv": mu_conv,
        "lambda_reg": lambda_reg,
        "mku_spec_scale": mku_spec_scale,
        "initial_total_loss": init_loss,
        "final_components": {k: float(v.cpu().item()) for k, v in fin_c.items()},
        "group_alpha": a_grp,
        "term_alpha": a_term,
        "stopped_nonfinite": stopped_nonfinite,
    }


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 energy-aware Pareto experiment.")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=PROJECT_ROOT / "docs" / "phase4_energy_aware_pareto_results.json",
    )
    args = parser.parse_args()

    torch.set_num_threads(1)
    tracemalloc.start()
    t_total = time.perf_counter()

    ed_map = json.loads(
        (PROJECT_ROOT / "kaggle" / "energy_spectra" / "reference_data" / "ed_reference.json").read_text(
            encoding="utf-8"
        )
    )

    # 0. Quick autograd gradcheck on BoundedGroupedSoftmaxGenerator + energy-aware loss (M=4)
    sys_m4 = TorchSparseCUTSystem.from_directory(PROJECT_ROOT / "data" / "reference" / "deepcut_o4", device="cpu")
    gids_m4, specs_m4 = build_diagonal_order_preserving_group_ids(sys_m4, max_order=4)
    gen_chk = BoundedGroupedSoftmaxGenerator(sys_m4, gids_m4, alpha_min=0.5, alpha_max=2.0)
    h0_chk = sys_m4.initial_coefficients(g=0.5, omega=1.0)
    e_ed_05 = torch.tensor(ed_map["0.500"]["energies"], dtype=DEFAULT_DTYPE)
    basis_c, gsizes_c = gen_chk.basis, gen_chk.group_sizes

    def chk_fn(u_t: torch.Tensor) -> torch.Tensor:
        z = basis_c @ u_t
        ez = torch.exp(z - torch.max(z))
        ac = 0.5 + 0.5 * (9.0 * ez / torch.sum(gsizes_c * ez))
        ap = ac.index_select(0, gids_m4)
        _, hf = integrate_rk4_sparse_torch(
            sys_m4, h0_chk, dt=1e-2, n_steps=15,
            generator_fn=lambda y, l: ap * y.index_select(-1, sys_m4.off_diagonal_indices),
        )
        ep = compute_diagonal_energies_sparse(sys_m4, hf, (0, 1, 2))
        return torch.mean((ep - e_ed_05) ** 2) + 1e-3 * torch.sum(u_t * u_t)

    u_test = torch.tensor([0.08, -0.05, 0.03], dtype=DEFAULT_DTYPE, requires_grad=True)
    assert torch.autograd.gradcheck(chk_fn, (u_test,), eps=1e-6, atol=1e-7, rtol=1e-6)
    print("=== 0. Bounded Energy-Aware Loss Gradcheck PASSED ===", flush=True)

    # Load verified M=6 Part I ROD-only weights so we reproduce them cleanly
    m6_study = json.loads((PROJECT_ROOT / "docs" / "data" / "m6_coupling_study.json").read_text(encoding="utf-8"))

    plan = [
        (4, [0.25, 0.50, 1.00]),
        (6, [0.25, 0.50, 0.625]),
    ]
    mu_grid = (0.0, 0.05, 0.50)

    result: dict[str, Any] = {
        "bounds": {"alpha_min": 0.5, "alpha_max": 2.0},
        "lambda_reg": 1e-3,
        "mu_conv_grid": list(mu_grid),
        "acceptance_criteria": {
            "validation_ell": 10.0,
            "validation_dt": 1e-3,
            "rod_tol": 1e-8,
            "per_group_tol": 1e-8,
            "ell_tol_vs_mku": 0.05,
        },
        "gradcheck_passed": True,
        "cases": {},
        "step_halving_checks": {},
    }

    for M, g_list in plan:
        sys_t = TorchSparseCUTSystem.from_directory(
            PROJECT_ROOT / "data" / "reference" / f"deepcut_o{M}", device="cpu"
        )
        gids, specs = build_diagonal_order_preserving_group_ids(sys_t, max_order=M)
        mku_alpha = torch.ones(sys_t.num_generators, dtype=DEFAULT_DTYPE)
        print(f"\n=== Order M={M} (groups={specs}) ===", flush=True)

        for g in g_list:
            case_key = f"M{M}_g{g:.3f}"
            ed_e = np.array(ed_map[f"{g:.3f}"]["energies"], dtype=np.float64)
            ed_t = torch.tensor(ed_e, dtype=DEFAULT_DTYPE)
            print(f"\n--- {case_key} ---", flush=True)

            # 1. MKU baseline
            v_mku = _validate_ell10(sys_t, mku_alpha, gids, ed_e, g=g, dt=1e-3)
            print(
                f"  MKU     : status={v_mku['status']} | l(1e-6)={v_mku['l_conv_1e6']}, l(1e-8)={v_mku['l_conv_1e8']} | "
                f"|dE|={[f'{x:.2e}' for x in v_mku['abs_energy_errors']]} | "
                f"|dGap|={[f'{x:.2e}' for x in v_mku['abs_gap_errors']]}",
                flush=True,
            )

            # 2. Existing ROD-only multi-horizon OPT (fresh for M=4 to confirm reproduction; verified Part I for M=6)
            if M == 6 and f"{g:.3f}" in m6_study.get("stable_comparisons", {}):
                opt_m6 = m6_study["stable_comparisons"][f"{g:.3f}"]["optimization"]
                rod_opt = {
                    "opt_time_s": opt_m6["opt_time_s"],
                    "final_loss": opt_m6["final_loss"],
                    "group_alpha": opt_m6["optimized_group_alpha"],
                    "term_alpha": opt_m6["optimized_term_alpha"],
                    "source": "reused_verified_part1",
                }
            else:
                rod_opt = _optimize_rod_only(sys_t, gids, g=g, adam_iters=30, lbfgs_steps=4, opt_dt=1e-2)
                rod_opt["source"] = "fresh_30_4_reproduction"
            v_rod = _validate_ell10(
                sys_t, torch.tensor(rod_opt["term_alpha"], dtype=DEFAULT_DTYPE), gids, ed_e, g=g, dt=1e-3
            )
            acc_rod = _check_acceptance(v_rod, v_mku, rod_opt["group_alpha"], rod_opt["term_alpha"])
            print(
                f"  ROD-OPT : alpha={[round(x, 4) for x in rod_opt['group_alpha']]} | "
                f"l(1e-8)={v_rod['l_conv_1e8']} | |dE|={[f'{x:.2e}' for x in v_rod['abs_energy_errors']]} | "
                f"accepted={acc_rod['accepted']}",
                flush=True,
            )

            # 3. Energy-aware Pareto scan over mu_conv in {0.0, 0.05, 0.50}
            pareto_runs: dict[str, Any] = {}
            for mu in mu_grid:
                ea_opt = _optimize_energy_aware(
                    sys_t, gids, ed_t, g=g, mu_conv=mu, lambda_reg=1e-3,
                    adam_iters=20, lbfgs_steps=3, opt_dt=1e-2,
                )
                v_ea = _validate_ell10(
                    sys_t, torch.tensor(ea_opt["term_alpha"], dtype=DEFAULT_DTYPE), gids, ed_e, g=g, dt=1e-3
                )
                acc_ea = _check_acceptance(v_ea, v_mku, ea_opt["group_alpha"], ea_opt["term_alpha"])
                pareto_runs[f"mu_{mu:.2f}"] = {
                    "optimization": ea_opt,
                    "validation": v_ea,
                    "acceptance": acc_ea,
                }
                de_s = [f"{x:.2e}" for x in v_ea["abs_energy_errors"]] if v_ea["abs_energy_errors"] else "DIVERGED"
                dg_s = [f"{x:.2e}" for x in v_ea["abs_gap_errors"]] if v_ea["abs_gap_errors"] else "DIVERGED"
                print(
                    f"  EA(mu={mu:4.2f}): ({ea_opt['opt_time_s']:.1f}s) alpha={[round(x, 4) for x in ea_opt['group_alpha']]} | "
                    f"l(1e-8)={v_ea['l_conv_1e8']} | |dE|={de_s} | |dGap|={dg_s} | "
                    f"r_mku={ea_opt['final_components']['r_mku']:.2e} | accepted={acc_ea['accepted']}",
                    flush=True,
                )

            result["cases"][case_key] = {
                "M": M,
                "g": g,
                "group_specs": [list(s) for s in specs],
                "ed_energies": [float(x) for x in ed_e],
                "mku": v_mku,
                "rod_only_opt": {"optimization": rod_opt, "validation": v_rod, "acceptance": acc_rod},
                "energy_aware_pareto": pareto_runs,
            }
            _save_json(args.json_out, result)

    # 4. Step-size halving check (dt=5e-4) for representative best accepted energy-aware candidate at M=4 g=0.50 & M=6 g=0.50
    print("\n=== Step-Size Halving Validation (dt=1e-3 vs dt=5e-4) ===", flush=True)
    for M, g in ((4, 0.50), (6, 0.50)):
        case_key = f"M{M}_g{g:.3f}"
        sys_t = TorchSparseCUTSystem.from_directory(
            PROJECT_ROOT / "data" / "reference" / f"deepcut_o{M}", device="cpu"
        )
        gids, _ = build_diagonal_order_preserving_group_ids(sys_t, max_order=M)
        ed_e = np.array(ed_map[f"{g:.3f}"]["energies"], dtype=np.float64)
        pareto = result["cases"][case_key]["energy_aware_pareto"]
        # Pick best accepted candidate (or mu_0.50 if none accepted)
        accepted_keys = [k for k, v in pareto.items() if v["acceptance"]["accepted"]]
        pick_k = (
            min(accepted_keys, key=lambda k: sum(pareto[k]["validation"]["abs_energy_errors"]))
            if accepted_keys
            else "mu_0.50"
        )
        cand = pareto[pick_k]
        v_half = _validate_ell10(
            sys_t, torch.tensor(cand["optimization"]["term_alpha"], dtype=DEFAULT_DTYPE),
            gids, ed_e, g=g, dt=5e-4,
        )
        v_orig = cand["validation"]
        max_de_step = (
            float(np.max(np.abs(np.array(v_orig["final_energies"]) - np.array(v_half["final_energies"]))))
            if (not v_orig["diverged"] and not v_half["diverged"])
            else float("nan")
        )
        result["step_halving_checks"][case_key] = {
            "selected_candidate": pick_k,
            "was_accepted": cand["acceptance"]["accepted"],
            "dt_1e3_l1e8": v_orig["l_conv_1e8"],
            "dt_5e4_l1e8": v_half["l_conv_1e8"],
            "max_abs_energy_diff_step_halving": max_de_step,
            "validation_dt_5e4": v_half,
        }
        print(
            f"  {case_key} ({pick_k}, accepted={cand['acceptance']['accepted']}): "
            f"l(1e-8) 1e-3={v_orig['l_conv_1e8']} vs 5e-4={v_half['l_conv_1e8']} | "
            f"max|dE_step|={max_de_step:.3e}",
            flush=True,
        )

    _, peak_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    result["performance"] = {
        "total_time_s": time.perf_counter() - t_total,
        "tracemalloc_peak_mb": peak_py / (1024.0 * 1024.0),
    }
    _save_json(args.json_out, result)
    print(f"\nDone in {result['performance']['total_time_s']:.1f}s | peak={result['performance']['tracemalloc_peak_mb']:.2f} MB", flush=True)
    print(f"Saved: {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
