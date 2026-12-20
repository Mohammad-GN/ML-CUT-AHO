"""Milestone 3A (Track A): Unsupervised convergence optimization of CUT generator parameters.

Implements the gauge-fixed zero-mean softmax multiplicative parameterization:
    z = B @ u   (u in R^{P-1}, B in R^{P x (P-1)} orthonormal with B^T 1 = 0)
    alpha = P * softmax(z)   (alpha_p > 0, mean(alpha) = 1)
    eta_p(h) = alpha_p * h_{i_p}

and a dimensionless, scale-invariant Track A objective over a short differentiable
RK4 horizon, paired with a separate ``torch.no_grad()`` long-time validation runner.
Device-independent (CPU and CUDA) in ``torch.float64``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch
from torch import nn

from mlcut_aho.torch_cut import (
    DEFAULT_DTYPE,
    TorchCUTSystem,
    compute_diagonal_energies_torch,
    compute_rod_squared_weighted_torch,
    compute_rod_weighted_torch,
    integrate_rk4_torch,
    rk4_step_torch,
)


def orthonormal_zero_sum_basis(
    num_generators: int,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = DEFAULT_DTYPE,
) -> torch.Tensor:
    """Construct the orthonormal Helmert basis ``B`` of shape ``(P, P - 1)``.

    Satisfies ``B^T @ 1 = 0`` and ``B^T @ B = I_{P-1}``, eliminating the
    shift redundancy ``z -> z + c * 1`` of the softmax map while keeping
    the parameterization isotropic around ``u = 0`` (exact MKU).
    """
    if isinstance(num_generators, bool) or not isinstance(num_generators, int) or num_generators < 2:
        raise ValueError(f"num_generators must be an integer >= 2, got {num_generators!r}.")

    p = num_generators
    mat = torch.zeros((p, p - 1), dtype=dtype, device=device)
    for j in range(p - 1):
        norm = math.sqrt((j + 1) * (j + 2))
        mat[: j + 1, j] = 1.0 / norm
        mat[j + 1, j] = -(j + 1.0) / norm
    return mat


class ZeroMeanSoftmaxGenerator(nn.Module):
    """Gauge-fixed multiplicative generator ``eta_p(h) = alpha_p(u) * h_{i_p}``.

    Uses ``P - 1`` independent real parameters ``u`` mapped through the
    orthonormal zero-sum basis ``B`` to logits ``z = B @ u`` (``sum(z) = 0``)
    and positive mean-1 channel weights ``alpha = P * softmax(z)``.
    At ``u = 0``, ``alpha = (1, ..., 1)`` recovers exact MKU.
    """

    basis: torch.Tensor
    off_diagonal_indices: torch.Tensor

    def __init__(
        self,
        system: TorchCUTSystem,
        *,
        initial_u: Sequence[float] | torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        p = system.num_generators
        basis = orthonormal_zero_sum_basis(p, device=system.device, dtype=DEFAULT_DTYPE)
        self.register_buffer("basis", basis)
        self.register_buffer("off_diagonal_indices", system.off_diagonal_indices.clone())

        if initial_u is None:
            u_init = torch.zeros(p - 1, dtype=DEFAULT_DTYPE, device=system.device)
        else:
            u_init = torch.as_tensor(initial_u, dtype=DEFAULT_DTYPE, device=system.device).clone()
            if u_init.shape != (p - 1,):
                raise ValueError(f"initial_u must have shape {(p - 1,)}, got {tuple(u_init.shape)}.")
        self.u = nn.Parameter(u_init)

    @property
    def num_generators(self) -> int:
        return int(self.basis.shape[0])

    def logits(self) -> torch.Tensor:
        """Zero-mean logits ``z = B @ u`` of shape ``(P,)``."""
        return torch.matmul(self.basis, self.u)

    def alpha(self) -> torch.Tensor:
        """Positive mean-1 weights ``alpha = P * softmax(B @ u)`` of shape ``(P,)``."""
        return float(self.num_generators) * torch.softmax(self.logits(), dim=-1)

    def forward(self, h: torch.Tensor, ell: torch.Tensor | float = 0.0) -> torch.Tensor:
        """Compute ``eta_p(h) = alpha_p * h[..., i_p]`` preserving autograd."""
        del ell
        return self.alpha() * h.index_select(-1, self.off_diagonal_indices)


@dataclass(frozen=True)
class TrackAConfig:
    """Configuration for Track A unsupervised convergence optimization."""

    g: float = 0.5
    omega: float = 1.0
    dt: float = 5e-3
    n_steps: int = 200
    w_final: float = 1.0
    w_traj: float = 0.1
    lambda_reg: float = 0.0
    objective_mode: str = "linear"
    log_eps: float = 1e-30
    optimizer: str = "lbfgs"
    max_iters: int = 30
    lr: float = 0.5
    grad_tol: float = 1e-10
    div_limit: float = 1e2


@dataclass(frozen=True)
class TrackAHistoryEntry:
    """Single logged optimization iteration."""

    iteration: int
    loss: float
    rod_final: float
    alpha: tuple[float, ...]
    u: tuple[float, ...]
    grad_norm_inf: float


@dataclass(frozen=True)
class TrackAOptimizationResult:
    """Structured result of a Track A optimization run."""

    config: TrackAConfig
    initial_loss: float
    final_loss: float
    initial_rod_final: float
    optimized_rod_final: float
    optimized_u: tuple[float, ...]
    optimized_alpha: tuple[float, ...]
    converged: bool
    status_message: str
    history: tuple[TrackAHistoryEntry, ...]


@dataclass(frozen=True)
class LongTimeValidationResult:
    """No-grad long-time RK4 validation summary for a fixed ``alpha``."""

    alpha: tuple[float, ...]
    dt: float
    l_max: float
    n_steps: int
    finite: bool
    diverged: bool
    rod_checkpoints: dict[float, float]
    per_channel_abs_at_l1: tuple[float, ...]
    per_channel_abs_final: tuple[float, ...]
    l_conv_1e6: float | None
    l_conv_1e8: float | None
    final_energies: tuple[float, ...]


def compute_track_a_loss(
    system: TorchCUTSystem,
    h0: torch.Tensor,
    alpha: torch.Tensor,
    *,
    dt: float,
    n_steps: int,
    w_final: float = 1.0,
    w_traj: float = 0.1,
    lambda_reg: float = 0.0,
    objective_mode: str = "linear",
    log_eps: float = 1e-30,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute dimensionless scale-invariant Track A convergence loss.

    Returns ``(loss, h_final)`` both preserving the PyTorch autograd graph.

    Supported ``objective_mode`` values:
    - ``"linear"`` (baseline):
        J_lin(alpha) = w_final * ROD_w^2(h_M) / ROD_w^2(h_0)
                     + w_traj  * (1 / M) * sum_{n=1}^M ROD_w^2(h_n) / ROD_w^2(h_0)
                     + lambda_reg * mean((alpha - 1)^2)
    - ``"log"`` (safeguarded logarithmic ROD objective):
        J_log(alpha) = w_final * log((ROD_w^2(h_M) + eps) / (ROD_w^2(h_0) + eps))
                     + w_traj  * (1 / M) * sum_{n=1}^M log((ROD_w^2(h_n) + eps) / (ROD_w^2(h_0) + eps))
                     + lambda_reg * mean((alpha - 1)^2)
    """
    mode = objective_mode.strip().lower()
    if mode not in ("linear", "log"):
        raise ValueError(
            f"Unsupported objective_mode {objective_mode!r}; expected 'linear' or 'log'."
        )
    if mode == "log" and (not math.isfinite(log_eps) or log_eps <= 0.0):
        raise ValueError(f"log_eps must be finite and > 0 for log mode, got {log_eps!r}.")

    rod0_sq = compute_rod_squared_weighted_torch(system, h0)
    if float(rod0_sq.detach().cpu().item()) == 0.0:
        raise ValueError("Initial state h0 has zero off-diagonal ROD; nothing to optimize.")

    def gen(y: torch.Tensor, ell: torch.Tensor) -> torch.Tensor:
        del ell
        return alpha * y.index_select(-1, system.off_diagonal_indices)

    need_traj = w_traj != 0.0
    _, out = integrate_rk4_torch(
        system, h0, dt=dt, n_steps=n_steps, generator_fn=gen, return_trajectory=need_traj
    )

    if need_traj:
        h_final = out[-1]
        rod_sq_all = compute_rod_squared_weighted_torch(system, out[1:])
        rod_final_sq = rod_sq_all[-1]
        if mode == "linear":
            final_term = rod_final_sq / rod0_sq
            traj_term = torch.mean(rod_sq_all) / rod0_sq
        else:
            eps_t = torch.tensor(float(log_eps), dtype=DEFAULT_DTYPE, device=h0.device)
            log_denom = torch.log(rod0_sq + eps_t)
            final_term = torch.log(rod_final_sq + eps_t) - log_denom
            traj_term = torch.mean(torch.log(rod_sq_all + eps_t) - log_denom)
    else:
        h_final = out
        rod_final_sq = compute_rod_squared_weighted_torch(system, h_final)
        traj_term = torch.zeros((), dtype=DEFAULT_DTYPE, device=h0.device)
        if mode == "linear":
            final_term = rod_final_sq / rod0_sq
        else:
            eps_t = torch.tensor(float(log_eps), dtype=DEFAULT_DTYPE, device=h0.device)
            final_term = torch.log(rod_final_sq + eps_t) - torch.log(rod0_sq + eps_t)

    ones = torch.ones_like(alpha)
    reg_term = torch.mean((alpha - ones) ** 2)

    loss = float(w_final) * final_term + float(w_traj) * traj_term + float(lambda_reg) * reg_term
    return loss, h_final


def optimize_track_a(
    system: TorchCUTSystem,
    config: TrackAConfig,
    *,
    initial_u: Sequence[float] | torch.Tensor | None = None,
) -> TrackAOptimizationResult:
    """Optimize ``u in R^{P-1}`` for Track A starting from ``initial_u`` (default: exact MKU ``u = 0``)."""
    h0 = system.initial_coefficients(g=config.g, omega=config.omega)
    gen_module = ZeroMeanSoftmaxGenerator(system, initial_u=initial_u)

    # Evaluate exact baseline at initial_u
    loss0, h_fin0 = compute_track_a_loss(
        system,
        h0,
        gen_module.alpha(),
        dt=config.dt,
        n_steps=config.n_steps,
        w_final=config.w_final,
        w_traj=config.w_traj,
        lambda_reg=config.lambda_reg,
        objective_mode=config.objective_mode,
        log_eps=config.log_eps,
    )
    loss0.backward()
    assert gen_module.u.grad is not None
    init_grad_inf = float(torch.max(torch.abs(gen_module.u.grad)).detach().cpu().item())
    init_loss_val = float(loss0.detach().cpu().item())
    init_rod_val = float(compute_rod_weighted_torch(system, h_fin0).detach().cpu().item())

    history: list[TrackAHistoryEntry] = [
        TrackAHistoryEntry(
            iteration=0,
            loss=init_loss_val,
            rod_final=init_rod_val,
            alpha=tuple(float(x) for x in gen_module.alpha().detach().cpu().tolist()),
            u=tuple(float(x) for x in gen_module.u.detach().cpu().tolist()),
            grad_norm_inf=init_grad_inf,
        )
    ]

    opt_name = config.optimizer.strip().lower()
    converged = False
    status_msg = "max_iters_reached"

    if opt_name == "lbfgs":
        optimizer = torch.optim.LBFGS(
            [gen_module.u],
            lr=config.lr,
            max_iter=1,
            history_size=10,
            tolerance_grad=config.grad_tol,
            tolerance_change=1e-16,
            line_search_fn="strong_wolfe",
        )
    elif opt_name == "adam":
        optimizer = torch.optim.Adam([gen_module.u], lr=config.lr)
    else:
        raise ValueError(f"Unsupported optimizer {config.optimizer!r}; expected 'lbfgs' or 'adam'.")

    stagnant_steps = 0
    for it in range(1, config.max_iters + 1):
        last_rod_val = math.nan
        unstable = False

        def closure() -> torch.Tensor:
            nonlocal last_rod_val, unstable
            optimizer.zero_grad()
            loss, h_fin = compute_track_a_loss(
                system,
                h0,
                gen_module.alpha(),
                dt=config.dt,
                n_steps=config.n_steps,
                w_final=config.w_final,
                w_traj=config.w_traj,
                lambda_reg=config.lambda_reg,
                objective_mode=config.objective_mode,
                log_eps=config.log_eps,
            )
            rod_val = float(compute_rod_weighted_torch(system, h_fin).detach().cpu().item())
            last_rod_val = rod_val
            if (not torch.isfinite(loss)) or (not math.isfinite(rod_val)) or rod_val > config.div_limit:
                unstable = True
                return torch.tensor(float("inf"), dtype=DEFAULT_DTYPE, device=h0.device)
            loss.backward()
            return loss

        prev_u = gen_module.u.detach().clone()
        loss_tensor = optimizer.step(closure)

        # Re-evaluate cleanly at accepted u to log exact loss, ROD, and grad norm
        optimizer.zero_grad()
        eval_loss, eval_h_fin = compute_track_a_loss(
            system,
            h0,
            gen_module.alpha(),
            dt=config.dt,
            n_steps=config.n_steps,
            w_final=config.w_final,
            w_traj=config.w_traj,
            lambda_reg=config.lambda_reg,
            objective_mode=config.objective_mode,
            log_eps=config.log_eps,
        )
        cur_rod = float(compute_rod_weighted_torch(system, eval_h_fin).detach().cpu().item())

        if (
            (loss_tensor is None)
            or (not torch.isfinite(eval_loss))
            or (not math.isfinite(cur_rod))
            or cur_rod > config.div_limit
        ):
            with torch.no_grad():
                gen_module.u.copy_(prev_u)
            status_msg = f"stopped_unstable_at_iter_{it}"
            break

        step_delta = float(torch.max(torch.abs(gen_module.u.detach() - prev_u)).cpu().item())
        eval_loss.backward()
        assert gen_module.u.grad is not None
        grad_inf = float(torch.max(torch.abs(gen_module.u.grad)).detach().cpu().item())
        cur_loss = float(eval_loss.detach().cpu().item())

        history.append(
            TrackAHistoryEntry(
                iteration=it,
                loss=cur_loss,
                rod_final=cur_rod,
                alpha=tuple(float(x) for x in gen_module.alpha().detach().cpu().tolist()),
                u=tuple(float(x) for x in gen_module.u.detach().cpu().tolist()),
                grad_norm_inf=grad_inf,
            )
        )

        if grad_inf < config.grad_tol:
            converged = True
            status_msg = f"grad_tol_reached_at_iter_{it}"
            break

        if opt_name == "lbfgs" and step_delta == 0.0:
            stagnant_steps += 1
            optimizer.state.clear()
            if stagnant_steps >= 2:
                status_msg = f"stagnated_zero_step_at_iter_{it}"
                break
        else:
            stagnant_steps = 0

    final_entry = history[-1]
    return TrackAOptimizationResult(
        config=config,
        initial_loss=init_loss_val,
        final_loss=final_entry.loss,
        initial_rod_final=init_rod_val,
        optimized_rod_final=final_entry.rod_final,
        optimized_u=final_entry.u,
        optimized_alpha=final_entry.alpha,
        converged=converged,
        status_message=status_msg,
        history=tuple(history),
    )


def validate_long_time_no_grad(
    system: TorchCUTSystem,
    alpha: Sequence[float] | torch.Tensor,
    *,
    g: float = 0.5,
    omega: float = 1.0,
    dt: float = 1e-3,
    l_max: float = 10.0,
    checkpoints: Sequence[float] = (0.0, 0.5, 1.0, 2.0, 5.0, 10.0),
    div_limit: float = 1e2,
    levels: Sequence[int] = (0, 1, 2),
) -> LongTimeValidationResult:
    """Run a long-time RK4 validation under ``torch.no_grad()`` (zero autograd graph)."""
    n_steps = int(round(l_max / dt))
    alpha_t = torch.as_tensor(alpha, dtype=DEFAULT_DTYPE, device=system.device)
    checkpoint_steps = {int(round(ell / dt)): float(ell) for ell in checkpoints}
    step_l1 = int(round(1.0 / dt))

    def gen(y: torch.Tensor, ell: torch.Tensor) -> torch.Tensor:
        del ell
        return alpha_t * y.index_select(-1, system.off_diagonal_indices)

    rod_ckpts: dict[float, float] = {}
    per_chan_l1: tuple[float, ...] = ()
    l_conv_1e6: float | None = None
    l_conv_1e8: float | None = None
    finite = True
    diverged = False

    with torch.no_grad():
        y = system.initial_coefficients(g=g, omega=omega)
        dt_t = torch.tensor(float(dt), dtype=DEFAULT_DTYPE, device=system.device)

        rod0 = float(compute_rod_weighted_torch(system, y).cpu().item())
        if 0 in checkpoint_steps:
            rod_ckpts[checkpoint_steps[0]] = rod0

        for step in range(1, n_steps + 1):
            ell_val = (step - 1) * dt
            y = rk4_step_torch(system, y, ell_val, dt_t, generator_fn=gen)
            if not bool(torch.all(torch.isfinite(y)).cpu().item()):
                finite = False
                diverged = True
                break
            rod_val = float(compute_rod_weighted_torch(system, y).cpu().item())
            if (not math.isfinite(rod_val)) or rod_val > div_limit:
                diverged = True
                break
            cur_ell = step * dt
            if l_conv_1e6 is None and rod_val < 1e-6:
                l_conv_1e6 = cur_ell
            if l_conv_1e8 is None and rod_val < 1e-8:
                l_conv_1e8 = cur_ell
            if step == step_l1:
                off = torch.abs(y.index_select(-1, system.off_diagonal_indices))
                per_chan_l1 = tuple(float(x) for x in off.cpu().tolist())
            if step in checkpoint_steps:
                rod_ckpts[checkpoint_steps[step]] = rod_val

        off_fin = torch.abs(y.index_select(-1, system.off_diagonal_indices))
        per_chan_fin = tuple(float(x) for x in off_fin.cpu().tolist())
        e_fin = compute_diagonal_energies_torch(system, y, levels)
        final_energies = tuple(float(x) for x in e_fin.cpu().tolist())

    return LongTimeValidationResult(
        alpha=tuple(float(x) for x in alpha_t.cpu().tolist()),
        dt=dt,
        l_max=l_max,
        n_steps=n_steps,
        finite=finite,
        diverged=diverged,
        rod_checkpoints=rod_ckpts,
        per_channel_abs_at_l1=per_chan_l1,
        per_channel_abs_final=per_chan_fin,
        l_conv_1e6=l_conv_1e6,
        l_conv_1e8=l_conv_1e8,
        final_energies=final_energies,
    )
