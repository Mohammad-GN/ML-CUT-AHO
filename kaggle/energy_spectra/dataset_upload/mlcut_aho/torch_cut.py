"""Device-independent, differentiable PyTorch implementation of tensor-based CUT.

Implements the two-stage flow equation in ``torch.float64``:

    dh_k / dl = sum_{p, c} D_tilde[k, p, c] * eta_p(h, l) * h_c

using the exact commutator tensor and basis metadata exported by Milestone 1.
All fixed numerical tensors are registered as ``nn.Module`` buffers so the
system moves cleanly between CPU and CUDA via ``.to(device)`` with no hardcoded
device assumptions and full PyTorch autograd compatibility.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Sequence

import torch
from torch import nn

from mlcut_aho.data import ExportedCUTSystem, load_exported_system

DEFAULT_DTYPE: torch.dtype = torch.float64

TorchGeneratorFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def resolve_device(device: str | torch.device | None = "auto") -> torch.device:
    """Resolve and validate a PyTorch execution device.

    Parameters
    ----------
    device:
        - ``"auto"`` or ``None``: selects ``cuda`` if ``torch.cuda.is_available()``,
          otherwise ``cpu``.
        - ``"cpu"``: selects CPU.
        - ``"cuda"`` or ``"cuda:<index>"``: explicitly requests CUDA; raises
          ``RuntimeError`` if CUDA is unavailable (never silently falls back).
        - ``torch.device``: validated against CUDA availability if ``type == "cuda"``.
    """
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if isinstance(device, torch.device):
        resolved = device
    elif isinstance(device, str):
        norm = device.strip().lower()
        if norm == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            resolved = torch.device(norm)
        except (RuntimeError, ValueError) as exc:
            raise ValueError(
                f"Invalid device specification {device!r}. "
                f"Expected 'auto', 'cpu', 'cuda', or 'cuda:<index>'."
            ) from exc
    else:
        raise TypeError(
            f"device must be str, torch.device, or None; got {type(device).__name__}."
        )

    if resolved.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"CUDA device {str(resolved)!r} was explicitly requested, but CUDA is not "
                f"available in this PyTorch environment. Use device='cpu' or device='auto'."
            )
        if resolved.index is not None:
            count = torch.cuda.device_count()
            if resolved.index < 0 or resolved.index >= count:
                raise RuntimeError(
                    f"Requested CUDA device index {resolved.index} is out of range "
                    f"(available CUDA devices: {count})."
                )
    return resolved


def _validate_state_tensor(system: TorchCUTSystem, h: torch.Tensor) -> None:
    if h.dtype != DEFAULT_DTYPE:
        raise TypeError(
            f"CUT state tensor must have dtype {DEFAULT_DTYPE}, got {h.dtype}."
        )
    if h.device != system.device:
        raise RuntimeError(
            f"Device mismatch: state tensor is on {h.device}, while TorchCUTSystem "
            f"buffers are on {system.device}. Move both to the same device via .to(device)."
        )
    if h.ndim < 1 or h.shape[-1] != system.num_operators:
        raise ValueError(
            f"Expected state tensor with last dimension {system.num_operators}, "
            f"got shape {tuple(h.shape)}."
        )


class TorchCUTSystem(nn.Module):
    """Differentiable PyTorch container for an exported truncated CUT algebraic system.

    All fixed algebraic tensors are stored via ``register_buffer`` so ``.to(device)``
    transfers the entire system cleanly between CPU and CUDA.
    """

    d_tilde: torch.Tensor
    c0_unit: torch.Tensor
    c1_unit: torch.Tensor
    orbit_weights: torch.Tensor
    off_diagonal_indices: torch.Tensor
    off_diagonal_weights: torch.Tensor
    diagonal_indices: torch.Tensor
    diagonal_orders: torch.Tensor

    def __init__(
        self,
        exported: ExportedCUTSystem,
        *,
        device: str | torch.device | None = "auto",
    ) -> None:
        super().__init__()
        self._metadata = exported.metadata
        self._diagonal_orders_tuple: tuple[int, ...] = tuple(
            int(k) for k in exported.diagonal_orders.tolist()
        )

        self.register_buffer(
            "d_tilde", torch.as_tensor(exported.d_tilde, dtype=DEFAULT_DTYPE)
        )
        self.register_buffer(
            "c0_unit", torch.as_tensor(exported.c0_unit, dtype=DEFAULT_DTYPE)
        )
        self.register_buffer(
            "c1_unit", torch.as_tensor(exported.c1_unit, dtype=DEFAULT_DTYPE)
        )
        self.register_buffer(
            "orbit_weights", torch.as_tensor(exported.orbit_weights, dtype=DEFAULT_DTYPE)
        )
        self.register_buffer(
            "off_diagonal_indices",
            torch.as_tensor(exported.off_diagonal_indices, dtype=torch.int64),
        )
        self.register_buffer(
            "off_diagonal_weights",
            torch.as_tensor(exported.off_diagonal_weights, dtype=DEFAULT_DTYPE),
        )
        self.register_buffer(
            "diagonal_indices",
            torch.as_tensor(exported.diagonal_indices, dtype=torch.int64),
        )
        self.register_buffer(
            "diagonal_orders",
            torch.as_tensor(exported.diagonal_orders, dtype=torch.int64),
        )

        target_device = resolve_device(device)
        self.to(device=target_device)

    @classmethod
    def from_directory(
        cls,
        data_dir: str | Path,
        *,
        device: str | torch.device | None = "auto",
    ) -> TorchCUTSystem:
        """Load exported Milestone 1 artifacts from ``data_dir`` onto ``device``."""
        exported = load_exported_system(data_dir)
        return cls(exported, device=device)

    @property
    def device(self) -> torch.device:
        return self.d_tilde.device

    @property
    def dtype(self) -> torch.dtype:
        return self.d_tilde.dtype

    @property
    def num_operators(self) -> int:
        return int(self.d_tilde.shape[0])

    @property
    def num_generators(self) -> int:
        return int(self.d_tilde.shape[1])

    @property
    def metadata(self):
        return self._metadata

    def initial_coefficients(
        self,
        g: float | Sequence[float] | torch.Tensor,
        omega: float | torch.Tensor = 1.0,
    ) -> torch.Tensor:
        """Construct initial Hamiltonian vector ``h(0)`` in ``float64`` on ``self.device``.

        Supports both scalar ``g`` (output shape ``(N,)``) and batched 1D ``g`` of
        shape ``(B,)`` (output shape ``(B, N)``). Preserves autograd if ``g`` or
        ``omega`` is a differentiable tensor.
        """
        g_t = (
            g.to(device=self.device, dtype=DEFAULT_DTYPE)
            if isinstance(g, torch.Tensor)
            else torch.as_tensor(g, dtype=DEFAULT_DTYPE, device=self.device)
        )
        w_t = (
            omega.to(device=self.device, dtype=DEFAULT_DTYPE)
            if isinstance(omega, torch.Tensor)
            else torch.as_tensor(omega, dtype=DEFAULT_DTYPE, device=self.device)
        )

        if g_t.ndim == 0:
            return self.c0_unit * w_t + self.c1_unit * (g_t / (w_t * w_t))
        if g_t.ndim == 1:
            g_col = g_t.unsqueeze(-1)
            w_col = w_t.unsqueeze(-1) if w_t.ndim == 1 else w_t
            return self.c0_unit.unsqueeze(0) * w_col + self.c1_unit.unsqueeze(0) * (
                g_col / (w_col * w_col)
            )
        raise ValueError(
            f"Coupling g must be a scalar or 1D batch tensor, got shape {tuple(g_t.shape)}."
        )

    def diagonal_energy_matrix(self, levels: Sequence[int]) -> torch.Tensor:
        """Build exact ``float64`` matrix ``M`` of shape ``(len(levels), N_diag)`` on ``self.device``.

        Entry ``M[idx, j] = n! / (n - k_j)!`` if ``k_j <= n`` else ``0.0``, where
        ``n = levels[idx]`` and ``k_j = diagonal_orders[j]``.
        """
        rows: list[list[float]] = []
        for n in levels:
            if isinstance(n, bool) or not isinstance(n, int) or n < 0:
                raise ValueError(f"Fock level must be a non-negative integer, got {n!r}.")
            rows.append(
                [
                    float(math.perm(n, k)) if k <= n else 0.0
                    for k in self._diagonal_orders_tuple
                ]
            )
        return torch.tensor(rows, dtype=DEFAULT_DTYPE, device=self.device)


def evaluate_mku_eta_torch(
    system: TorchCUTSystem,
    h: torch.Tensor,
    ell: torch.Tensor | float = 0.0,
) -> torch.Tensor:
    """Evaluate standard MKU generator coefficients ``eta_p(h) = h[..., i_p]``."""
    del ell  # MKU is autonomous
    _validate_state_tensor(system, h)
    return h.index_select(-1, system.off_diagonal_indices)


def evaluate_tensor_rhs_torch(
    d_tilde: torch.Tensor,
    eta: torch.Tensor,
    h: torch.Tensor,
) -> torch.Tensor:
    """Differentiable contraction ``dh_k/dl = sum_{p,c} D_tilde[k, p, c] * eta_p * h_c``.

    Supports both unbatched ``(N,)`` and batched ``(..., N)`` tensors on any device
    (CPU or CUDA) in ``torch.float64``.
    """
    if d_tilde.dtype != DEFAULT_DTYPE or eta.dtype != DEFAULT_DTYPE or h.dtype != DEFAULT_DTYPE:
        raise TypeError(
            f"All inputs to evaluate_tensor_rhs_torch must have dtype {DEFAULT_DTYPE}; "
            f"got d_tilde={d_tilde.dtype}, eta={eta.dtype}, h={h.dtype}."
        )
    if not (d_tilde.device == eta.device == h.device):
        raise RuntimeError(
            f"Device mismatch in evaluate_tensor_rhs_torch: "
            f"d_tilde={d_tilde.device}, eta={eta.device}, h={h.device}."
        )
    return torch.einsum("kpc,...p,...c->...k", d_tilde, eta, h)


def compute_rod_squared_weighted_torch(
    system: TorchCUTSystem, h: torch.Tensor
) -> torch.Tensor:
    """Smooth differentiable squared orbit-weighted ROD: ``sum_p w_{i_p} * h_{i_p}^2``."""
    _validate_state_tensor(system, h)
    vals = h.index_select(-1, system.off_diagonal_indices)
    return torch.sum(system.off_diagonal_weights * (vals * vals), dim=-1)


def compute_rod_weighted_torch(
    system: TorchCUTSystem, h: torch.Tensor, *, eps: float = 0.0
) -> torch.Tensor:
    """Differentiable orbit-weighted ROD: ``sqrt(sum_p w_{i_p} * h_{i_p}^2 + eps)``."""
    rod_sq = compute_rod_squared_weighted_torch(system, h)
    if eps != 0.0:
        return torch.sqrt(rod_sq + eps)
    return torch.sqrt(rod_sq)


def compute_rod_rep_torch(
    system: TorchCUTSystem, h: torch.Tensor, *, eps: float = 0.0
) -> torch.Tensor:
    """Differentiable representative ROD: ``sqrt(sum_p h_{i_p}^2 + eps)``."""
    _validate_state_tensor(system, h)
    vals = h.index_select(-1, system.off_diagonal_indices)
    rod_sq = torch.sum(vals * vals, dim=-1)
    if eps != 0.0:
        return torch.sqrt(rod_sq + eps)
    return torch.sqrt(rod_sq)


def compute_diagonal_energies_torch(
    system: TorchCUTSystem,
    h: torch.Tensor,
    levels: Sequence[int],
) -> torch.Tensor:
    """Differentiable diagonal Fock energies ``<n| H_eff |n>`` for ``levels``.

    Returns shape ``(..., len(levels))`` in ``torch.float64`` on ``system.device``.
    """
    _validate_state_tensor(system, h)
    h_diag = h.index_select(-1, system.diagonal_indices)
    energy_mat = system.diagonal_energy_matrix(levels)
    return torch.matmul(h_diag, energy_mat.transpose(0, 1))


def rk4_step_torch(
    system: TorchCUTSystem,
    h: torch.Tensor,
    ell: torch.Tensor | float,
    dt: float | torch.Tensor,
    generator_fn: TorchGeneratorFn | None = None,
) -> torch.Tensor:
    """Advance ``dh/dl = [eta(h, l), h]`` by one differentiable classical RK4 step."""
    _validate_state_tensor(system, h)
    gen = (
        generator_fn
        if generator_fn is not None
        else (lambda y, l_val: evaluate_mku_eta_torch(system, y, l_val))
    )

    ell_t = (
        ell.to(device=h.device, dtype=DEFAULT_DTYPE)
        if isinstance(ell, torch.Tensor)
        else torch.tensor(float(ell), dtype=DEFAULT_DTYPE, device=h.device)
    )
    dt_t = (
        dt.to(device=h.device, dtype=DEFAULT_DTYPE)
        if isinstance(dt, torch.Tensor)
        else torch.tensor(float(dt), dtype=DEFAULT_DTYPE, device=h.device)
    )
    half_dt = 0.5 * dt_t
    d_tilde = system.d_tilde

    k1 = evaluate_tensor_rhs_torch(d_tilde, gen(h, ell_t), h)
    y2 = h + half_dt * k1
    k2 = evaluate_tensor_rhs_torch(d_tilde, gen(y2, ell_t + half_dt), y2)
    y3 = h + half_dt * k2
    k3 = evaluate_tensor_rhs_torch(d_tilde, gen(y3, ell_t + half_dt), y3)
    y4 = h + dt_t * k3
    k4 = evaluate_tensor_rhs_torch(d_tilde, gen(y4, ell_t + dt_t), y4)

    return h + (dt_t / 6.0) * (k1 + 2.0 * (k2 + k3) + k4)


def integrate_rk4_torch(
    system: TorchCUTSystem,
    h0: torch.Tensor,
    *,
    dt: float = 1e-3,
    n_steps: int = 100,
    l_start: float = 0.0,
    generator_fn: TorchGeneratorFn | None = None,
    return_trajectory: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Integrate ``dh/dl = [eta(h, l), h]`` using differentiable fixed-step RK4.

    Parameters
    ----------
    system:
        ``TorchCUTSystem`` holding the exact exported buffers on the target device.
    h0:
        Initial state tensor of shape ``(N,)`` or ``(B, N)`` in ``torch.float64``
        on ``system.device``.
    dt:
        Fixed RK4 step size (> 0).
    n_steps:
        Number of RK4 steps (>= 0).
    l_start:
        Initial flow parameter ``l_0``.
    generator_fn:
        Optional callable ``(h, ell) -> eta`` returning shape ``(..., P)``.
        Defaults to the standard MKU generator ``eta_p = h[..., i_p]``.
    return_trajectory:
        If ``False`` (default), returns ``(ell_final, h_final)``.
        If ``True``, returns ``(ell_grid, trajectory)`` where ``trajectory`` has
        shape ``(n_steps + 1, ..., N)`` and preserves the full autograd graph.
    """
    _validate_state_tensor(system, h0)
    if isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps < 0:
        raise ValueError(f"n_steps must be a non-negative integer, got {n_steps!r}.")
    if dt <= 0.0 or not math.isfinite(dt):
        raise ValueError(f"dt must be finite and > 0, got {dt!r}.")

    device = h0.device
    ell_grid = float(l_start) + torch.arange(
        n_steps + 1, dtype=DEFAULT_DTYPE, device=device
    ) * float(dt)
    dt_t = torch.tensor(float(dt), dtype=DEFAULT_DTYPE, device=device)

    y = h0
    states: list[torch.Tensor] | None = [y] if return_trajectory else None

    for step in range(n_steps):
        y = rk4_step_torch(system, y, ell_grid[step], dt_t, generator_fn=generator_fn)
        if states is not None:
            states.append(y)

    if states is not None:
        return ell_grid, torch.stack(states, dim=0)
    return ell_grid[-1], y
