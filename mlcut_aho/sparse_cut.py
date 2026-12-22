"""Stage B: Device-independent sparse PyTorch deepCUT engine and grouped generator weights.

Implements differentiable sparse contraction in ``torch.float64`` for arbitrary
order-truncated deepCUT systems (e.g., ``DeepCUTOrderTruncation(M=4)`` with
``N = 15, P = 9, nnz = 178``):

    dh_k / dl = sum_{e in sparse} val_e * eta_{p_e}(h, l) * h_{c_e}

using registered ``nn.Module`` buffers (CPU and CUDA compatible via ``.to(device)``)
and term-weighted mean-1 grouped generator weights over ``(|Delta n|, O_min)`` classes.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from mlcut_aho.optimize import orthonormal_zero_sum_basis
from mlcut_aho.torch_cut import DEFAULT_DTYPE, resolve_device

SparseGeneratorFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class ExportedSparseCUTSystem:
    """Standalone NumPy container for an exported sparse deepCUT system."""

    num_operators: int
    num_generators: int
    sparse_k: np.ndarray
    sparse_p: np.ndarray
    sparse_c: np.ndarray
    sparse_vals: np.ndarray
    sparse_num: np.ndarray
    sparse_den: np.ndarray
    sparse_pair_orders: np.ndarray
    c0_unit: np.ndarray
    c1_unit: np.ndarray
    orbit_weights: np.ndarray
    min_orders: np.ndarray
    off_diagonal_indices: np.ndarray
    off_diagonal_weights: np.ndarray
    diagonal_indices: np.ndarray
    diagonal_orders: np.ndarray
    monomial_m: np.ndarray
    monomial_n: np.ndarray
    generator_m: np.ndarray
    generator_n: np.ndarray
    generator_min_orders: np.ndarray
    generator_bands: np.ndarray
    generator_group_ids: np.ndarray
    metadata: Mapping[str, Any]

    @property
    def nnz(self) -> int:
        return int(self.sparse_vals.shape[0])

    @property
    def num_groups(self) -> int:
        return int(np.max(self.generator_group_ids) + 1) if self.generator_group_ids.size > 0 else 0


def load_exported_sparse_system(data_dir: str | Path) -> ExportedSparseCUTSystem:
    """Load sparse deepCUT artifacts from ``data_dir`` (NumPy + stdlib only)."""
    root = Path(data_dir)
    tensor_path = root / "commutator_tensor_sparse.npz"
    model_path = root / "model_coefficients.npz"
    meta_path = root / "basis_metadata.json"

    for p in (tensor_path, model_path, meta_path):
        if not p.is_file():
            raise FileNotFoundError(f"Expected sparse exported file not found: {p}")

    with np.load(tensor_path) as t_npz:
        shape = np.array(t_npz["shape"], dtype=np.int64)
        n_ops, n_gen, n_ops_2 = int(shape[0]), int(shape[1]), int(shape[2])
        if n_ops != n_ops_2:
            raise ValueError(f"Expected shape (N, P, N), got {tuple(shape.tolist())}.")
        sparse_k = np.array(t_npz["sparse_k"], dtype=np.int64)
        sparse_p = np.array(t_npz["sparse_p"], dtype=np.int64)
        sparse_c = np.array(t_npz["sparse_c"], dtype=np.int64)
        sparse_vals = np.array(t_npz["sparse_vals"], dtype=np.float64)
        sparse_num = np.array(t_npz["sparse_num"], dtype=np.int64)
        sparse_den = np.array(t_npz["sparse_den"], dtype=np.int64)
        sparse_pair_orders = np.array(t_npz["sparse_pair_orders"], dtype=np.int64)

    with np.load(model_path) as m_npz:
        c0_unit = np.array(m_npz["c0_unit"], dtype=np.float64)
        c1_unit = np.array(m_npz["c1_unit"], dtype=np.float64)
        orbit_weights = np.array(m_npz["orbit_weights"], dtype=np.float64)
        min_orders = np.array(m_npz["min_orders"], dtype=np.int64)
        off_diagonal_indices = np.array(m_npz["off_diagonal_indices"], dtype=np.int64)
        off_diagonal_weights = np.array(m_npz["off_diagonal_weights"], dtype=np.float64)
        diagonal_indices = np.array(m_npz["diagonal_indices"], dtype=np.int64)
        diagonal_orders = np.array(m_npz["diagonal_orders"], dtype=np.int64)
        monomial_m = np.array(m_npz["monomial_m"], dtype=np.int64)
        monomial_n = np.array(m_npz["monomial_n"], dtype=np.int64)
        generator_m = np.array(m_npz["generator_m"], dtype=np.int64)
        generator_n = np.array(m_npz["generator_n"], dtype=np.int64)
        generator_min_orders = np.array(m_npz["generator_min_orders"], dtype=np.int64)
        generator_bands = np.array(m_npz["generator_bands"], dtype=np.int64)
        generator_group_ids = np.array(m_npz["generator_group_ids"], dtype=np.int64)

    with meta_path.open("r", encoding="utf-8") as fh:
        metadata = json.load(fh)

    return ExportedSparseCUTSystem(
        num_operators=n_ops,
        num_generators=n_gen,
        sparse_k=sparse_k,
        sparse_p=sparse_p,
        sparse_c=sparse_c,
        sparse_vals=sparse_vals,
        sparse_num=sparse_num,
        sparse_den=sparse_den,
        sparse_pair_orders=sparse_pair_orders,
        c0_unit=c0_unit,
        c1_unit=c1_unit,
        orbit_weights=orbit_weights,
        min_orders=min_orders,
        off_diagonal_indices=off_diagonal_indices,
        off_diagonal_weights=off_diagonal_weights,
        diagonal_indices=diagonal_indices,
        diagonal_orders=diagonal_orders,
        monomial_m=monomial_m,
        monomial_n=monomial_n,
        generator_m=generator_m,
        generator_n=generator_n,
        generator_min_orders=generator_min_orders,
        generator_bands=generator_bands,
        generator_group_ids=generator_group_ids,
        metadata=metadata,
    )


class TorchSparseCUTSystem(nn.Module):
    """Device-independent ``torch.float64`` sparse deepCUT flow system."""

    sparse_k: torch.Tensor
    sparse_p: torch.Tensor
    sparse_c: torch.Tensor
    sparse_vals: torch.Tensor
    c0_unit: torch.Tensor
    c1_unit: torch.Tensor
    orbit_weights: torch.Tensor
    off_diagonal_indices: torch.Tensor
    off_diagonal_weights: torch.Tensor
    diagonal_indices: torch.Tensor
    diagonal_orders: torch.Tensor
    generator_group_ids: torch.Tensor
    generator_min_orders: torch.Tensor

    def __init__(
        self,
        exported: ExportedSparseCUTSystem,
        *,
        device: str | torch.device | None = "auto",
    ) -> None:
        super().__init__()
        self._num_operators = exported.num_operators
        self._num_generators = exported.num_generators
        self._num_groups = exported.num_groups
        self._metadata = exported.metadata
        self._diagonal_orders_tuple = tuple(int(k) for k in exported.diagonal_orders.tolist())

        self.register_buffer("sparse_k", torch.as_tensor(exported.sparse_k, dtype=torch.int64))
        self.register_buffer("sparse_p", torch.as_tensor(exported.sparse_p, dtype=torch.int64))
        self.register_buffer("sparse_c", torch.as_tensor(exported.sparse_c, dtype=torch.int64))
        self.register_buffer("sparse_vals", torch.as_tensor(exported.sparse_vals, dtype=DEFAULT_DTYPE))
        self.register_buffer("c0_unit", torch.as_tensor(exported.c0_unit, dtype=DEFAULT_DTYPE))
        self.register_buffer("c1_unit", torch.as_tensor(exported.c1_unit, dtype=DEFAULT_DTYPE))
        self.register_buffer("orbit_weights", torch.as_tensor(exported.orbit_weights, dtype=DEFAULT_DTYPE))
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
        self.register_buffer(
            "generator_group_ids",
            torch.as_tensor(exported.generator_group_ids, dtype=torch.int64),
        )
        self.register_buffer(
            "generator_min_orders",
            torch.as_tensor(exported.generator_min_orders, dtype=torch.int64),
        )

        self.to(device=resolve_device(device))

    @classmethod
    def from_directory(
        cls,
        data_dir: str | Path,
        *,
        device: str | torch.device | None = "auto",
    ) -> TorchSparseCUTSystem:
        return cls(load_exported_sparse_system(data_dir), device=device)

    @property
    def device(self) -> torch.device:
        return self.sparse_vals.device

    @property
    def dtype(self) -> torch.dtype:
        return self.sparse_vals.dtype

    @property
    def num_operators(self) -> int:
        return self._num_operators

    @property
    def num_generators(self) -> int:
        return self._num_generators

    @property
    def num_groups(self) -> int:
        return self._num_groups

    @property
    def nnz(self) -> int:
        return int(self.sparse_vals.shape[0])

    @property
    def metadata(self) -> Mapping[str, Any]:
        return self._metadata

    def initial_coefficients(
        self,
        g: float | Sequence[float] | torch.Tensor,
        omega: float | torch.Tensor = 1.0,
    ) -> torch.Tensor:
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
        raise ValueError(f"Coupling g must be scalar or 1D, got shape {tuple(g_t.shape)}.")

    def diagonal_energy_matrix(self, levels: Sequence[int]) -> torch.Tensor:
        rows: list[list[float]] = []
        for n in levels:
            if isinstance(n, bool) or not isinstance(n, int) or n < 0:
                raise ValueError(f"Fock level must be non-negative int, got {n!r}.")
            rows.append(
                [
                    float(math.perm(n, k)) if k <= n else 0.0
                    for k in self._diagonal_orders_tuple
                ]
            )
        return torch.tensor(rows, dtype=DEFAULT_DTYPE, device=self.device)


def _validate_sparse_state(system: TorchSparseCUTSystem, h: torch.Tensor) -> None:
    if h.dtype != DEFAULT_DTYPE:
        raise TypeError(f"State tensor must be {DEFAULT_DTYPE}, got {h.dtype}.")
    if h.device != system.device:
        raise RuntimeError(
            f"Device mismatch: state tensor on {h.device}, system buffers on {system.device}."
        )
    if h.ndim < 1 or h.shape[-1] != system.num_operators:
        raise ValueError(
            f"Expected last dimension {system.num_operators}, got shape {tuple(h.shape)}."
        )


def evaluate_mku_eta_sparse(
    system: TorchSparseCUTSystem,
    h: torch.Tensor,
    ell: torch.Tensor | float = 0.0,
) -> torch.Tensor:
    del ell
    _validate_sparse_state(system, h)
    return h.index_select(-1, system.off_diagonal_indices)


def evaluate_sparse_rhs_torch(
    system: TorchSparseCUTSystem,
    eta: torch.Tensor,
    h: torch.Tensor,
) -> torch.Tensor:
    """Differentiable sparse contraction ``dh_k = sum_e val_e * eta_{p_e} * h_{c_e}``.

    Supports unbatched ``(N,)`` and batched ``(..., N)`` inputs on CPU or CUDA.
    """
    _validate_sparse_state(system, h)
    if eta.dtype != DEFAULT_DTYPE or eta.device != system.device:
        raise RuntimeError(
            f"eta must have dtype={DEFAULT_DTYPE} and device={system.device}; "
            f"got dtype={eta.dtype}, device={eta.device}."
        )
    eta_gather = eta.index_select(-1, system.sparse_p)
    h_gather = h.index_select(-1, system.sparse_c)
    prod = system.sparse_vals * eta_gather * h_gather
    dh = torch.zeros_like(h)
    return dh.index_add(-1, system.sparse_k, prod)


def compute_rod_squared_weighted_sparse(
    system: TorchSparseCUTSystem, h: torch.Tensor
) -> torch.Tensor:
    """Generator-independent squared orbit-weighted off-diagonal residual."""
    _validate_sparse_state(system, h)
    vals = h.index_select(-1, system.off_diagonal_indices)
    return torch.sum(system.off_diagonal_weights * (vals * vals), dim=-1)


def compute_rod_weighted_sparse(
    system: TorchSparseCUTSystem, h: torch.Tensor, *, eps: float = 0.0
) -> torch.Tensor:
    rod_sq = compute_rod_squared_weighted_sparse(system, h)
    return torch.sqrt(rod_sq + eps) if eps != 0.0 else torch.sqrt(rod_sq)


def compute_rod_rep_sparse(
    system: TorchSparseCUTSystem, h: torch.Tensor, *, eps: float = 0.0
) -> torch.Tensor:
    _validate_sparse_state(system, h)
    vals = h.index_select(-1, system.off_diagonal_indices)
    rod_sq = torch.sum(vals * vals, dim=-1)
    return torch.sqrt(rod_sq + eps) if eps != 0.0 else torch.sqrt(rod_sq)


def build_omin_group_ids(
    system: TorchSparseCUTSystem,
) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Build contiguous ``O_min``-only group IDs on ``system.device``.

    All generator terms sharing the same minimal perturbative order ``O_min``
    receive the same group ID irrespective of ``|Delta n|`` (enforcing
    ``alpha_{(2, r)} == alpha_{(4, r)}``).
    """
    unique_orders = sorted({int(x) for x in system.generator_min_orders.detach().cpu().tolist()})
    order_to_gid = {ord_val: gid for gid, ord_val in enumerate(unique_orders)}
    gids = [
        order_to_gid[int(x)] for x in system.generator_min_orders.detach().cpu().tolist()
    ]
    return torch.tensor(gids, dtype=torch.int64, device=system.device), tuple(unique_orders)


def build_diagonal_order_preserving_group_ids(
    system: TorchSparseCUTSystem,
    max_order: int,
) -> tuple[torch.Tensor, tuple[tuple[int, ...], ...]]:
    """Build diagonal-order-preserving group IDs for ``DeepCUTOrderTruncation(M)``.

    On the MKU-closed basis of order ``M``, preserving diagonal energies through
    ``O(g^M)`` requires all generator terms with ``O_min <= max(1, M - 3)`` to
    share a single weight across all bands (eliminating out-of-band terms through
    ``pair_order <= M - 2``), while orders ``M - 2, ..., M`` each form their own
    ``O_min``-only group.

    For ``M = 6``, this produces 4 groups of sizes ``(7, 2, 2, 2)``:
        Group 0: O_min in {1, 2, 3}  (alpha_1 == alpha_2 == alpha_3)
        Group 1: O_min == 4
        Group 2: O_min == 5
        Group 3: O_min == 6
    """
    if max_order < 2:
        raise ValueError(f"max_order must be >= 2, got {max_order}.")
    tie_upto = max(1, int(max_order) - 3)
    orders_list = [int(x) for x in system.generator_min_orders.detach().cpu().tolist()]
    unique_orders = sorted(set(orders_list))

    tied_orders = tuple(o for o in unique_orders if o <= tie_upto)
    free_orders = tuple((o,) for o in unique_orders if o > tie_upto)
    group_specs: tuple[tuple[int, ...], ...] = (tied_orders,) + free_orders

    order_to_gid: dict[int, int] = {}
    for gid, ord_tuple in enumerate(group_specs):
        for o in ord_tuple:
            order_to_gid[o] = gid

    gids = [order_to_gid[o] for o in orders_list]
    return torch.tensor(gids, dtype=torch.int64, device=system.device), group_specs


def compute_per_group_residuals_sparse(
    system: TorchSparseCUTSystem,
    h: torch.Tensor,
    *,
    group_ids: torch.Tensor | None = None,
    num_groups: int | None = None,
) -> torch.Tensor:
    """Compute generator-independent weighted residual norm for each group ``c = 0..C-1``."""
    _validate_sparse_state(system, h)
    gids = system.generator_group_ids if group_ids is None else group_ids.to(device=h.device, dtype=torch.int64)
    c_groups = system.num_groups if num_groups is None else int(num_groups)
    vals = h.index_select(-1, system.off_diagonal_indices)
    w_sq = system.off_diagonal_weights * (vals * vals)
    out_shape = (*h.shape[:-1], c_groups)
    group_sq = torch.zeros(out_shape, dtype=DEFAULT_DTYPE, device=h.device)
    group_sq = group_sq.index_add(-1, gids, w_sq)
    return torch.sqrt(group_sq)


def compute_diagonal_energies_sparse(
    system: TorchSparseCUTSystem, h: torch.Tensor, levels: Sequence[int]
) -> torch.Tensor:
    _validate_sparse_state(system, h)
    h_diag = h.index_select(-1, system.diagonal_indices)
    energy_mat = system.diagonal_energy_matrix(levels)
    return torch.matmul(h_diag, energy_mat.transpose(0, 1))


def rk4_step_sparse_torch(
    system: TorchSparseCUTSystem,
    h: torch.Tensor,
    ell: torch.Tensor | float,
    dt: float | torch.Tensor,
    generator_fn: SparseGeneratorFn | None = None,
) -> torch.Tensor:
    _validate_sparse_state(system, h)
    gen = (
        generator_fn
        if generator_fn is not None
        else (lambda y, l_val: evaluate_mku_eta_sparse(system, y, l_val))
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

    k1 = evaluate_sparse_rhs_torch(system, gen(h, ell_t), h)
    y2 = h + half_dt * k1
    k2 = evaluate_sparse_rhs_torch(system, gen(y2, ell_t + half_dt), y2)
    y3 = h + half_dt * k2
    k3 = evaluate_sparse_rhs_torch(system, gen(y3, ell_t + half_dt), y3)
    y4 = h + dt_t * k3
    k4 = evaluate_sparse_rhs_torch(system, gen(y4, ell_t + dt_t), y4)

    return h + (dt_t / 6.0) * (k1 + 2.0 * (k2 + k3) + k4)


def integrate_rk4_sparse_torch(
    system: TorchSparseCUTSystem,
    h0: torch.Tensor,
    *,
    dt: float = 1e-3,
    n_steps: int = 100,
    l_start: float = 0.0,
    generator_fn: SparseGeneratorFn | None = None,
    return_trajectory: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_sparse_state(system, h0)
    device = h0.device
    ell_grid = float(l_start) + torch.arange(
        n_steps + 1, dtype=DEFAULT_DTYPE, device=device
    ) * float(dt)
    dt_t = torch.tensor(float(dt), dtype=DEFAULT_DTYPE, device=device)

    y = h0
    states: list[torch.Tensor] | None = [y] if return_trajectory else None
    for step in range(n_steps):
        y = rk4_step_sparse_torch(system, y, ell_grid[step], dt_t, generator_fn=generator_fn)
        if states is not None:
            states.append(y)

    if states is not None:
        return ell_grid, torch.stack(states, dim=0)
    return ell_grid[-1], y


class GroupedSoftmaxGenerator(nn.Module):
    """Grouped multiplicative generator with term-weighted mean-1 normalization.

    Maps ``u in R^{C - 1}`` via the orthonormal Helmert zero-sum basis ``B`` to
    group logits ``z = B @ u`` (``sum(z) = 0``), and computes group weights:

        alpha_c = P * exp(z_c) / sum_{c'} (|G_{c'}| * exp(z_{c'})),

    which strictly satisfies:
    - ``alpha_c > 0`` for all groups ``c = 0..C-1``,
    - ``(1 / P) * sum_c |G_c| * alpha_c == (1 / P) * sum_p alpha_{c(p)} == 1.0``,
    - ``u = 0 => alpha_c = 1.0`` for all ``c`` (exact MKU baseline),
    - exact anti-Hermiticity, parity, and diagonal fixed-point preservation.
    """

    basis: torch.Tensor
    group_ids: torch.Tensor
    group_sizes: torch.Tensor
    off_diagonal_indices: torch.Tensor

    def __init__(
        self,
        system: TorchSparseCUTSystem,
        *,
        group_ids: torch.Tensor | None = None,
        initial_u: Sequence[float] | torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        p_total = system.num_generators
        gids = (
            system.generator_group_ids.clone()
            if group_ids is None
            else group_ids.to(device=system.device, dtype=torch.int64).clone()
        )
        if gids.shape != (p_total,):
            raise ValueError(f"group_ids must have shape {(p_total,)}, got {tuple(gids.shape)}.")
        c_groups = int(torch.max(gids).item()) + 1
        if c_groups < 2:
            raise ValueError(f"GroupedSoftmaxGenerator requires >= 2 groups, got {c_groups}.")

        basis = orthonormal_zero_sum_basis(c_groups, device=system.device, dtype=DEFAULT_DTYPE)
        counts = torch.bincount(gids, minlength=c_groups).to(
            dtype=DEFAULT_DTYPE, device=system.device
        )
        if int(torch.sum(counts).item()) != p_total:
            raise RuntimeError("Group sizes do not sum to num_generators.")

        self.register_buffer("basis", basis)
        self.register_buffer("group_ids", gids)
        self.register_buffer("group_sizes", counts)
        self.register_buffer("off_diagonal_indices", system.off_diagonal_indices.clone())
        self._num_generators = p_total
        self._num_groups = c_groups

        if initial_u is None:
            u_init = torch.zeros(c_groups - 1, dtype=DEFAULT_DTYPE, device=system.device)
        else:
            u_init = torch.as_tensor(initial_u, dtype=DEFAULT_DTYPE, device=system.device).clone()
            if u_init.shape != (c_groups - 1,):
                raise ValueError(
                    f"initial_u must have shape {(c_groups - 1,)}, got {tuple(u_init.shape)}."
                )
        self.u = nn.Parameter(u_init)

    @property
    def num_groups(self) -> int:
        return self._num_groups

    @property
    def num_generators(self) -> int:
        return self._num_generators

    def group_logits(self) -> torch.Tensor:
        return torch.matmul(self.basis, self.u)

    def group_alpha(self) -> torch.Tensor:
        """Group weights ``alpha_c`` satisfying ``sum_c |G_c| * alpha_c == P``."""
        z = self.group_logits()
        # Numerically stable shifted exp
        z_shift = z - torch.max(z)
        exp_z = torch.exp(z_shift)
        denom = torch.sum(self.group_sizes * exp_z)
        return float(self._num_generators) * exp_z / denom

    def term_alpha(self) -> torch.Tensor:
        """Per-generator-term weights ``alpha_{c(p)}`` of shape ``(P,)``."""
        return self.group_alpha().index_select(0, self.group_ids)

    def forward(self, h: torch.Tensor, ell: torch.Tensor | float = 0.0) -> torch.Tensor:
        del ell
        return self.term_alpha() * h.index_select(-1, self.off_diagonal_indices)


def compute_sparse_log_rod_loss(
    system: TorchSparseCUTSystem,
    h0: torch.Tensor,
    term_alpha: torch.Tensor,
    *,
    dt: float = 5e-3,
    n_steps: int = 200,
    log_eps: float = 1e-30,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Safeguarded logarithmic generator-independent off-diagonal residual loss."""
    rod0_sq = compute_rod_squared_weighted_sparse(system, h0)
    eps_t = torch.tensor(float(log_eps), dtype=DEFAULT_DTYPE, device=h0.device)

    def gen(y: torch.Tensor, ell: torch.Tensor) -> torch.Tensor:
        del ell
        return term_alpha * y.index_select(-1, system.off_diagonal_indices)

    _, h_final = integrate_rk4_sparse_torch(
        system, h0, dt=dt, n_steps=n_steps, generator_fn=gen, return_trajectory=False
    )
    rod_fin_sq = compute_rod_squared_weighted_sparse(system, h_final)
    loss = torch.log(rod_fin_sq + eps_t) - torch.log(rod0_sq + eps_t)
    return loss, h_final


def compute_sparse_multihorizon_loss(
    system: TorchSparseCUTSystem,
    h0: torch.Tensor,
    term_alpha: torch.Tensor,
    *,
    group_ids: torch.Tensor,
    num_groups: int,
    horizons: Sequence[float] = (1.0, 2.0, 5.0),
    horizon_weights: Sequence[float] | None = None,
    lambda_group: float = 1.0,
    dt: float = 1e-2,
    log_eps: float = 1e-30,
) -> tuple[torch.Tensor, dict[float, torch.Tensor]]:
    """Differentiable multi-horizon log-ROD + per-group concentration objective.

    At each horizon ``ell_m`` in ``horizons``:
        L_tot(ell_m) = log((ROD_w^2(ell_m) + eps) / (ROD_w^2(0) + eps))
        p_c(ell_m)   = (R_c^2(ell_m) + eps / C) / (ROD_w^2(ell_m) + eps)
        L_grp(ell_m) = 0.5 * log(C * sum_c p_c(ell_m)^2)   in [0, 0.5 * log(C)]

    and the scalar objective is:
        J_MH = sum_m w_m * (L_tot(ell_m) + lambda_group * L_grp(ell_m)).
    """
    _validate_sparse_state(system, h0)
    if len(horizons) == 0:
        raise ValueError("horizons must be non-empty.")
    horizons_f = tuple(float(x) for x in horizons)
    if any(x <= 0.0 for x in horizons_f):
        raise ValueError(f"All horizons must be positive, got {horizons_f}.")

    if horizon_weights is None:
        weights_f = tuple(1.0 / len(horizons_f) for _ in horizons_f)
    else:
        if len(horizon_weights) != len(horizons_f):
            raise ValueError("horizon_weights must match length of horizons.")
        w_sum = float(sum(horizon_weights))
        if w_sum <= 0.0:
            raise ValueError("horizon_weights must sum to a positive value.")
        weights_f = tuple(float(w) / w_sum for w in horizon_weights)

    step_map: dict[int, tuple[float, float]] = {}
    max_step = 0
    for ell_m, w_m in zip(horizons_f, weights_f):
        s_float = ell_m / float(dt)
        s_int = int(round(s_float))
        if abs(s_float - s_int) > 1e-9 or s_int < 1:
            raise ValueError(f"Horizon ell={ell_m} is not an exact positive multiple of dt={dt}.")
        step_map[s_int] = (ell_m, w_m)
        if s_int > max_step:
            max_step = s_int

    gids = group_ids.to(device=h0.device, dtype=torch.int64)
    c_groups = int(num_groups)
    rod0_sq = compute_rod_squared_weighted_sparse(system, h0)
    eps_t = torch.tensor(float(log_eps), dtype=DEFAULT_DTYPE, device=h0.device)
    eps_c = eps_t / float(c_groups)
    dt_t = torch.tensor(float(dt), dtype=DEFAULT_DTYPE, device=h0.device)
    log_rod0 = torch.log(rod0_sq + eps_t)

    def gen(y: torch.Tensor, ell: torch.Tensor) -> torch.Tensor:
        del ell
        return term_alpha * y.index_select(-1, system.off_diagonal_indices)

    y = h0
    total_loss = torch.zeros_like(rod0_sq)
    states_at_horizons: dict[float, torch.Tensor] = {}

    for step in range(1, max_step + 1):
        ell_t = torch.tensor(float((step - 1) * dt), dtype=DEFAULT_DTYPE, device=h0.device)
        y = rk4_step_sparse_torch(system, y, ell_t, dt_t, generator_fn=gen)
        if step in step_map:
            ell_m, w_m = step_map[step]
            states_at_horizons[ell_m] = y
            rod_sq = compute_rod_squared_weighted_sparse(system, y)
            l_tot = torch.log(rod_sq + eps_t) - log_rod0

            vals = y.index_select(-1, system.off_diagonal_indices)
            w_sq = system.off_diagonal_weights * (vals * vals)
            group_sq = torch.zeros((*y.shape[:-1], c_groups), dtype=DEFAULT_DTYPE, device=y.device)
            group_sq = group_sq.index_add(-1, gids, w_sq)
            shares = (group_sq + eps_c) / (rod_sq.unsqueeze(-1) + eps_t)
            l_grp = 0.5 * torch.log(float(c_groups) * torch.sum(shares * shares, dim=-1))

            total_loss = total_loss + float(w_m) * (l_tot + float(lambda_group) * l_grp)

    return total_loss, states_at_horizons
