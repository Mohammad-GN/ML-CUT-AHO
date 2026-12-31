"""Pure-NumPy float64 reference definitions of all six Stage 1 CUT generators.

Objective 1 — Full Diagonalization (residual R_full = ||H_od||_F / ||H(0)||_F):
  1. mku          : eta_{mu,nu} = sgn(mu - nu) H_{mu,nu}
  2. wegner       : eta_{mu,nu} = (H_{mu,mu} - H_{nu,nu}) H_{mu,nu}
  3. swm_cut      : eta_{mu,nu} = phi * tanh((H_{mu,mu} - H_{nu,nu}) / delta) H_{mu,nu}

Objective 2 — Fixed-Projector Block Decoupling (R_target = ||P H Q||_F / ||H(0)||_F):
  4. block_wegner : eta_{PP}=eta_{QQ}=0, eta_{PQ} = H_{PP} H_{PQ} - H_{PQ} H_{QQ}
  5. block_swm    : eta_{PP}=eta_{QQ}=0,
                    eta~_{a,alpha} = phi * tanh((lam_a^(P) - lam_alpha^(Q)) / delta) H~_{a,alpha}
  6. fixed_sign_pq: eta_{PP}=eta_{QQ}=0, eta_{PQ} = -H_{PQ}, eta_{QP} = +H_{QP}
                    (i.e. eta = Q H P - P H Q)

All generators produce real skew-symmetric matrices (eta^T = -eta, i.e.,
anti-Hermitian eta^dag = -eta) for real symmetric Hamiltonians H^T = H.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


FULL_GENERATORS: tuple[str, ...] = ("mku", "wegner", "swm_cut")
BLOCK_GENERATORS: tuple[str, ...] = ("block_wegner", "block_swm", "fixed_sign_pq")
ALL_GENERATORS: tuple[str, ...] = FULL_GENERATORS + BLOCK_GENERATORS


def generator_objective(name: str) -> str:
    """Return 'full' for Objective 1 or 'block' for Objective 2."""
    if name in FULL_GENERATORS:
        return "full"
    if name in BLOCK_GENERATORS:
        return "block"
    raise ValueError(f"Unknown generator {name!r}. Valid: {ALL_GENERATORS}.")


@dataclass(frozen=True)
class GeneratorSpec:
    """Parameter specification for a Stage 1 matrix-space CUT generator."""

    name: str
    phi: float = 1.0
    delta: float = 1.0

    def __post_init__(self) -> None:
        generator_objective(self.name)
        if self.phi <= 0.0 or not np.isfinite(self.phi):
            raise ValueError(f"phi must be finite and > 0, got {self.phi}.")
        if self.delta <= 0.0 or not np.isfinite(self.delta):
            raise ValueError(f"delta must be finite and > 0, got {self.delta}.")

    @property
    def objective(self) -> str:
        return generator_objective(self.name)


# ---------------------------------------------------------------------------
# Objective 1: Full-diagonalization generators
# ---------------------------------------------------------------------------

def generator_mku(h: np.ndarray) -> np.ndarray:
    """Exact matrix-space MKU (Mielke-Knetter-Uhrig) generator."""
    n = h.shape[0]
    idx = np.arange(n)
    sgn = np.sign(idx[:, None] - idx[None, :]).astype(np.float64)
    return sgn * h


def generator_wegner(h: np.ndarray) -> np.ndarray:
    """Exact matrix-space Wegner generator eta = [H_d, H]."""
    d = np.diag(h)
    return (d[:, None] - d[None, :]) * h


def generator_swm_cut(
    h: np.ndarray, phi: float = 1.0, delta: float = 1.0
) -> np.ndarray:
    """Exact matrix-space transition-resolved SWM-CUT generator."""
    d = np.diag(h)
    return float(phi) * np.tanh((d[:, None] - d[None, :]) / float(delta)) * h


# ---------------------------------------------------------------------------
# Objective 2: Fixed-projector block-decoupling generators
# ---------------------------------------------------------------------------

def _validate_p_dim(h: np.ndarray, p_dim: int) -> None:
    n = h.shape[0]
    if p_dim < 0 or p_dim > n:
        raise ValueError(f"p_dim={p_dim} out of range [0, {n}].")


def generator_block_wegner(h: np.ndarray, p_dim: int) -> np.ndarray:
    """Exact matrix-space Block-Wegner generator eta = [H_bd, H_off]."""
    _validate_p_dim(h, p_dim)
    eta = np.zeros_like(h, dtype=np.float64)
    if p_dim == 0 or p_dim == h.shape[0]:
        return eta
    hpp = h[:p_dim, :p_dim]
    hpq = h[:p_dim, p_dim:]
    hqq = h[p_dim:, p_dim:]
    eta_pq = hpp @ hpq - hpq @ hqq
    eta[:p_dim, p_dim:] = eta_pq
    eta[p_dim:, :p_dim] = -eta_pq.T
    return eta


def generator_block_swm(
    h: np.ndarray,
    p_dim: int,
    phi: float = 1.0,
    delta: float = 1.0,
    return_spectra: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact matrix-space Block-SWM generator.

    Diagonalizes H_PP = U_P Lambda_P U_P^T and H_QQ = U_Q Lambda_Q U_Q^T,
    then sets eta~_{a,alpha} = phi * tanh((lam_a - lam_alpha) / delta) * H~_{a,alpha}.
    """
    _validate_p_dim(h, p_dim)
    eta = np.zeros_like(h, dtype=np.float64)
    if p_dim == 0 or p_dim == h.shape[0]:
        if return_spectra:
            ep = np.linalg.eigvalsh(h[:p_dim, :p_dim]) if p_dim > 0 else np.empty(0)
            eq = np.linalg.eigvalsh(h[p_dim:, p_dim:]) if p_dim < h.shape[0] else np.empty(0)
            return eta, ep, eq, np.empty((p_dim, h.shape[0] - p_dim))
        return eta

    hpp = h[:p_dim, :p_dim]
    hpq = h[:p_dim, p_dim:]
    hqq = h[p_dim:, p_dim:]
    ep, up = np.linalg.eigh(hpp)
    eq, uq = np.linalg.eigh(hqq)
    hpq_tilde = up.T @ hpq @ uq
    dlam = ep[:, None] - eq[None, :]
    eta_pq_tilde = float(phi) * np.tanh(dlam / float(delta)) * hpq_tilde
    eta_pq = up @ eta_pq_tilde @ uq.T
    eta[:p_dim, p_dim:] = eta_pq
    eta[p_dim:, :p_dim] = -eta_pq.T
    if return_spectra:
        return eta, ep, eq, hpq_tilde
    return eta


def generator_fixed_sign_pq(h: np.ndarray, p_dim: int) -> np.ndarray:
    """Fixed-sign block generator eta_{P:Q} = Q H P - P H Q.

    Note: for H_PQ in the upper-right block, (Q H P - P H Q)_{PQ} = -H_{PQ}
    and (Q H P - P H Q)_{QP} = +H_{QP}. This damps P-Q pairs with
    lam_alpha^(Q) > lam_a^(P) and ANTI-damps inverted pairs with
    lam_alpha^(Q) < lam_a^(P).
    """
    _validate_p_dim(h, p_dim)
    eta = np.zeros_like(h, dtype=np.float64)
    if p_dim == 0 or p_dim == h.shape[0]:
        return eta
    hpq = h[:p_dim, p_dim:]
    eta[:p_dim, p_dim:] = -hpq
    eta[p_dim:, :p_dim] = hpq.T
    return eta


def compute_generator(
    h: np.ndarray, spec: GeneratorSpec, p_dim: int = 3
) -> np.ndarray:
    """Dispatch generator computation from ``spec``."""
    name = spec.name
    if name == "mku":
        return generator_mku(h)
    if name == "wegner":
        return generator_wegner(h)
    if name == "swm_cut":
        return generator_swm_cut(h, phi=spec.phi, delta=spec.delta)
    if name == "block_wegner":
        return generator_block_wegner(h, p_dim=p_dim)
    if name == "block_swm":
        return generator_block_swm(h, p_dim=p_dim, phi=spec.phi, delta=spec.delta)
    if name == "fixed_sign_pq":
        return generator_fixed_sign_pq(h, p_dim=p_dim)
    raise ValueError(f"Unknown generator {name!r}.")


# ---------------------------------------------------------------------------
# Commutator RHS and exact matrix-space Lyapunov identity verification
# ---------------------------------------------------------------------------

def commutator_rhs(eta: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Exact commutator [eta, H] = eta H - H eta."""
    return eta @ h - h @ eta


def commutator_rhs_sym(eta: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Symmetric commutator [eta, H] = (eta H) + (eta H)^T for eta^T=-eta, H^T=H."""
    a = eta @ h
    return a + a.T


def verify_lyapunov_full(
    h: np.ndarray, eta: np.ndarray, spec: GeneratorSpec | None = None
) -> dict[str, Any]:
    """Verify d/dl (1/2 ||H_od||_F^2) = Tr(H_od [eta, H]) = -sum dE_{mu,nu} H_{mu,nu} eta_{mu,nu}."""
    rhs = commutator_rhs(eta, h)
    h_od = h.copy()
    np.fill_diagonal(h_od, 0.0)
    # Direct derivative: sum_{mu,nu} H_od[mu,nu] * rhs[mu,nu]
    direct = float(np.sum(h_od * rhs))
    d = np.diag(h)
    de = d[:, None] - d[None, :]
    # Exact identity from Tr([H_d, H] eta) = -sum dE_{mu,nu} H_{mu,nu} eta_{mu,nu}
    # For real matrices, (H_od * eta^T) = -(H_od * eta).
    identity = float(-np.sum(de * h * eta))

    out: dict[str, Any] = {
        "direct_deriv": direct,
        "identity_rhs": identity,
        "abs_error": abs(direct - identity),
        "rel_error": abs(direct - identity) / max(1.0, abs(identity)),
        "is_non_increasing": bool(direct <= 1e-14 * max(1.0, abs(direct))),
    }

    if spec is not None and spec.objective == "full":
        if spec.name == "swm_cut":
            closed = float(
                -np.sum(
                    spec.phi
                    * de
                    * np.tanh(de / spec.delta)
                    * (h_od * h_od)
                )
            )
        elif spec.name == "wegner":
            closed = float(-np.sum((de * de) * (h_od * h_od)))
        else:  # mku
            n = h.shape[0]
            idx = np.arange(n)
            sgn = np.sign(idx[:, None] - idx[None, :]).astype(np.float64)
            closed = float(-np.sum(de * sgn * (h_od * h_od)))
        out["closed_form"] = closed
        out["closed_form_abs_error"] = abs(direct - closed)
        out["closed_form_rel_error"] = abs(direct - closed) / max(1.0, abs(closed))
    return out


def verify_lyapunov_block(
    h: np.ndarray,
    eta: np.ndarray,
    p_dim: int,
    spec: GeneratorSpec | None = None,
) -> dict[str, Any]:
    """Verify d/dl ||H_PQ||_F^2 = 2 Tr(H_PQ^T [eta, H]_PQ) = -2 sum dlam H~_PQ eta~_PQ."""
    _validate_p_dim(h, p_dim)
    rhs = commutator_rhs(eta, h)
    hpq = h[:p_dim, p_dim:]
    direct = float(2.0 * np.sum(hpq * rhs[:p_dim, p_dim:]))

    ep, up = np.linalg.eigh(h[:p_dim, :p_dim])
    eq, uq = np.linalg.eigh(h[p_dim:, p_dim:])
    hpq_t = up.T @ hpq @ uq
    eta_pq_t = up.T @ eta[:p_dim, p_dim:] @ uq
    dlam = ep[:, None] - eq[None, :]
    identity = float(-2.0 * np.sum(dlam * hpq_t * eta_pq_t))

    out: dict[str, Any] = {
        "direct_deriv": direct,
        "identity_rhs": identity,
        "abs_error": abs(direct - identity),
        "rel_error": abs(direct - identity) / max(1.0, abs(identity)),
        "is_non_increasing": bool(direct <= 1e-14 * max(1.0, abs(direct))),
    }

    if spec is not None and spec.objective == "block":
        if spec.name == "block_swm":
            closed = float(
                -2.0
                * np.sum(
                    spec.phi
                    * dlam
                    * np.tanh(dlam / spec.delta)
                    * (hpq_t * hpq_t)
                )
            )
        elif spec.name == "block_wegner":
            closed = float(-2.0 * np.sum((dlam * dlam) * (hpq_t * hpq_t)))
        else:  # fixed_sign_pq: eta_{PQ} = -H_{PQ} => d/dl ||H_PQ||_F^2 = +2 sum dlam |H~|^2
            # Because dlam = lam_P - lam_Q, lam_Q > lam_P => dlam < 0 => damped;
            # lam_Q < lam_P => dlam > 0 => ANTI-damped!
            closed = float(2.0 * np.sum(dlam * (hpq_t * hpq_t)))
        out["closed_form"] = closed
        out["closed_form_abs_error"] = abs(direct - closed)
        out["closed_form_rel_error"] = abs(direct - closed) / max(1.0, abs(closed))
    return out
