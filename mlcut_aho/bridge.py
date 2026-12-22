"""Read-only exact symbolic-to-numerical export bridge from ``anharmonic_cut``.

Imports the reference ``anharmonic_cut`` package strictly in read-only mode to
construct the closed Hermitian basis {A_k}, the anti-Hermitian generator basis
{B_p}, and the exact rational commutator tensor

    [B_p, A_c] = sum_k D_tilde[k, p, c] * A_k

projected onto the selected truncation basis, and writes NumPy + JSON artifacts
into ``ML_CUT_AHO/data/``.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

DEFAULT_REFERENCE_REPO = Path(__file__).resolve().parents[2] / "anharmonic_cut"


def ensure_reference_importable(reference_repo: Path | None = None) -> Path:
    """Ensure ``anharmonic_cut`` is importable without modifying it."""
    repo = Path(reference_repo) if reference_repo is not None else DEFAULT_REFERENCE_REPO
    if not (repo / "anharmonic_cut").is_dir():
        raise FileNotFoundError(
            f"Reference anharmonic_cut package not found under {repo}."
        )
    repo_str = str(repo)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    return repo


@dataclass(frozen=True)
class ExportSummary:
    """Summary of an exported CUT algebraic dataset."""

    output_dir: Path
    num_operators: int
    num_generators: int
    num_diagonal: int
    nnz_commutator_tensor: int
    tensor_path: Path
    model_path: Path
    metadata_path: Path


def _format_hermitian_label(monomial: Any, orbit_weight: int) -> str:
    if monomial.is_diagonal or orbit_weight == 1:
        return str(monomial)
    return f"{monomial} + {monomial.adjoint()}"


def _format_anti_hermitian_label(monomial: Any) -> str:
    return f"{monomial} - {monomial.adjoint()}"


def export_degree_truncated_mku(
    output_dir: str | Path,
    *,
    max_degree: int = 4,
    reference_repo: Path | None = None,
) -> ExportSummary:
    """Export exact DegreeTruncation(max_degree) MKU algebraic structure.

    Uses ``anharmonic_cut``'s exact bosonic algebra over Q (``fractions.Fraction``)
    with ``HermitianSymmetry``, ``MKUGenerator``, and ``DegreeTruncation(max_degree)``.
    """
    ensure_reference_importable(reference_repo)

    from anharmonic_cut.algebra import CommutatorEngine, HermitianSymmetry
    from anharmonic_cut.flow import FlowEquationBuilder
    from anharmonic_cut.generators import MKUGenerator
    from anharmonic_cut.model import QuarticOscillatorModel
    from anharmonic_cut.truncations import DegreeTruncation

    model = QuarticOscillatorModel(omega=Fraction(1, 1))
    generator = MKUGenerator()
    truncation = DegreeTruncation(max_degree=max_degree)
    symmetry = HermitianSymmetry()
    comm_engine = CommutatorEngine()

    builder = FlowEquationBuilder(commutator_engine=comm_engine)
    system = builder.build(
        model=model,
        generator=generator,
        truncation=truncation,
        symmetry=symmetry,
    )

    n_ops = system.num_operators
    rep_to_index = {op.monomial: op.index for op in system.basis}

    # Inflate exact canonical Hermitian basis {A_k}
    inflated_a = []
    for op in system.basis:
        a_expr = symmetry.inflate(op.monomial)
        if not a_expr.is_hermitian():
            raise RuntimeError(f"Basis operator A_{op.index} ({op.monomial}) is not Hermitian.")
        if not a_expr.has_even_parity():
            raise RuntimeError(f"Basis operator A_{op.index} ({op.monomial}) violates even parity.")
        inflated_a.append(a_expr)

    # Construct exact canonical anti-Hermitian generator basis {B_p}
    # For MKU, active generator operators are all off-diagonal canonical monomials (m > n).
    off_diag_ops = [op for op in system.basis if op.in_generator]
    n_gen = len(off_diag_ops)
    inflated_b = []
    for p, op in enumerate(off_diag_ops):
        if op.monomial.is_diagonal or op.monomial.m <= op.monomial.n:
            raise RuntimeError(
                f"Expected off-diagonal canonical monomial (m > n) for generator index {p}, "
                f"got {op.monomial}."
            )
        b_expr = symmetry.inflate_anti_hermitian(op.monomial)
        if not b_expr.is_anti_hermitian():
            raise RuntimeError(f"Generator basis operator B_{p} is not anti-Hermitian.")
        if not b_expr.has_even_parity():
            raise RuntimeError(f"Generator basis operator B_{p} violates even parity.")
        # Verify exact consistency with MKUGenerator.apply(A_{i_p}) == B_p
        mku_expr = generator.apply(inflated_a[op.index])
        if mku_expr != b_expr:
            raise RuntimeError(
                f"MKUGenerator.apply(A_{op.index}) != B_{p}: {mku_expr} != {b_expr}."
            )
        inflated_b.append(b_expr)

    # Compute exact commutator tensor [B_p, A_c] = sum_k D_tilde[k, p, c] A_k over Q
    d_tilde_frac: list[list[list[Fraction]]] = [
        [[Fraction(0) for _ in range(n_ops)] for _ in range(n_gen)]
        for _ in range(n_ops)
    ]
    sparse_k: list[int] = []
    sparse_p: list[int] = []
    sparse_c: list[int] = []
    sparse_num: list[int] = []
    sparse_den: list[int] = []

    for p, b_expr in enumerate(inflated_b):
        for c, a_expr in enumerate(inflated_a):
            comm = comm_engine.commutator(b_expr, a_expr)
            if comm.is_zero:
                continue
            if not comm.is_hermitian():
                raise RuntimeError(f"Commutator [B_{p}, A_{c}] is not Hermitian.")
            if not comm.has_even_parity():
                raise RuntimeError(f"Commutator [B_{p}, A_{c}] violates even parity.")
            folded = symmetry.fold_expression(comm)
            for rep_k, coeff in sorted(folded.items()):
                k = rep_to_index.get(rep_k)
                if k is None:
                    # Truncated out by DegreeTruncation(max_degree)
                    if rep_k.degree <= max_degree:
                        raise RuntimeError(
                            f"Monomial {rep_k} with degree <= {max_degree} missing from closed basis."
                        )
                    continue
                d_tilde_frac[k][p][c] = coeff
                sparse_k.append(k)
                sparse_p.append(p)
                sparse_c.append(c)
                sparse_num.append(coeff.numerator)
                sparse_den.append(coeff.denominator)

    d_tilde = np.zeros((n_ops, n_gen, n_ops), dtype=np.float64)
    d_tilde_num = np.zeros((n_ops, n_gen, n_ops), dtype=np.int64)
    d_tilde_den = np.ones((n_ops, n_gen, n_ops), dtype=np.int64)
    for k in range(n_ops):
        for p in range(n_gen):
            for c in range(n_ops):
                val = d_tilde_frac[k][p][c]
                if val != 0:
                    d_tilde[k, p, c] = float(val)
                    d_tilde_num[k, p, c] = val.numerator
                    d_tilde_den[k, p, c] = val.denominator

    # Exact initial Hamiltonian coefficients & basis arrays
    c0_unit = np.array([float(op.h0_unit_coeff) for op in system.basis], dtype=np.float64)
    c1_unit = np.array([float(op.v_unit_coeff) for op in system.basis], dtype=np.float64)
    c0_unit_num = np.array([op.h0_unit_coeff.numerator for op in system.basis], dtype=np.int64)
    c0_unit_den = np.array([op.h0_unit_coeff.denominator for op in system.basis], dtype=np.int64)
    c1_unit_num = np.array([op.v_unit_coeff.numerator for op in system.basis], dtype=np.int64)
    c1_unit_den = np.array([op.v_unit_coeff.denominator for op in system.basis], dtype=np.int64)

    orbit_weights = np.array([float(op.orbit_weight) for op in system.basis], dtype=np.float64)
    off_diagonal_indices = np.array([op.index for op in off_diag_ops], dtype=np.int64)
    off_diagonal_weights = np.array([float(op.orbit_weight) for op in off_diag_ops], dtype=np.float64)

    diag_ops = sorted(
        (op for op in system.basis if op.monomial.is_diagonal),
        key=lambda op: op.monomial.m,
    )
    diagonal_indices = np.array([op.index for op in diag_ops], dtype=np.int64)
    diagonal_orders = np.array([op.monomial.m for op in diag_ops], dtype=np.int64)

    monomial_m = np.array([op.monomial.m for op in system.basis], dtype=np.int64)
    monomial_n = np.array([op.monomial.n for op in system.basis], dtype=np.int64)
    generator_m = np.array([op.monomial.m for op in off_diag_ops], dtype=np.int64)
    generator_n = np.array([op.monomial.n for op in off_diag_ops], dtype=np.int64)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tensor_path = out_path / "commutator_tensor.npz"
    model_path = out_path / "model_coefficients.npz"
    metadata_path = out_path / "basis_metadata.json"

    np.savez(
        tensor_path,
        D_tilde=d_tilde,
        D_tilde_num=d_tilde_num,
        D_tilde_den=d_tilde_den,
        sparse_k=np.array(sparse_k, dtype=np.int64),
        sparse_p=np.array(sparse_p, dtype=np.int64),
        sparse_c=np.array(sparse_c, dtype=np.int64),
        sparse_vals=np.array(
            [float(Fraction(n, d)) for n, d in zip(sparse_num, sparse_den)], dtype=np.float64
        ),
        sparse_num=np.array(sparse_num, dtype=np.int64),
        sparse_den=np.array(sparse_den, dtype=np.int64),
    )

    np.savez(
        model_path,
        c0_unit=c0_unit,
        c1_unit=c1_unit,
        c0_unit_num=c0_unit_num,
        c0_unit_den=c0_unit_den,
        c1_unit_num=c1_unit_num,
        c1_unit_den=c1_unit_den,
        orbit_weights=orbit_weights,
        off_diagonal_indices=off_diagonal_indices,
        off_diagonal_weights=off_diagonal_weights,
        diagonal_indices=diagonal_indices,
        diagonal_orders=diagonal_orders,
        monomial_m=monomial_m,
        monomial_n=monomial_n,
        generator_m=generator_m,
        generator_n=generator_n,
    )

    metadata: dict[str, Any] = {
        "schema_version": "1.0",
        "project": "ML-CUT-AHO",
        "milestone": "Milestone 1 - Exact CUT Tensor Export Bridge",
        "pilot_scope_note": (
            f"This dataset uses non-perturbative DegreeTruncation(max_degree={max_degree}) "
            f"(sCUT). It is a mathematical and computational proof-of-concept pilot and is "
            f"NOT equivalent to DeepCUTOrderTruncation({max_degree})."
        ),
        "model_conventions": {
            "hamiltonian": "H = (1/2) p^2 + (1/2) omega^2 x^2 + g x^4",
            "units": "hbar = m = 1",
            "default_omega": 1.0,
            "initial_condition_formula": "h_k(0) = omega * c0_unit[k] + (g / omega^2) * c1_unit[k]",
            "ladder_operators": {
                "x": "(a + a†) / sqrt(2 * omega)",
                "p": "-i * sqrt(omega / 2) * (a - a†)",
            },
            "parity_symmetry": "Even parity only: (m + n) mod 2 == 0",
        },
        "reference_cut_configuration": {
            "reference_generator": system.generator_name,
            "truncation": system.truncation_name,
            "symmetry": system.symmetry_name,
            "max_degree": max_degree,
            "is_perturbative": system.is_perturbative,
            "flow_equation": "dh_k/dl = sum_{p,c} D_tilde[k, p, c] * eta_p(h, l) * h_c",
            "mku_generator_mapping": "eta_p(h) = h[off_diagonal_indices[p]]",
        },
        "dimensions": {
            "N": n_ops,
            "P": n_gen,
            "N_diagonal": len(diag_ops),
            "D_tilde_shape": [n_ops, n_gen, n_ops],
            "D_tilde_nnz": len(sparse_k),
        },
        "rod_conventions": {
            "default": "rod_weighted",
            "rod_weighted": "sqrt(sum_p off_diagonal_weights[p] * h[off_diagonal_indices[p]]^2)",
            "rod_rep": "sqrt(sum_p h[off_diagonal_indices[p]]^2)",
            "hermitian_symmetry_relation": "rod_weighted == sqrt(2) * rod_rep",
        },
        "spectrum_conventions": {
            "diagonal_energy_formula": "<n| H_eff |n> = sum_{k <= n} h[diag_idx(k)] * n! / (n - k)!",
            "diagonal_indices": [int(x) for x in diagonal_indices],
            "diagonal_orders": [int(x) for x in diagonal_orders],
        },
        "hamiltonian_basis": [
            {
                "index": op.index,
                "m": op.monomial.m,
                "n": op.monomial.n,
                "degree": op.monomial.degree,
                "band": op.monomial.band,
                "parity": op.monomial.parity,
                "is_diagonal": op.monomial.is_diagonal,
                "orbit_weight": op.orbit_weight,
                "min_order": op.min_order,
                "in_generator": op.in_generator,
                "label": _format_hermitian_label(op.monomial, op.orbit_weight),
                "h0_unit_coeff": str(op.h0_unit_coeff),
                "v_unit_coeff": str(op.v_unit_coeff),
            }
            for op in system.basis
        ],
        "generator_basis": [
            {
                "index": p,
                "hamiltonian_index": op.index,
                "m": op.monomial.m,
                "n": op.monomial.n,
                "degree": op.monomial.degree,
                "band": op.monomial.band,
                "parity": op.monomial.parity,
                "orbit_weight": op.orbit_weight,
                "label": _format_anti_hermitian_label(op.monomial),
            }
            for p, op in enumerate(off_diag_ops)
        ],
    }

    with metadata_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    return ExportSummary(
        output_dir=out_path,
        num_operators=n_ops,
        num_generators=n_gen,
        num_diagonal=len(diag_ops),
        nnz_commutator_tensor=len(sparse_k),
        tensor_path=tensor_path,
        model_path=model_path,
        metadata_path=metadata_path,
    )


def export_deepcut_order_mku(
    output_dir: str | Path,
    *,
    max_order: int = 4,
    reference_repo: Path | None = None,
) -> ExportSummary:
    """Export exact sparse DeepCUTOrderTruncation(max_order) MKU structure.

    Uses ``anharmonic_cut``'s exact bosonic algebra over Q (``fractions.Fraction``)
    with ``HermitianSymmetry``, ``MKUGenerator``, and ``DeepCUTOrderTruncation(max_order)``.
    Enforces the exact perturbative pair-order mask ``O_min(B_p) + O_min(A_c) <= max_order``
    and exports the commutator tensor in sparse COO representation.
    """
    ensure_reference_importable(reference_repo)

    from anharmonic_cut.algebra import CommutatorEngine, HermitianSymmetry
    from anharmonic_cut.flow import FlowEquationBuilder
    from anharmonic_cut.generators import MKUGenerator
    from anharmonic_cut.model import QuarticOscillatorModel
    from anharmonic_cut.truncations import DeepCUTOrderTruncation

    model = QuarticOscillatorModel(omega=Fraction(1, 1))
    generator = MKUGenerator()
    truncation = DeepCUTOrderTruncation(max_order=max_order)
    symmetry = HermitianSymmetry()
    comm_engine = CommutatorEngine()

    builder = FlowEquationBuilder(commutator_engine=comm_engine)
    system = builder.build(
        model=model,
        generator=generator,
        truncation=truncation,
        symmetry=symmetry,
    )

    n_ops = system.num_operators
    rep_to_index = {op.monomial: op.index for op in system.basis}

    inflated_a = []
    for op in system.basis:
        a_expr = symmetry.inflate(op.monomial)
        if not a_expr.is_hermitian():
            raise RuntimeError(f"Basis operator A_{op.index} ({op.monomial}) is not Hermitian.")
        if not a_expr.has_even_parity():
            raise RuntimeError(f"Basis operator A_{op.index} ({op.monomial}) violates even parity.")
        inflated_a.append(a_expr)

    off_diag_ops = [op for op in system.basis if op.in_generator]
    n_gen = len(off_diag_ops)
    inflated_b = []
    for p, op in enumerate(off_diag_ops):
        if op.monomial.is_diagonal or op.monomial.m <= op.monomial.n:
            raise RuntimeError(
                f"Expected off-diagonal canonical monomial (m > n) for generator index {p}, "
                f"got {op.monomial}."
            )
        b_expr = symmetry.inflate_anti_hermitian(op.monomial)
        if not b_expr.is_anti_hermitian():
            raise RuntimeError(f"Generator basis operator B_{p} is not anti-Hermitian.")
        if not b_expr.has_even_parity():
            raise RuntimeError(f"Generator basis operator B_{p} violates even parity.")
        mku_expr = generator.apply(inflated_a[op.index], order=op.min_order)
        if mku_expr != b_expr:
            raise RuntimeError(f"MKUGenerator.apply(A_{op.index}) != B_{p}.")
        inflated_b.append(b_expr)

    # Build exact sparse COO commutator tensor with DeepCUT pair-order mask
    sparse_k: list[int] = []
    sparse_p: list[int] = []
    sparse_c: list[int] = []
    sparse_num: list[int] = []
    sparse_den: list[int] = []
    sparse_pair_orders: list[int] = []

    for p, (op_p, b_expr) in enumerate(zip(off_diag_ops, inflated_b)):
        for c, (op_c, a_expr) in enumerate(zip(system.basis, inflated_a)):
            if not truncation.keep_pair(
                op_p.min_order, op_c.min_order, op_p.monomial, op_c.monomial
            ):
                continue
            comm = comm_engine.commutator(b_expr, a_expr)
            if comm.is_zero:
                continue
            if not comm.is_hermitian():
                raise RuntimeError(f"Commutator [B_{p}, A_{c}] is not Hermitian.")
            if not comm.has_even_parity():
                raise RuntimeError(f"Commutator [B_{p}, A_{c}] violates even parity.")
            folded = symmetry.fold_expression(comm)
            pair_order = op_p.min_order + op_c.min_order
            for rep_k, coeff in sorted(folded.items()):
                k = rep_to_index.get(rep_k)
                if k is None:
                    continue
                sparse_k.append(k)
                sparse_p.append(p)
                sparse_c.append(c)
                sparse_num.append(coeff.numerator)
                sparse_den.append(coeff.denominator)
                sparse_pair_orders.append(pair_order)

    # Verify exact 1-to-1 match with reference raw_constants over Q
    ref_raw = system.raw_constants_dict()
    exported_raw = {
        (k, off_diag_ops[p].index, c): Fraction(num, den)
        for k, p, c, num, den in zip(sparse_k, sparse_p, sparse_c, sparse_num, sparse_den)
    }
    if exported_raw != ref_raw:
        raise RuntimeError(
            f"Exported sparse DeepCUT tensor ({len(exported_raw)} nnz) does not match "
            f"reference raw_constants ({len(ref_raw)} nnz) over Q!"
        )

    c0_unit = np.array([float(op.h0_unit_coeff) for op in system.basis], dtype=np.float64)
    c1_unit = np.array([float(op.v_unit_coeff) for op in system.basis], dtype=np.float64)
    c0_unit_num = np.array([op.h0_unit_coeff.numerator for op in system.basis], dtype=np.int64)
    c0_unit_den = np.array([op.h0_unit_coeff.denominator for op in system.basis], dtype=np.int64)
    c1_unit_num = np.array([op.v_unit_coeff.numerator for op in system.basis], dtype=np.int64)
    c1_unit_den = np.array([op.v_unit_coeff.denominator for op in system.basis], dtype=np.int64)

    orbit_weights = np.array([float(op.orbit_weight) for op in system.basis], dtype=np.float64)
    min_orders = np.array([op.min_order for op in system.basis], dtype=np.int64)
    off_diagonal_indices = np.array([op.index for op in off_diag_ops], dtype=np.int64)
    off_diagonal_weights = np.array([float(op.orbit_weight) for op in off_diag_ops], dtype=np.float64)

    diag_ops = sorted(
        (op for op in system.basis if op.monomial.is_diagonal),
        key=lambda op: op.monomial.m,
    )
    diagonal_indices = np.array([op.index for op in diag_ops], dtype=np.int64)
    diagonal_orders = np.array([op.monomial.m for op in diag_ops], dtype=np.int64)

    monomial_m = np.array([op.monomial.m for op in system.basis], dtype=np.int64)
    monomial_n = np.array([op.monomial.n for op in system.basis], dtype=np.int64)
    generator_m = np.array([op.monomial.m for op in off_diag_ops], dtype=np.int64)
    generator_n = np.array([op.monomial.n for op in off_diag_ops], dtype=np.int64)
    generator_min_orders = np.array([op.min_order for op in off_diag_ops], dtype=np.int64)
    generator_bands = np.array([op.monomial.band for op in off_diag_ops], dtype=np.int64)

    # Build canonical (|Delta n|, O_min) group descriptors
    unique_group_keys = sorted({(op.monomial.band, op.min_order) for op in off_diag_ops})
    group_key_to_id = {key: gid for gid, key in enumerate(unique_group_keys)}
    generator_group_ids = np.array(
        [group_key_to_id[(op.monomial.band, op.min_order)] for op in off_diag_ops],
        dtype=np.int64,
    )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tensor_path = out_path / "commutator_tensor_sparse.npz"
    model_path = out_path / "model_coefficients.npz"
    metadata_path = out_path / "basis_metadata.json"

    np.savez(
        tensor_path,
        shape=np.array([n_ops, n_gen, n_ops], dtype=np.int64),
        sparse_k=np.array(sparse_k, dtype=np.int64),
        sparse_p=np.array(sparse_p, dtype=np.int64),
        sparse_c=np.array(sparse_c, dtype=np.int64),
        sparse_vals=np.array(
            [float(Fraction(n, d)) for n, d in zip(sparse_num, sparse_den)], dtype=np.float64
        ),
        sparse_num=np.array(sparse_num, dtype=np.int64),
        sparse_den=np.array(sparse_den, dtype=np.int64),
        sparse_pair_orders=np.array(sparse_pair_orders, dtype=np.int64),
    )

    np.savez(
        model_path,
        c0_unit=c0_unit,
        c1_unit=c1_unit,
        c0_unit_num=c0_unit_num,
        c0_unit_den=c0_unit_den,
        c1_unit_num=c1_unit_num,
        c1_unit_den=c1_unit_den,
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
    )

    groups_meta = []
    for gid, (band_val, ord_val) in enumerate(unique_group_keys):
        members = [
            {
                "generator_index": p,
                "hamiltonian_index": op.index,
                "m": op.monomial.m,
                "n": op.monomial.n,
                "degree": op.monomial.degree,
                "label": _format_anti_hermitian_label(op.monomial),
            }
            for p, op in enumerate(off_diag_ops)
            if (op.monomial.band, op.min_order) == (band_val, ord_val)
        ]
        groups_meta.append(
            {
                "group_id": gid,
                "descriptor": {"abs_delta_n": band_val, "O_min": ord_val},
                "size": len(members),
                "members": members,
            }
        )

    metadata: dict[str, Any] = {
        "schema_version": "1.1",
        "project": "ML-CUT-AHO",
        "milestone": f"Stage B - DeepCUTOrderTruncation(M={max_order}) Sparse Export",
        "model_conventions": {
            "hamiltonian": "H = (1/2) p^2 + (1/2) omega^2 x^2 + g x^4",
            "units": "hbar = m = 1",
            "default_omega": 1.0,
            "initial_condition_formula": "h_k(0) = omega * c0_unit[k] + (g / omega^2) * c1_unit[k]",
            "parity_symmetry": "Even parity only: (m + n) mod 2 == 0",
        },
        "reference_cut_configuration": {
            "reference_generator": system.generator_name,
            "truncation": system.truncation_name,
            "symmetry": system.symmetry_name,
            "max_order": max_order,
            "is_perturbative": system.is_perturbative,
            "pair_order_mask": f"O_min(B_p) + O_min(A_c) <= {max_order}",
            "flow_equation": "dh_k/dl = sum_{(k,p,c) in sparse} D_tilde[k, p, c] * eta_p(h, l) * h_c",
            "mku_generator_mapping": "eta_p(h) = h[off_diagonal_indices[p]]",
        },
        "dimensions": {
            "N": n_ops,
            "P": n_gen,
            "N_diagonal": len(diag_ops),
            "num_groups": len(unique_group_keys),
            "D_tilde_shape": [n_ops, n_gen, n_ops],
            "D_tilde_nnz": len(sparse_k),
            "reference_num_raw_constants": system.num_raw_constants,
            "reference_num_combined_terms": system.num_combined_terms,
        },
        "rod_conventions": {
            "default": "rod_weighted",
            "rod_weighted": "sqrt(sum_p off_diagonal_weights[p] * h[off_diagonal_indices[p]]^2)",
            "rod_rep": "sqrt(sum_p h[off_diagonal_indices[p]]^2)",
            "hermitian_symmetry_relation": "rod_weighted == sqrt(2) * rod_rep",
        },
        "spectrum_conventions": {
            "diagonal_energy_formula": "<n| H_eff |n> = sum_{k <= n} h[diag_idx(k)] * n! / (n - k)!",
            "diagonal_indices": [int(x) for x in diagonal_indices],
            "diagonal_orders": [int(x) for x in diagonal_orders],
        },
        "generator_groups_by_band_and_omin": groups_meta,
        "hamiltonian_basis": [
            {
                "index": op.index,
                "m": op.monomial.m,
                "n": op.monomial.n,
                "degree": op.monomial.degree,
                "band": op.monomial.band,
                "parity": op.monomial.parity,
                "is_diagonal": op.monomial.is_diagonal,
                "orbit_weight": op.orbit_weight,
                "min_order": op.min_order,
                "in_generator": op.in_generator,
                "label": _format_hermitian_label(op.monomial, op.orbit_weight),
                "h0_unit_coeff": str(op.h0_unit_coeff),
                "v_unit_coeff": str(op.v_unit_coeff),
            }
            for op in system.basis
        ],
        "generator_basis": [
            {
                "index": p,
                "hamiltonian_index": op.index,
                "m": op.monomial.m,
                "n": op.monomial.n,
                "degree": op.monomial.degree,
                "band": op.monomial.band,
                "min_order": op.min_order,
                "group_id": int(generator_group_ids[p]),
                "parity": op.monomial.parity,
                "orbit_weight": op.orbit_weight,
                "label": _format_anti_hermitian_label(op.monomial),
            }
            for p, op in enumerate(off_diag_ops)
        ],
    }

    with metadata_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    return ExportSummary(
        output_dir=out_path,
        num_operators=n_ops,
        num_generators=n_gen,
        num_diagonal=len(diag_ops),
        nnz_commutator_tensor=len(sparse_k),
        tensor_path=tensor_path,
        model_path=model_path,
        metadata_path=metadata_path,
    )
