"""Focused consistency tests verifying the exact Degree(4) tensor export bridge
against the read-only ``anharmonic_cut`` MKU reference implementation.
"""

from __future__ import annotations

from fractions import Fraction
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mlcut_aho.bridge import ensure_reference_importable, export_degree_truncated_mku
from mlcut_aho.data import load_exported_system
from mlcut_aho.rhs import (
    compute_diagonal_energies,
    compute_rod_rep,
    compute_rod_weighted,
    evaluate_mku_eta,
    evaluate_tensor_rhs,
    integrate_rk4,
)

DEGREE4_DATA_DIR = PROJECT_ROOT / "data" / "reference" / "degree4"


def _build_reference_degree4_system():
    """Build the reference MKU DegreeTruncation(4) system from anharmonic_cut."""
    ensure_reference_importable()
    from anharmonic_cut.algebra import HermitianSymmetry
    from anharmonic_cut.flow import FlowEquationBuilder
    from anharmonic_cut.generators import MKUGenerator
    from anharmonic_cut.model import QuarticOscillatorModel
    from anharmonic_cut.truncations import DegreeTruncation

    model = QuarticOscillatorModel(omega=Fraction(1, 1))
    return FlowEquationBuilder().build(
        model=model,
        generator=MKUGenerator(),
        truncation=DegreeTruncation(max_degree=4),
        symmetry=HermitianSymmetry(),
    )


class TestDegree4ExportConsistency(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.exported = load_exported_system(DEGREE4_DATA_DIR)
        cls.ref_system = _build_reference_degree4_system()

    def test_dimensions_and_metadata_match_reference(self) -> None:
        exp = self.exported
        ref = self.ref_system

        self.assertEqual(exp.num_operators, ref.num_operators)
        self.assertEqual(exp.num_operators, 6)
        self.assertEqual(exp.num_generators, len(ref.generator_indices))
        self.assertEqual(exp.num_generators, 3)
        self.assertEqual(exp.d_tilde.shape, (6, 3, 6))
        self.assertEqual(tuple(exp.off_diagonal_indices.tolist()), ref.generator_indices)
        self.assertEqual(tuple(exp.diagonal_indices.tolist()), ref.diagonal_indices)

        # Exact rational reconstruction check
        reconstructed = exp.d_tilde_num.astype(np.float64) / exp.d_tilde_den.astype(np.float64)
        np.testing.assert_array_equal(exp.d_tilde, reconstructed)

        # Even parity for all Hamiltonian and generator monomials
        self.assertTrue(np.all((exp.monomial_m + exp.monomial_n) % 2 == 0))
        self.assertTrue(np.all((exp.generator_m + exp.generator_n) % 2 == 0))
        # Strict canonical anti-Hermitian condition m > n for generator basis
        self.assertTrue(np.all(exp.generator_m > exp.generator_n))

    def test_exact_structure_constants_match_reference_over_Q(self) -> None:
        """Every entry D_tilde[k, p, c] must equal raw D_{k, i_p, c} identically over Q."""
        exp = self.exported
        raw_dict = self.ref_system.raw_constants_dict()
        off_idx = exp.off_diagonal_indices

        for k in range(exp.num_operators):
            for p in range(exp.num_generators):
                i_p = int(off_idx[p])
                for c in range(exp.num_operators):
                    exported_frac = Fraction(
                        int(exp.d_tilde_num[k, p, c]), int(exp.d_tilde_den[k, p, c])
                    )
                    ref_frac = raw_dict.get((k, i_p, c), Fraction(0))
                    self.assertEqual(
                        exported_frac,
                        ref_frac,
                        msg=f"Mismatch at (k={k}, p={p} [i={i_p}], c={c}): "
                        f"{exported_frac} != {ref_frac}",
                    )

    def test_initial_coefficients_match_reference(self) -> None:
        for omega in (0.7, 1.0, 1.5):
            for g in (0.0, 0.1, 0.5, 1.0, 2.0):
                h0_exp = self.exported.initial_coefficients(g=g, omega=omega)
                h0_ref = np.array(
                    self.ref_system.initial_values_float(g=g, omega=omega),
                    dtype=np.float64,
                )
                np.testing.assert_allclose(h0_exp, h0_ref, rtol=1e-15, atol=1e-15)

    def test_rhs_matches_compiled_mku_rhs_on_representative_vectors(self) -> None:
        from anharmonic_cut.integrator.rhs import get_compiled_rhs

        compiled_rhs = get_compiled_rhs(self.ref_system)
        rng = np.random.default_rng(20260401)

        test_vectors: list[np.ndarray] = [
            self.exported.initial_coefficients(g=g, omega=omega)
            for omega in (0.8, 1.0, 1.3)
            for g in (0.0, 0.1, 0.5, 1.0, 2.0)
        ]
        # Representative general real state vectors (including negative coefficients)
        for _ in range(10):
            test_vectors.append(rng.normal(loc=0.0, scale=1.5, size=self.exported.num_operators))
        # Purely diagonal state (must yield zero RHS)
        diag_only = np.array([0.75, 1.4, -0.3, 0.0, 0.0, 0.0], dtype=np.float64)
        test_vectors.append(diag_only)

        max_rel_err = 0.0
        for h in test_vectors:
            eta = evaluate_mku_eta(self.exported, h)
            dh_tensor = evaluate_tensor_rhs(self.exported.d_tilde, eta, h)
            dh_ref = compiled_rhs(h)
            denom = np.maximum(np.abs(dh_ref), 1.0)
            rel_err = float(np.max(np.abs(dh_tensor - dh_ref) / denom))
            max_rel_err = max(max_rel_err, rel_err)
            np.testing.assert_allclose(dh_tensor, dh_ref, rtol=1e-14, atol=1e-14)

        # Diagonal state must be an exact fixed point
        eta_diag = evaluate_mku_eta(self.exported, diag_only)
        np.testing.assert_array_equal(eta_diag, np.zeros(self.exported.num_generators))
        np.testing.assert_array_equal(
            evaluate_tensor_rhs(self.exported.d_tilde, eta_diag, diag_only),
            np.zeros(self.exported.num_operators),
        )
        self.assertLess(max_rel_err, 1e-14)

    def test_short_rk4_trajectory_matches_reference_integrator(self) -> None:
        from anharmonic_cut.integrator import FlowConfig, RK4Integrator
        from anharmonic_cut.rod import RODConvention
        from anharmonic_cut.spectrum import EffectiveHamiltonian

        g = 0.5
        omega = 1.0
        dt = 1e-3
        n_steps = 500
        l_max = n_steps * dt

        h0 = self.exported.initial_coefficients(g=g, omega=omega)
        ell_grid, traj = integrate_rk4(self.exported, h0, dt=dt, n_steps=n_steps)

        cfg = FlowConfig(
            l_start=0.0,
            l_max=l_max,
            step_size=dt,
            rod_convention=RODConvention.WEIGHTED,
            rod_tol=0.0,  # Force full integration to l_max for step-by-step comparison
            div_limit=1e6,
            record_history=True,
            record_stride=1,
            record_coefficients=True,
            record_order_resolved=False,
        )
        ref_res = RK4Integrator(backend="python").integrate_at_coupling(
            self.ref_system, g=g, omega=omega, config=cfg
        )

        self.assertIsNotNone(ref_res.coefficients_history)
        assert ref_res.coefficients_history is not None
        np.testing.assert_allclose(ell_grid, ref_res.ell_values, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(
            traj, ref_res.coefficients_history, rtol=1e-13, atol=1e-13
        )

        # Compare final ROD norms and diagonal energies
        h_final = traj[-1]
        rod_w = compute_rod_weighted(self.exported, h_final)
        rod_r = compute_rod_rep(self.exported, h_final)
        self.assertAlmostEqual(rod_w, ref_res.final_rod.rod_weighted, places=13)
        self.assertAlmostEqual(rod_r, ref_res.final_rod.rod_rep, places=13)
        self.assertAlmostEqual(rod_w, math.sqrt(2.0) * rod_r, places=14)

        eff_ref = EffectiveHamiltonian.from_flow_result(self.ref_system, ref_res)
        levels = (0, 1, 2)
        e_exp = compute_diagonal_energies(self.exported, h_final, levels)
        e_ref = np.array(eff_ref.diagonal_energies(levels), dtype=np.float64)
        np.testing.assert_allclose(e_exp, e_ref, rtol=1e-13, atol=1e-13)

    def test_reproducible_export_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            summary = export_degree_truncated_mku(tmp, max_degree=4)
            reloaded = load_exported_system(summary.output_dir)
            np.testing.assert_array_equal(reloaded.d_tilde, self.exported.d_tilde)
            np.testing.assert_array_equal(reloaded.d_tilde_num, self.exported.d_tilde_num)
            np.testing.assert_array_equal(reloaded.d_tilde_den, self.exported.d_tilde_den)
            np.testing.assert_array_equal(reloaded.c0_unit, self.exported.c0_unit)
            np.testing.assert_array_equal(reloaded.c1_unit, self.exported.c1_unit)


if __name__ == "__main__":
    unittest.main()
