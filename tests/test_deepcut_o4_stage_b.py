"""Stage B verification tests for DeepCUTOrderTruncation(M=4) sparse PyTorch engine.

Verifies:
1. Exact sparse export dimensions (N=15, P=9, N_diag=6, nnz=178) & Q-exactness vs anharmonic_cut.
2. Exact MKU baseline reproduction (alpha_c = 1): h(0), sparse RHS (unbatched & batched),
   500-step RK4 trajectory, ROD norms, and E0, E1, E2 vs anharmonic_cut.
3. GroupedSoftmaxGenerator (|Delta n|, O_min): 8 groups, term-weighted mean-1 normalization,
   positivity, fixed-point preservation, and torch.autograd.gradcheck wrt u in R^7.
4. Perturbative-order consistency O(g^4): nontrivial grouped alpha agrees with MKU to O(g^5).
5. Conditional CUDA test (skipped when CUDA unavailable).
"""

from __future__ import annotations

from fractions import Fraction
import math
from pathlib import Path
import sys
import unittest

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
    compute_rod_rep_sparse,
    compute_rod_weighted_sparse,
    compute_sparse_log_rod_loss,
    compute_sparse_multihorizon_loss,
    evaluate_mku_eta_sparse,
    evaluate_sparse_rhs_torch,
    integrate_rk4_sparse_torch,
    load_exported_sparse_system,
)
from mlcut_aho.torch_cut import DEFAULT_DTYPE

DEEPCUT_O4_DIR = PROJECT_ROOT / "data" / "reference" / "deepcut_o4"


def _build_reference_deepcut_o4():
    ensure_reference_importable()
    from anharmonic_cut.algebra import HermitianSymmetry
    from anharmonic_cut.flow import FlowEquationBuilder
    from anharmonic_cut.generators import MKUGenerator
    from anharmonic_cut.model import QuarticOscillatorModel
    from anharmonic_cut.truncations import DeepCUTOrderTruncation

    model = QuarticOscillatorModel(omega=Fraction(1, 1))
    return FlowEquationBuilder().build(
        model=model,
        generator=MKUGenerator(),
        truncation=DeepCUTOrderTruncation(max_order=4),
        symmetry=HermitianSymmetry(),
    )


class TestDeepCUTO4StageB(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.exported = load_exported_sparse_system(DEEPCUT_O4_DIR)
        cls.sys_t = TorchSparseCUTSystem(cls.exported, device="cpu")
        cls.ref_sys = _build_reference_deepcut_o4()

    def test_exact_dimensions_and_sparse_structure_over_Q(self) -> None:
        exp = self.exported
        ref = self.ref_sys

        self.assertEqual(exp.num_operators, 15)
        self.assertEqual(exp.num_generators, 9)
        self.assertEqual(exp.num_groups, 8)
        self.assertEqual(exp.nnz, 178)
        self.assertEqual(exp.num_operators, ref.num_operators)
        self.assertEqual(exp.num_generators, len(ref.generator_indices))
        self.assertEqual(exp.nnz, ref.num_raw_constants)

        # Exact rational match with reference raw_constants_dict
        ref_raw = ref.raw_constants_dict()
        exp_raw = {
            (int(k), int(exp.off_diagonal_indices[int(p)]), int(c)): Fraction(int(num), int(den))
            for k, p, c, num, den in zip(
                exp.sparse_k, exp.sparse_p, exp.sparse_c, exp.sparse_num, exp.sparse_den
            )
        }
        self.assertEqual(exp_raw, ref_raw)

        # Even parity and canonical m > n for all generator operators
        self.assertTrue(np.all((exp.monomial_m + exp.monomial_n) % 2 == 0))
        self.assertTrue(np.all((exp.generator_m + exp.generator_n) % 2 == 0))
        self.assertTrue(np.all(exp.generator_m > exp.generator_n))

        # Every sparse entry respects O_min(B_p) + O_min(A_c) <= 4
        for p_idx, c_idx in zip(exp.sparse_p, exp.sparse_c):
            pair_ord = int(exp.generator_min_orders[p_idx]) + int(exp.min_orders[c_idx])
            self.assertLessEqual(pair_ord, 4)

    def test_exact_mku_baseline_reproduction(self) -> None:
        from anharmonic_cut.integrator import FlowConfig, RK4Integrator
        from anharmonic_cut.integrator.rhs import get_compiled_rhs
        from anharmonic_cut.rod import RODConvention
        from anharmonic_cut.spectrum import EffectiveHamiltonian

        compiled_rhs = get_compiled_rhs(self.ref_sys)
        couplings = [0.0, 0.1, 0.5, 1.0]

        # 1. Initial coefficients and batched RHS
        h0_batch = self.sys_t.initial_coefficients(couplings, omega=1.0)
        eta_batch = evaluate_mku_eta_sparse(self.sys_t, h0_batch)
        dh_batch = evaluate_sparse_rhs_torch(self.sys_t, eta_batch, h0_batch)
        for idx, g in enumerate(couplings):
            h0_ref = np.array(self.ref_sys.initial_values_float(g=g, omega=1.0), dtype=np.float64)
            np.testing.assert_allclose(h0_batch[idx].numpy(), h0_ref, rtol=1e-15, atol=1e-15)
            dh_ref = compiled_rhs(h0_ref)
            np.testing.assert_allclose(dh_batch[idx].numpy(), dh_ref, rtol=1e-14, atol=1e-14)

        # 2. Random unbatched state vectors
        rng = np.random.default_rng(20261221)
        for _ in range(5):
            h_np = rng.normal(0.0, 0.5, size=self.sys_t.num_operators)
            h_t = torch.tensor(h_np, dtype=DEFAULT_DTYPE)
            dh_t = evaluate_sparse_rhs_torch(self.sys_t, evaluate_mku_eta_sparse(self.sys_t, h_t), h_t)
            np.testing.assert_allclose(dh_t.numpy(), compiled_rhs(h_np), rtol=1e-14, atol=1e-14)

        # 3. 500-step RK4 trajectory at g=0.5, omega=1.0, dt=1e-3
        g, omega, dt, n_steps = 0.5, 1.0, 1e-3, 500
        h0_t = self.sys_t.initial_coefficients(g=g, omega=omega)
        ell_t, traj_t = integrate_rk4_sparse_torch(
            self.sys_t, h0_t, dt=dt, n_steps=n_steps, return_trajectory=True
        )

        cfg = FlowConfig(
            l_start=0.0,
            l_max=dt * n_steps,
            step_size=dt,
            rod_convention=RODConvention.WEIGHTED,
            rod_tol=0.0,
            div_limit=1e6,
            record_history=True,
            record_stride=1,
            record_coefficients=True,
            record_order_resolved=False,
        )
        ref_res = RK4Integrator(backend="python").integrate_at_coupling(
            self.ref_sys, g=g, omega=omega, config=cfg
        )
        assert ref_res.coefficients_history is not None

        np.testing.assert_allclose(ell_t.numpy(), ref_res.ell_values, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(
            traj_t.numpy(), ref_res.coefficients_history, rtol=1e-13, atol=1e-13
        )

        h_fin = traj_t[-1]
        rod_w = float(compute_rod_weighted_sparse(self.sys_t, h_fin))
        rod_r = float(compute_rod_rep_sparse(self.sys_t, h_fin))
        self.assertAlmostEqual(rod_w, ref_res.final_rod.rod_weighted, places=13)
        self.assertAlmostEqual(rod_r, ref_res.final_rod.rod_rep, places=13)
        self.assertAlmostEqual(rod_w, math.sqrt(2.0) * rod_r, places=14)

        # Per-group residuals squared sum identically to ROD_w^2
        grp_res = compute_per_group_residuals_sparse(self.sys_t, h_fin)
        self.assertAlmostEqual(float(torch.sqrt(torch.sum(grp_res ** 2))), rod_w, places=14)

        # Diagonal energies E0, E1, E2
        eff_ref = EffectiveHamiltonian.from_flow_result(self.ref_sys, ref_res)
        levels = (0, 1, 2)
        e_t = compute_diagonal_energies_sparse(self.sys_t, h_fin, levels)
        e_ref = np.array(eff_ref.diagonal_energies(levels), dtype=np.float64)
        np.testing.assert_allclose(e_t.numpy(), e_ref, rtol=1e-13, atol=1e-13)

    def test_grouped_generator_constraints_fixed_point_and_gradcheck(self) -> None:
        gen = GroupedSoftmaxGenerator(self.sys_t)
        self.assertEqual(gen.num_groups, 8)
        self.assertEqual(gen.u.shape, (7,))

        # MKU identity at u = 0
        np.testing.assert_allclose(gen.group_alpha().detach().numpy(), np.ones(8), atol=1e-15)
        np.testing.assert_allclose(gen.term_alpha().detach().numpy(), np.ones(9), atol=1e-15)

        # Arbitrary u: strict positivity, zero-mean logits, exact term-weighted mean-1
        u_test = torch.tensor([0.3, -0.2, 0.15, -0.1, 0.25, -0.35, 0.05], dtype=DEFAULT_DTYPE)
        with torch.no_grad():
            gen.u.copy_(u_test)
        z = gen.group_logits().detach()
        alpha_c = gen.group_alpha().detach()
        alpha_p = gen.term_alpha().detach()
        self.assertAlmostEqual(float(torch.sum(z)), 0.0, places=15)
        self.assertTrue(bool(torch.all(alpha_c > 0.0)))
        self.assertAlmostEqual(float(torch.mean(alpha_p)), 1.0, places=15)
        self.assertAlmostEqual(
            float(torch.sum(gen.group_sizes * alpha_c)) / 9.0, 1.0, places=15
        )

        # Diagonal fixed-point preservation
        h_diag = torch.zeros(15, dtype=DEFAULT_DTYPE)
        for idx in self.sys_t.diagonal_indices.tolist():
            h_diag[idx] = 0.5 + 0.1 * idx
        eta_diag = gen(h_diag)
        np.testing.assert_array_equal(eta_diag.detach().numpy(), np.zeros(9))
        dh_diag = evaluate_sparse_rhs_torch(self.sys_t, eta_diag, h_diag)
        np.testing.assert_array_equal(dh_diag.detach().numpy(), np.zeros(15))

        # Autograd gradcheck wrt grouped parameters u in R^7
        h0 = self.sys_t.initial_coefficients(g=0.5, omega=1.0)
        basis = gen.basis
        group_ids = gen.group_ids
        group_sizes = gen.group_sizes

        def loss_fn(u: torch.Tensor) -> torch.Tensor:
            z_loc = basis @ u
            ez = torch.exp(z_loc - torch.max(z_loc))
            a_c = 9.0 * ez / torch.sum(group_sizes * ez)
            a_p = a_c.index_select(0, group_ids)
            loss, _ = compute_sparse_log_rod_loss(self.sys_t, h0, a_p, dt=5e-3, n_steps=15)
            return loss

        u_check = torch.tensor(
            [0.05, -0.04, 0.03, -0.02, 0.04, -0.03, 0.02],
            dtype=DEFAULT_DTYPE,
            requires_grad=True,
        )
        self.assertTrue(
            torch.autograd.gradcheck(loss_fn, (u_check,), eps=1e-6, atol=1e-7, rtol=1e-6)
        )

    def test_omin_only_4group_generator_constraints_and_gradcheck(self) -> None:
        omin_gids, orders = build_omin_group_ids(self.sys_t)
        self.assertEqual(orders, (1, 2, 3, 4))
        gen = GroupedSoftmaxGenerator(self.sys_t, group_ids=omin_gids)
        self.assertEqual(gen.num_groups, 4)
        self.assertEqual(gen.u.shape, (3,))
        np.testing.assert_array_equal(gen.group_sizes.detach().numpy(), np.array([3.0, 2.0, 2.0, 2.0]))

        # Exact MKU at u = 0
        np.testing.assert_allclose(gen.group_alpha().detach().numpy(), np.ones(4), atol=1e-15)
        np.testing.assert_allclose(gen.term_alpha().detach().numpy(), np.ones(9), atol=1e-15)

        # Arbitrary u: alpha_{(2,r)} == alpha_{(4,r)}, positivity, exact term-weighted mean-1
        with torch.no_grad():
            gen.u.copy_(torch.tensor([0.3, -0.2, 0.15], dtype=DEFAULT_DTYPE))
        a_c = gen.group_alpha().detach()
        a_p = gen.term_alpha().detach()
        self.assertTrue(bool(torch.all(a_c > 0.0)))
        self.assertAlmostEqual(float(torch.mean(a_p)), 1.0, places=15)
        # Check band-2 and band-4 share exact weight at every O_min = 1, 2, 3, 4
        self.assertAlmostEqual(float(a_p[0]), float(a_p[2]), places=15)  # O_min=1: (2,0) & (4,0)
        self.assertAlmostEqual(float(a_p[1]), float(a_p[2]), places=15)  # O_min=1: (3,1) & (4,0)
        self.assertAlmostEqual(float(a_p[3]), float(a_p[4]), places=15)  # O_min=2
        self.assertAlmostEqual(float(a_p[5]), float(a_p[6]), places=15)  # O_min=3
        self.assertAlmostEqual(float(a_p[7]), float(a_p[8]), places=15)  # O_min=4

        # Autograd gradcheck wrt u in R^3
        h0 = self.sys_t.initial_coefficients(g=0.5, omega=1.0)
        basis, gids, gsizes = gen.basis, gen.group_ids, gen.group_sizes

        def loss_fn_omin(u: torch.Tensor) -> torch.Tensor:
            z_loc = basis @ u
            ez = torch.exp(z_loc - torch.max(z_loc))
            ac = 9.0 * ez / torch.sum(gsizes * ez)
            ap = ac.index_select(0, gids)
            loss, _ = compute_sparse_log_rod_loss(self.sys_t, h0, ap, dt=5e-3, n_steps=15)
            return loss

        u_chk = torch.tensor([0.08, -0.05, 0.03], dtype=DEFAULT_DTYPE, requires_grad=True)
        self.assertTrue(
            torch.autograd.gradcheck(loss_fn_omin, (u_chk,), eps=1e-6, atol=1e-7, rtol=1e-6)
        )

    def test_multihorizon_loss_gradcheck(self) -> None:
        """Verify autograd gradcheck for multi-horizon + per-group concentration objective."""
        omin_gids, _ = build_omin_group_ids(self.sys_t)
        gen = GroupedSoftmaxGenerator(self.sys_t, group_ids=omin_gids)
        h0 = self.sys_t.initial_coefficients(g=0.5, omega=1.0)
        basis, gids, gsizes = gen.basis, gen.group_ids, gen.group_sizes

        def loss_fn_mh(u: torch.Tensor) -> torch.Tensor:
            z_loc = basis @ u
            ez = torch.exp(z_loc - torch.max(z_loc))
            ac = 9.0 * ez / torch.sum(gsizes * ez)
            ap = ac.index_select(0, gids)
            loss, _ = compute_sparse_multihorizon_loss(
                self.sys_t,
                h0,
                ap,
                group_ids=gids,
                num_groups=4,
                horizons=(0.05, 0.10, 0.20),
                lambda_group=1.0,
                dt=1e-2,
            )
            return loss

        u_chk = torch.tensor([0.06, -0.04, 0.02], dtype=DEFAULT_DTYPE, requires_grad=True)
        self.assertTrue(
            torch.autograd.gradcheck(loss_fn_mh, (u_chk,), eps=1e-6, atol=1e-7, rtol=1e-6)
        )

    def test_perturbative_order_consistency_and_band6_mechanism(self) -> None:
        """Verify perturbative-order behavior on the 15-operator MKU-closed M=4 basis.

        1. Band-preserving (O_min-only) weights preserve Mielke's band-6 cancellation
           ([B1, A5] + [B2, A4] = 0 on band 6) and agree with MKU through O(g^4),
           yielding O(g^5) differences (log-log slope ~ 4.8 -> 5.0).
        2. General (|Delta n|, O_min) weights with alpha_{(2,1)} != alpha_{(4,1)} break
           Mielke's band-6 cancellation at O(g^2); omitting a†^6 + a^6 on the 15-op basis
           produces an O(g^4) shift (log-log slope ~ 3.8 < 4.3).
        """
        alpha_mku = torch.ones(9, dtype=DEFAULT_DTYPE)

        # Case 1: Band-preserving O_min-only weights (equal weight for band-2 & band-4 at each O_min)
        alpha_omin = torch.tensor(
            [1.2, 1.2, 1.2, 0.9, 0.9, 0.85, 0.85, 0.95, 0.95], dtype=DEFAULT_DTYPE
        )
        alpha_omin = alpha_omin / torch.mean(alpha_omin)

        # Case 2: General (|Delta n|, O_min) weights with alpha_{(2,1)} != alpha_{(4,1)}
        gen = GroupedSoftmaxGenerator(
            self.sys_t, initial_u=[0.25, -0.15, 0.10, -0.05, 0.12, -0.08, 0.04]
        )
        alpha_gen = gen.term_alpha().detach()

        def _measure_slopes(alpha_vec: torch.Tensor, g_pair: tuple[float, float]) -> tuple[float, float]:
            diffs_e0: list[float] = []
            diffs_e1: list[float] = []
            with torch.no_grad():
                for g in g_pair:
                    h0 = self.sys_t.initial_coefficients(g=g, omega=1.0)
                    _, h_mku = integrate_rk4_sparse_torch(
                        self.sys_t,
                        h0,
                        dt=2e-3,
                        n_steps=5000,  # l = 10.0
                        generator_fn=lambda y, l: alpha_mku * y.index_select(-1, self.sys_t.off_diagonal_indices),
                    )
                    _, h_grp = integrate_rk4_sparse_torch(
                        self.sys_t,
                        h0,
                        dt=2e-3,
                        n_steps=5000,
                        generator_fn=lambda y, l: alpha_vec * y.index_select(-1, self.sys_t.off_diagonal_indices),
                    )
                    self.assertLess(float(compute_rod_weighted_sparse(self.sys_t, h_mku)), 1e-9)
                    self.assertLess(float(compute_rod_weighted_sparse(self.sys_t, h_grp)), 1e-9)
                    e_mku = compute_diagonal_energies_sparse(self.sys_t, h_mku, (0, 1))
                    e_grp = compute_diagonal_energies_sparse(self.sys_t, h_grp, (0, 1))
                    diffs_e0.append(abs(float(e_grp[0] - e_mku[0])))
                    diffs_e1.append(abs(float(e_grp[1] - e_mku[1])))
            s0 = math.log(diffs_e0[1] / diffs_e0[0]) / math.log(g_pair[1] / g_pair[0])
            s1 = math.log(diffs_e1[1] / diffs_e1[0]) / math.log(g_pair[1] / g_pair[0])
            return s0, s1

        s0_omin, s1_omin = _measure_slopes(alpha_omin, (0.0025, 0.005))
        self.assertGreater(s0_omin, 4.7)
        self.assertLess(s0_omin, 5.2)
        self.assertGreater(s1_omin, 4.6)
        self.assertLess(s1_omin, 5.2)

        s0_gen, s1_gen = _measure_slopes(alpha_gen, (0.005, 0.01))
        self.assertGreater(s0_gen, 3.5)
        self.assertLess(s0_gen, 4.3)
        self.assertGreater(s1_gen, 3.5)
        self.assertLess(s1_gen, 4.3)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available in this environment.")
class TestDeepCUTO4StageBCUDA(unittest.TestCase):
    def test_sparse_cuda_matches_cpu(self) -> None:
        sys_cpu = TorchSparseCUTSystem.from_directory(DEEPCUT_O4_DIR, device="cpu")
        sys_cuda = TorchSparseCUTSystem.from_directory(DEEPCUT_O4_DIR, device="cuda")
        h0_cpu = sys_cpu.initial_coefficients([0.1, 0.5], omega=1.0)
        h0_cuda = sys_cuda.initial_coefficients([0.1, 0.5], omega=1.0)
        _, h_cpu = integrate_rk4_sparse_torch(sys_cpu, h0_cpu, dt=5e-3, n_steps=50)
        _, h_cuda = integrate_rk4_sparse_torch(sys_cuda, h0_cuda, dt=5e-3, n_steps=50)
        np.testing.assert_allclose(
            h_cuda.detach().cpu().numpy(), h_cpu.detach().numpy(), rtol=1e-13, atol=1e-13
        )


if __name__ == "__main__":
    unittest.main()
