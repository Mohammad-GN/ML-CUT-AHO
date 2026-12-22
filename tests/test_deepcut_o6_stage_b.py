"""Stage B M=6 verification tests: symbolic export and exact MKU baseline reproduction.

Verifies:
1. Exact sparse export dimensions (N=21, P=13, N_diag=8, nnz=444) and Q-exactness
   against anharmonic_cut DeepCUTOrderTruncation(6).
2. Exact MKU (alpha = 1) baseline reproduction: h(0), unbatched & batched sparse RHS,
   matched 500-step RK4 trajectory, ROD norms, and extracted E0, E1, E2.
3. Conditional CUDA test (skipped when CUDA unavailable).
"""

from __future__ import annotations

from fractions import Fraction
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
    build_diagonal_order_preserving_group_ids,
    compute_diagonal_energies_sparse,
    compute_rod_rep_sparse,
    compute_rod_weighted_sparse,
    compute_sparse_multihorizon_loss,
    evaluate_mku_eta_sparse,
    evaluate_sparse_rhs_torch,
    integrate_rk4_sparse_torch,
    load_exported_sparse_system,
)
from mlcut_aho.torch_cut import DEFAULT_DTYPE

DEEPCUT_O6_DIR = PROJECT_ROOT / "data" / "reference" / "deepcut_o6"


class TestDeepCUTO6Baseline(unittest.TestCase):
    """Exact M=6 sparse export and MKU baseline reproduction on CPU."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.exported = load_exported_sparse_system(DEEPCUT_O6_DIR)
        cls.sys_t = TorchSparseCUTSystem(cls.exported, device="cpu")
        ensure_reference_importable()

    def test_exact_dimensions_and_sparse_structure_over_Q(self) -> None:
        from anharmonic_cut.algebra import CommutatorEngine, HermitianSymmetry
        from anharmonic_cut.flow import FlowEquationBuilder
        from anharmonic_cut.generators import MKUGenerator
        from anharmonic_cut.model import QuarticOscillatorModel
        from anharmonic_cut.truncations import DeepCUTOrderTruncation

        self.assertEqual(self.exported.num_operators, 21)
        self.assertEqual(self.exported.num_generators, 13)
        self.assertEqual(len(self.exported.diagonal_indices), 8)
        self.assertEqual(self.exported.nnz, 444)

        sym = HermitianSymmetry()
        ce = CommutatorEngine()
        ref = FlowEquationBuilder().build(
            QuarticOscillatorModel(Fraction(1, 1)), MKUGenerator(), DeepCUTOrderTruncation(6), sym
        )
        self.assertEqual(ref.num_operators, 21)

        # Verify exact Q-match for every sparse nonzero entry
        ref_entries: dict[tuple[int, int, int], Fraction] = {}
        gen_idx_map = {
            op.index: p
            for p, op in enumerate(op for op in ref.basis if op.in_generator)
        }
        inflated_a = [sym.inflate(op.monomial) for op in ref.basis]
        inflated_b = {
            op.index: sym.inflate_anti_hermitian(op.monomial)
            for op in ref.basis
            if op.in_generator
        }
        monomial_to_idx = {op.monomial: op.index for op in ref.basis}

        for op_p in ref.basis:
            if not op_p.in_generator:
                continue
            p = gen_idx_map[op_p.index]
            for op_c in ref.basis:
                if op_p.min_order + op_c.min_order > 6:
                    continue
                comm = ce.commutator(inflated_b[op_p.index], inflated_a[op_c.index])
                if comm.is_zero:
                    continue
                folded = sym.fold_expression(comm)
                for m, coeff in folded.items():
                    if m in monomial_to_idx and coeff != 0:
                        k = monomial_to_idx[m]
                        ref_entries[(k, p, op_c.index)] = ref_entries.get((k, p, op_c.index), Fraction(0)) + coeff

        ref_entries = {key: val for key, val in ref_entries.items() if val != 0}
        self.assertEqual(len(ref_entries), self.exported.nnz)
        for idx in range(self.exported.nnz):
            key = (
                int(self.exported.sparse_k[idx]),
                int(self.exported.sparse_p[idx]),
                int(self.exported.sparse_c[idx]),
            )
            q_val = Fraction(int(self.exported.sparse_num[idx]), int(self.exported.sparse_den[idx]))
            self.assertEqual(q_val, ref_entries[key])

    def test_exact_mku_baseline_reproduction(self) -> None:
        from anharmonic_cut.algebra import HermitianSymmetry
        from anharmonic_cut.flow import FlowEquationBuilder
        from anharmonic_cut.generators import MKUGenerator
        from anharmonic_cut.integrator import FlowConfig, RK4Integrator
        from anharmonic_cut.integrator.rhs import get_compiled_rhs
        from anharmonic_cut.model import QuarticOscillatorModel
        from anharmonic_cut.rod import RODConvention
        from anharmonic_cut.spectrum import EffectiveHamiltonian
        from anharmonic_cut.truncations import DeepCUTOrderTruncation

        sym = HermitianSymmetry()
        ref = FlowEquationBuilder().build(
            QuarticOscillatorModel(Fraction(1, 1)),
            MKUGenerator(),
            DeepCUTOrderTruncation(6),
            sym,
        )
        h0_ref = np.array(ref.initial_values_float(g=0.5, omega=1.0), dtype=np.float64)
        h0_t = self.sys_t.initial_coefficients(g=0.5, omega=1.0)
        np.testing.assert_allclose(h0_t.numpy(), h0_ref, rtol=0.0, atol=1e-15)

        rhs_ref = get_compiled_rhs(ref)
        with torch.no_grad():
            eta0 = evaluate_mku_eta_sparse(self.sys_t, h0_t)
            dh0_t = evaluate_sparse_rhs_torch(self.sys_t, eta0, h0_t)
        np.testing.assert_allclose(dh0_t.numpy(), rhs_ref(h0_ref), rtol=1e-14, atol=1e-14)

        # Batched RHS
        h_batch = torch.stack([h0_t, h0_t * 0.5], dim=0)
        with torch.no_grad():
            dh_batch = evaluate_sparse_rhs_torch(
                self.sys_t, evaluate_mku_eta_sparse(self.sys_t, h_batch), h_batch
            )
        ref_batch = np.stack([rhs_ref(h0_ref), rhs_ref(h0_ref * 0.5)], axis=0)
        np.testing.assert_allclose(dh_batch.numpy(), ref_batch, rtol=1e-14, atol=1e-14)

        # 500-step RK4 trajectory (dt=1e-3 to l=0.5)
        cfg = FlowConfig(
            l_start=0.0,
            l_max=0.5,
            step_size=1e-3,
            rod_convention=RODConvention.WEIGHTED,
            rod_tol=0.0,
            div_limit=1e6,
            record_history=True,
            record_stride=1,
            record_coefficients=True,
            record_order_resolved=False,
        )
        ref_res = RK4Integrator(backend="python").integrate_at_coupling(
            ref, g=0.5, omega=1.0, config=cfg
        )
        assert ref_res.coefficients_history is not None
        y_ref = np.asarray(ref_res.coefficients_history, dtype=np.float64)
        with torch.no_grad():
            _, y_t = integrate_rk4_sparse_torch(
                self.sys_t, h0_t, dt=1e-3, n_steps=500, return_trajectory=True
            )
        np.testing.assert_allclose(y_t.numpy(), y_ref, rtol=1e-13, atol=1e-13)

        # ROD & diagonal energies
        h_fin_t = y_t[-1]
        self.assertAlmostEqual(
            float(compute_rod_weighted_sparse(self.sys_t, h_fin_t)),
            float(ref_res.final_rod.rod_weighted),
            places=13,
        )
        self.assertAlmostEqual(
            float(compute_rod_rep_sparse(self.sys_t, h_fin_t)),
            float(ref_res.final_rod.rod_rep),
            places=13,
        )
        eff_ref = EffectiveHamiltonian.from_flow_result(ref, ref_res)
        e_ref = np.array(eff_ref.diagonal_energies((0, 1, 2)), dtype=np.float64)
        e_t = compute_diagonal_energies_sparse(self.sys_t, h_fin_t, (0, 1, 2)).numpy()
        np.testing.assert_allclose(e_t, e_ref, rtol=1e-13, atol=1e-13)

    def test_m6_diagonal_order_preserving_4group_and_gradcheck(self) -> None:
        gids, specs = build_diagonal_order_preserving_group_ids(self.sys_t, max_order=6)
        self.assertEqual(specs, ((1, 2, 3), (4,), (5,), (6,)))
        gen = GroupedSoftmaxGenerator(self.sys_t, group_ids=gids)
        self.assertEqual(gen.num_groups, 4)
        self.assertEqual(gen.u.shape, (3,))
        np.testing.assert_array_equal(gen.group_sizes.detach().numpy(), np.array([7.0, 2.0, 2.0, 2.0]))

        # Exact MKU at u = 0
        np.testing.assert_allclose(gen.group_alpha().detach().numpy(), np.ones(4), atol=1e-15)
        np.testing.assert_allclose(gen.term_alpha().detach().numpy(), np.ones(13), atol=1e-15)

        # Arbitrary u: alpha_1 == alpha_2 == alpha_3 (first 7 terms identical), mean-1, positive
        with torch.no_grad():
            gen.u.copy_(torch.tensor([0.25, -0.15, 0.10], dtype=DEFAULT_DTYPE))
        a_c = gen.group_alpha().detach()
        a_p = gen.term_alpha().detach()
        self.assertTrue(bool(torch.all(a_c > 0.0)))
        self.assertAlmostEqual(float(torch.mean(a_p)), 1.0, places=15)
        for p_idx in range(7):
            self.assertAlmostEqual(float(a_p[p_idx]), float(a_c[0]), places=15)
        self.assertAlmostEqual(float(a_p[7]), float(a_p[8]), places=15)   # O_min=4
        self.assertAlmostEqual(float(a_p[9]), float(a_p[10]), places=15)  # O_min=5
        self.assertAlmostEqual(float(a_p[11]), float(a_p[12]), places=15) # O_min=6

        # Autograd gradcheck wrt u in R^3 through multi-horizon objective
        h0 = self.sys_t.initial_coefficients(g=0.5, omega=1.0)
        basis, gsizes = gen.basis, gen.group_sizes

        def loss_fn_m6(u: torch.Tensor) -> torch.Tensor:
            z_loc = basis @ u
            ez = torch.exp(z_loc - torch.max(z_loc))
            ac = 13.0 * ez / torch.sum(gsizes * ez)
            ap = ac.index_select(0, gids)
            loss, _ = compute_sparse_multihorizon_loss(
                self.sys_t,
                h0,
                ap,
                group_ids=gids,
                num_groups=4,
                horizons=(0.05, 0.10),
                lambda_group=0.0,
                dt=1e-2,
            )
            return loss

        u_chk = torch.tensor([0.06, -0.04, 0.02], dtype=DEFAULT_DTYPE, requires_grad=True)
        self.assertTrue(
            torch.autograd.gradcheck(loss_fn_m6, (u_chk,), eps=1e-6, atol=1e-7, rtol=1e-6)
        )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available in this environment.")
class TestDeepCUTO6BaselineCUDA(unittest.TestCase):
    """Conditional CUDA verification for M=6 sparse engine."""

    def test_sparse_o6_cuda_matches_cpu(self) -> None:
        sys_cpu = TorchSparseCUTSystem.from_directory(DEEPCUT_O6_DIR, device="cpu")
        sys_gpu = TorchSparseCUTSystem.from_directory(DEEPCUT_O6_DIR, device="cuda")
        h0_cpu = sys_cpu.initial_coefficients(g=0.5, omega=1.0)
        h0_gpu = sys_gpu.initial_coefficients(g=0.5, omega=1.0)
        with torch.no_grad():
            _, y_cpu = integrate_rk4_sparse_torch(sys_cpu, h0_cpu, dt=2e-3, n_steps=50)
            _, y_gpu = integrate_rk4_sparse_torch(sys_gpu, h0_gpu, dt=2e-3, n_steps=50)
        np.testing.assert_allclose(y_gpu.cpu().numpy(), y_cpu.numpy(), rtol=1e-13, atol=1e-13)


if __name__ == "__main__":
    unittest.main()
