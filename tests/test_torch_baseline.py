"""Unit and numerical verification tests for the differentiable PyTorch CUT baseline.

Tests:
1. Device resolution, buffer placement, float64 enforcement, and explicit CUDA error handling.
2. Exact numerical equivalence of PyTorch MKU RHS (unbatched & batched) vs. NumPy and anharmonic_cut.
3. Multi-step RK4 trajectory, ROD, and diagonal energy equivalence vs. NumPy and anharmonic_cut.
4. Autograd through multiple RK4 steps verified against central finite differences (torch.autograd.gradcheck).
5. Conditional CUDA execution & CPU-vs-CUDA consistency (runs automatically when CUDA is available).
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
from mlcut_aho.data import load_exported_system
from mlcut_aho.rhs import (
    compute_diagonal_energies,
    compute_rod_rep,
    compute_rod_weighted,
    evaluate_mku_eta,
    evaluate_tensor_rhs,
    integrate_rk4,
)
from mlcut_aho.torch_cut import (
    DEFAULT_DTYPE,
    TorchCUTSystem,
    compute_diagonal_energies_torch,
    compute_rod_rep_torch,
    compute_rod_squared_weighted_torch,
    compute_rod_weighted_torch,
    evaluate_mku_eta_torch,
    evaluate_tensor_rhs_torch,
    integrate_rk4_torch,
    resolve_device,
)

DEGREE4_DATA_DIR = PROJECT_ROOT / "data" / "reference" / "degree4"


def _build_reference_degree4_system():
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


class TestTorchCUTBaselineCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.exported = load_exported_system(DEGREE4_DATA_DIR)
        cls.torch_sys = TorchCUTSystem(cls.exported, device="cpu")
        cls.ref_system = _build_reference_degree4_system()

    def test_device_resolution_and_float64_buffers(self) -> None:
        self.assertEqual(resolve_device("cpu"), torch.device("cpu"))
        auto_dev = resolve_device("auto")
        expected_auto = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.assertEqual(auto_dev, expected_auto)

        if not torch.cuda.is_available():
            with self.assertRaises(RuntimeError):
                resolve_device("cuda")
            with self.assertRaises(RuntimeError):
                resolve_device("cuda:0")

        with self.assertRaises(ValueError):
            resolve_device("not_a_device")

        # All registered buffers must be on the system device with exact dtypes
        for name, buf in self.torch_sys.named_buffers():
            self.assertEqual(buf.device, torch.device("cpu"), msg=f"Buffer {name} wrong device")
            if name in ("off_diagonal_indices", "diagonal_indices", "diagonal_orders"):
                self.assertEqual(buf.dtype, torch.int64, msg=f"Index buffer {name} wrong dtype")
            else:
                self.assertEqual(buf.dtype, DEFAULT_DTYPE, msg=f"Buffer {name} must be float64")

        # Float32 state tensor must be rejected explicitly
        h_f32 = torch.zeros(self.torch_sys.num_operators, dtype=torch.float32)
        with self.assertRaises(TypeError):
            evaluate_mku_eta_torch(self.torch_sys, h_f32)

    def test_rhs_matches_numpy_and_reference_unbatched_and_batched(self) -> None:
        from anharmonic_cut.integrator.rhs import get_compiled_rhs

        compiled_rhs = get_compiled_rhs(self.ref_system)
        rng = np.random.default_rng(20260402)

        couplings = [0.0, 0.1, 0.5, 1.0, 2.0]
        h0_batch_t = self.torch_sys.initial_coefficients(couplings, omega=1.0)
        self.assertEqual(h0_batch_t.dtype, DEFAULT_DTYPE)
        self.assertEqual(h0_batch_t.shape, (len(couplings), self.torch_sys.num_operators))

        # Batched RHS check on bare initial states
        eta_batch = evaluate_mku_eta_torch(self.torch_sys, h0_batch_t)
        dh_batch = evaluate_tensor_rhs_torch(self.torch_sys.d_tilde, eta_batch, h0_batch_t)
        self.assertEqual(dh_batch.dtype, DEFAULT_DTYPE)
        self.assertEqual(dh_batch.shape, h0_batch_t.shape)

        for idx, g in enumerate(couplings):
            h_np = self.exported.initial_coefficients(g=g, omega=1.0)
            np.testing.assert_allclose(
                h0_batch_t[idx].numpy(), h_np, rtol=1e-15, atol=1e-15
            )
            dh_np = evaluate_tensor_rhs(
                self.exported.d_tilde, evaluate_mku_eta(self.exported, h_np), h_np
            )
            dh_ref = compiled_rhs(h_np)
            np.testing.assert_allclose(dh_batch[idx].numpy(), dh_np, rtol=1e-14, atol=1e-14)
            np.testing.assert_allclose(dh_batch[idx].numpy(), dh_ref, rtol=1e-14, atol=1e-14)

        # Unbatched random general vectors
        for _ in range(8):
            h_np = rng.normal(loc=0.0, scale=1.5, size=self.exported.num_operators)
            h_t = torch.tensor(h_np, dtype=DEFAULT_DTYPE, device=self.torch_sys.device)
            eta_t = evaluate_mku_eta_torch(self.torch_sys, h_t)
            dh_t = evaluate_tensor_rhs_torch(self.torch_sys.d_tilde, eta_t, h_t)
            dh_ref = compiled_rhs(h_np)
            np.testing.assert_allclose(dh_t.numpy(), dh_ref, rtol=1e-14, atol=1e-14)

    def test_rk4_trajectory_matches_numpy_and_anharmonic_cut(self) -> None:
        from anharmonic_cut.integrator import FlowConfig, RK4Integrator
        from anharmonic_cut.rod import RODConvention
        from anharmonic_cut.spectrum import EffectiveHamiltonian

        g = 0.5
        omega = 1.0
        dt = 1e-3
        n_steps = 500
        l_max = n_steps * dt

        # NumPy reference
        h0_np = self.exported.initial_coefficients(g=g, omega=omega)
        ell_np, traj_np = integrate_rk4(self.exported, h0_np, dt=dt, n_steps=n_steps)

        # PyTorch unbatched
        h0_t = self.torch_sys.initial_coefficients(g=g, omega=omega)
        ell_t, traj_t = integrate_rk4_torch(
            self.torch_sys, h0_t, dt=dt, n_steps=n_steps, return_trajectory=True
        )
        self.assertEqual(ell_t.dtype, DEFAULT_DTYPE)
        self.assertEqual(traj_t.dtype, DEFAULT_DTYPE)
        self.assertEqual(traj_t.device, self.torch_sys.device)

        # anharmonic_cut reference
        cfg = FlowConfig(
            l_start=0.0,
            l_max=l_max,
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
            self.ref_system, g=g, omega=omega, config=cfg
        )
        assert ref_res.coefficients_history is not None

        np.testing.assert_allclose(ell_t.numpy(), ell_np, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(traj_t.numpy(), traj_np, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(
            traj_t.numpy(), ref_res.coefficients_history, rtol=1e-13, atol=1e-13
        )

        # ROD and diagonal energies
        h_fin_t = traj_t[-1]
        rod_w_t = compute_rod_weighted_torch(self.torch_sys, h_fin_t)
        rod_r_t = compute_rod_rep_torch(self.torch_sys, h_fin_t)
        self.assertAlmostEqual(float(rod_w_t), compute_rod_weighted(self.exported, traj_np[-1]), places=14)
        self.assertAlmostEqual(float(rod_r_t), compute_rod_rep(self.exported, traj_np[-1]), places=14)
        self.assertAlmostEqual(float(rod_w_t), ref_res.final_rod.rod_weighted, places=13)
        self.assertAlmostEqual(float(rod_w_t), math.sqrt(2.0) * float(rod_r_t), places=14)

        levels = (0, 1, 2)
        e_t = compute_diagonal_energies_torch(self.torch_sys, h_fin_t, levels)
        e_np = compute_diagonal_energies(self.exported, traj_np[-1], levels)
        eff_ref = EffectiveHamiltonian.from_flow_result(self.ref_system, ref_res)
        e_ref = np.array(eff_ref.diagonal_energies(levels), dtype=np.float64)
        np.testing.assert_allclose(e_t.numpy(), e_np, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(e_t.numpy(), e_ref, rtol=1e-13, atol=1e-13)

        # Batched rollout must match unbatched rollout identically
        h0_batch = self.torch_sys.initial_coefficients([0.2, 0.5], omega=omega)
        _, h_fin_batch = integrate_rk4_torch(
            self.torch_sys, h0_batch, dt=dt, n_steps=n_steps, return_trajectory=False
        )
        np.testing.assert_allclose(h_fin_batch[1].numpy(), h_fin_t.numpy(), rtol=1e-14, atol=1e-14)

    def test_autograd_through_multistep_rk4_matches_finite_differences(self) -> None:
        """Verify exact autograd gradients wrt generator coefficients through multi-step RK4."""
        h0 = self.torch_sys.initial_coefficients(g=0.5, omega=1.0)
        dt = 5e-3
        n_steps = 25

        # 1. Multiplicative generator coefficients: eta_p(h) = alpha_p * h[i_p]
        def rod_sq_objective(alpha: torch.Tensor) -> torch.Tensor:
            def gen(y: torch.Tensor, ell: torch.Tensor) -> torch.Tensor:
                del ell
                return alpha * y.index_select(-1, self.torch_sys.off_diagonal_indices)

            _, h_fin = integrate_rk4_torch(
                self.torch_sys, h0, dt=dt, n_steps=n_steps, generator_fn=gen
            )
            return compute_rod_squared_weighted_torch(self.torch_sys, h_fin)

        def energy_objective(alpha: torch.Tensor) -> torch.Tensor:
            def gen(y: torch.Tensor, ell: torch.Tensor) -> torch.Tensor:
                del ell
                return alpha * y.index_select(-1, self.torch_sys.off_diagonal_indices)

            _, h_fin = integrate_rk4_torch(
                self.torch_sys, h0, dt=dt, n_steps=n_steps, generator_fn=gen
            )
            energies = compute_diagonal_energies_torch(self.torch_sys, h_fin, (0, 1))
            return energies[0] + 0.5 * energies[1]

        alpha_init = torch.ones(
            self.torch_sys.num_generators,
            dtype=DEFAULT_DTYPE,
            device=self.torch_sys.device,
            requires_grad=True,
        )
        loss_rod = rod_sq_objective(alpha_init)
        loss_rod.backward()
        assert alpha_init.grad is not None
        self.assertTrue(torch.all(torch.isfinite(alpha_init.grad)))
        self.assertGreater(float(torch.linalg.norm(alpha_init.grad)), 1e-4)

        # Central finite-difference verification via torch.autograd.gradcheck
        alpha_check = torch.ones(
            self.torch_sys.num_generators,
            dtype=DEFAULT_DTYPE,
            device=self.torch_sys.device,
            requires_grad=True,
        )
        self.assertTrue(
            torch.autograd.gradcheck(
                rod_sq_objective, (alpha_check,), eps=1e-6, atol=1e-7, rtol=1e-6
            )
        )
        self.assertTrue(
            torch.autograd.gradcheck(
                energy_objective, (alpha_check,), eps=1e-6, atol=1e-7, rtol=1e-6
            )
        )

        # 2. Direct additive generator coefficients: eta_p(h) = h[i_p] + delta_eta_p
        def direct_eta_objective(delta_eta: torch.Tensor) -> torch.Tensor:
            def gen(y: torch.Tensor, ell: torch.Tensor) -> torch.Tensor:
                del ell
                return y.index_select(-1, self.torch_sys.off_diagonal_indices) + delta_eta

            _, h_fin = integrate_rk4_torch(
                self.torch_sys, h0, dt=dt, n_steps=15, generator_fn=gen
            )
            return compute_rod_squared_weighted_torch(self.torch_sys, h_fin)

        delta_eta = torch.zeros(
            self.torch_sys.num_generators,
            dtype=DEFAULT_DTYPE,
            device=self.torch_sys.device,
            requires_grad=True,
        )
        self.assertTrue(
            torch.autograd.gradcheck(
                direct_eta_objective, (delta_eta,), eps=1e-6, atol=1e-7, rtol=1e-6
            )
        )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available in this environment.")
class TestTorchCUTBaselineCUDA(unittest.TestCase):
    """Conditional CUDA verification tests (execute automatically on CUDA machines e.g. Kaggle)."""

    def test_cuda_buffers_forward_and_autograd_match_cpu(self) -> None:
        exported = load_exported_system(DEGREE4_DATA_DIR)
        sys_cpu = TorchCUTSystem(exported, device="cpu")
        sys_cuda = TorchCUTSystem(exported, device="cuda")

        # Verify all buffers reside on CUDA with exact dtypes
        for name, buf in sys_cuda.named_buffers():
            self.assertEqual(buf.device.type, "cuda", msg=f"Buffer {name} not on CUDA")
            if name not in ("off_diagonal_indices", "diagonal_indices", "diagonal_orders"):
                self.assertEqual(buf.dtype, DEFAULT_DTYPE)

        couplings = [0.1, 0.5, 1.0]
        dt = 2e-3
        n_steps = 100

        h0_cpu = sys_cpu.initial_coefficients(couplings, omega=1.0)
        h0_cuda = sys_cuda.initial_coefficients(couplings, omega=1.0)
        self.assertEqual(h0_cuda.device.type, "cuda")

        _, h_fin_cpu = integrate_rk4_torch(sys_cpu, h0_cpu, dt=dt, n_steps=n_steps)
        _, h_fin_cuda = integrate_rk4_torch(sys_cuda, h0_cuda, dt=dt, n_steps=n_steps)

        np.testing.assert_allclose(
            h_fin_cuda.detach().cpu().numpy(),
            h_fin_cpu.detach().numpy(),
            rtol=1e-13,
            atol=1e-13,
        )

        rod_cpu = compute_rod_weighted_torch(sys_cpu, h_fin_cpu)
        rod_cuda = compute_rod_weighted_torch(sys_cuda, h_fin_cuda)
        np.testing.assert_allclose(
            rod_cuda.detach().cpu().numpy(),
            rod_cpu.detach().numpy(),
            rtol=1e-13,
            atol=1e-13,
        )

        e_cpu = compute_diagonal_energies_torch(sys_cpu, h_fin_cpu, (0, 1, 2))
        e_cuda = compute_diagonal_energies_torch(sys_cuda, h_fin_cuda, (0, 1, 2))
        np.testing.assert_allclose(
            e_cuda.detach().cpu().numpy(),
            e_cpu.detach().numpy(),
            rtol=1e-13,
            atol=1e-13,
        )

        # Verify autograd on CUDA matches CPU gradients
        alpha_cpu = torch.ones(
            sys_cpu.num_generators, dtype=DEFAULT_DTYPE, device="cpu", requires_grad=True
        )
        alpha_cuda = torch.ones(
            sys_cuda.num_generators, dtype=DEFAULT_DTYPE, device="cuda", requires_grad=True
        )

        def run_loss(sys_obj: TorchCUTSystem, h_init: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
            def gen(y: torch.Tensor, ell: torch.Tensor) -> torch.Tensor:
                del ell
                return alpha * y.index_select(-1, sys_obj.off_diagonal_indices)

            _, h_out = integrate_rk4_torch(sys_obj, h_init, dt=dt, n_steps=25, generator_fn=gen)
            return torch.mean(compute_rod_squared_weighted_torch(sys_obj, h_out))

        run_loss(sys_cpu, h0_cpu, alpha_cpu).backward()
        run_loss(sys_cuda, h0_cuda, alpha_cuda).backward()
        assert alpha_cpu.grad is not None and alpha_cuda.grad is not None
        self.assertTrue(torch.all(torch.isfinite(alpha_cuda.grad)))
        np.testing.assert_allclose(
            alpha_cuda.grad.detach().cpu().numpy(),
            alpha_cpu.grad.detach().numpy(),
            rtol=1e-12,
            atol=1e-12,
        )


if __name__ == "__main__":
    unittest.main()
