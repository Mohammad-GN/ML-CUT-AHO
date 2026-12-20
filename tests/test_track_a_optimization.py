"""Unit tests for Milestone 3A (Track A) gauge-fixed convergence optimization."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mlcut_aho.optimize import (
    TrackAConfig,
    ZeroMeanSoftmaxGenerator,
    compute_track_a_loss,
    optimize_track_a,
    orthonormal_zero_sum_basis,
    validate_long_time_no_grad,
)
from mlcut_aho.torch_cut import DEFAULT_DTYPE, TorchCUTSystem, evaluate_mku_eta_torch

DEGREE4_DATA_DIR = PROJECT_ROOT / "data" / "reference" / "degree4"


class TestTrackAOptimization(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.system = TorchCUTSystem.from_directory(DEGREE4_DATA_DIR, device="cpu")

    def test_zero_mean_helmert_basis_and_mku_identity(self) -> None:
        basis = orthonormal_zero_sum_basis(3, device=self.system.device, dtype=DEFAULT_DTYPE)
        self.assertEqual(basis.shape, (3, 2))

        # B^T @ 1 = 0 and B^T @ B = I_2
        ones = torch.ones(3, dtype=DEFAULT_DTYPE)
        np.testing.assert_allclose((basis.T @ ones).numpy(), np.zeros(2), atol=1e-15)
        np.testing.assert_allclose((basis.T @ basis).numpy(), np.eye(2), atol=1e-15)

        gen = ZeroMeanSoftmaxGenerator(self.system)
        self.assertEqual(gen.u.shape, (2,))
        np.testing.assert_allclose(gen.logits().detach().numpy(), np.zeros(3), atol=1e-15)
        np.testing.assert_allclose(gen.alpha().detach().numpy(), np.ones(3), atol=1e-15)

        h0 = self.system.initial_coefficients(g=0.5, omega=1.0)
        np.testing.assert_allclose(
            gen(h0).detach().numpy(),
            evaluate_mku_eta_torch(self.system, h0).numpy(),
            atol=1e-15,
        )

        # Arbitrary u satisfies sum(z) = 0, alpha > 0, mean(alpha) = 1
        with torch.no_grad():
            gen.u.copy_(torch.tensor([0.7, -0.4], dtype=DEFAULT_DTYPE))
        z = gen.logits().detach()
        alpha = gen.alpha().detach()
        self.assertAlmostEqual(float(torch.sum(z).item()), 0.0, places=15)
        self.assertTrue(bool(torch.all(alpha > 0.0).item()))
        self.assertAlmostEqual(float(torch.mean(alpha).item()), 1.0, places=15)

    def test_track_a_loss_gradcheck_wrt_u(self) -> None:
        h0 = self.system.initial_coefficients(g=0.5, omega=1.0)
        basis = orthonormal_zero_sum_basis(3, device=self.system.device, dtype=DEFAULT_DTYPE)

        def loss_fn(u: torch.Tensor) -> torch.Tensor:
            alpha = 3.0 * torch.softmax(basis @ u, dim=-1)
            loss, _ = compute_track_a_loss(
                self.system,
                h0,
                alpha,
                dt=5e-3,
                n_steps=20,
                w_final=1.0,
                w_traj=0.1,
                lambda_reg=0.05,
            )
            return loss

        u0 = torch.tensor([0.1, -0.05], dtype=DEFAULT_DTYPE, requires_grad=True)
        self.assertTrue(
            torch.autograd.gradcheck(loss_fn, (u0,), eps=1e-6, atol=1e-7, rtol=1e-6)
        )

    def test_track_a_log_loss_gradcheck_and_safeguard(self) -> None:
        h0 = self.system.initial_coefficients(g=0.5, omega=1.0)
        basis = orthonormal_zero_sum_basis(3, device=self.system.device, dtype=DEFAULT_DTYPE)

        def log_loss_fn(u: torch.Tensor) -> torch.Tensor:
            alpha = 3.0 * torch.softmax(basis @ u, dim=-1)
            loss, _ = compute_track_a_loss(
                self.system,
                h0,
                alpha,
                dt=5e-3,
                n_steps=20,
                w_final=1.0,
                w_traj=0.1,
                lambda_reg=0.05,
                objective_mode="log",
                log_eps=1e-30,
            )
            return loss

        u0 = torch.tensor([0.1, -0.05], dtype=DEFAULT_DTYPE, requires_grad=True)
        self.assertTrue(
            torch.autograd.gradcheck(log_loss_fn, (u0,), eps=1e-6, atol=1e-7, rtol=1e-6)
        )

        # Verify invalid objective_mode or non-positive log_eps is rejected
        alpha1 = torch.ones(3, dtype=DEFAULT_DTYPE)
        with self.assertRaises(ValueError):
            compute_track_a_loss(self.system, h0, alpha1, dt=5e-3, n_steps=5, objective_mode="bad")
        with self.assertRaises(ValueError):
            compute_track_a_loss(
                self.system, h0, alpha1, dt=5e-3, n_steps=5, objective_mode="log", log_eps=0.0
            )

    def test_track_a_pilot_reduces_loss_and_is_reproducible(self) -> None:
        cfg = TrackAConfig(
            g=0.5,
            omega=1.0,
            dt=5e-3,
            n_steps=100,
            w_final=1.0,
            w_traj=0.1,
            lambda_reg=0.0,
            optimizer="lbfgs",
            max_iters=15,
            lr=0.5,
        )
        res1 = optimize_track_a(self.system, cfg)
        res2 = optimize_track_a(self.system, cfg)

        # Deterministic reproducibility (MKU init and nonzero init)
        res3 = optimize_track_a(self.system, cfg, initial_u=(-0.2, 0.15))
        self.assertAlmostEqual(sum(res3.optimized_alpha) / 3.0, 1.0, places=14)
        self.assertLess(res3.final_loss, res3.initial_loss)

        self.assertAlmostEqual(res1.final_loss, res2.final_loss, places=14)
        np.testing.assert_allclose(res1.optimized_alpha, res2.optimized_alpha, rtol=0.0, atol=1e-13)

        # Constraint preservation and objective improvement
        self.assertAlmostEqual(sum(res1.optimized_alpha) / 3.0, 1.0, places=14)
        self.assertTrue(all(a > 0.0 for a in res1.optimized_alpha))
        self.assertLess(res1.final_loss, res1.initial_loss)

        # Short no-grad validation check
        val = validate_long_time_no_grad(
            self.system, res1.optimized_alpha, g=0.5, omega=1.0, dt=2e-3, l_max=2.0, checkpoints=(0.0, 1.0, 2.0)
        )
        self.assertTrue(val.finite)
        self.assertFalse(val.diverged)


if __name__ == "__main__":
    unittest.main()
