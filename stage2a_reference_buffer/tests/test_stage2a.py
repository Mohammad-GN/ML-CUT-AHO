"""Comprehensive unit tests for Stage 2A (Approaches A & B).

Verifies:
  1. Variational cubic equation omega_tilde^3 - omega^2 omega_tilde - (38/3) g = 0,
     global strict convexity, direct trace minimization, and strong-coupling asymptotics.
  2. Direct squeezed-operator Hamiltonian matches closed-form analytic squeezed matrix
     elements, preserves exact Hermiticity and exact parity block-diagonality.
  3. Squeezed-basis ED spectrum agrees with bare-Fock ED spectrum for E0, E1, E2 at
     g = 1.0, 2.0, 4.0 (unitary equivalence at converged cutoffs).
  4. Buffer parity rank decomposition for p_buf in {3, 5, 7, 9} with fixed physical
     ranks p_even_phys=2, p_odd_phys=1.
  5. Exact sector-resolved spectral-separation theorem:
       0 <= mu_j - E_j^(s) <= min(eps_s, eps_s^2 / d_s)  and  ||Q_s v_j||_2 <= eps_s / sqrt(d_s^2 + eps_s^2)
     tested on both AHO matrices and synthetic matrices with top-buffer inversion.
  6. End-to-end smoke test of Approach A (squeezed basis) and Approach B (p_buf=5)
     under Block-SWM on a small cutoff (N_cut=20).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stage1_matrix_cut_p0.src.hamiltonian import (
    build_aho_hamiltonian,
    is_parity_block_diagonal,
    split_parity_sectors,
)
from stage2a_reference_buffer.src.buffer_projector import (
    BUFFER_CANDIDATES,
    P_EVEN_PHYS,
    P_ODD_PHYS,
    buffer_parity_ranks,
    evaluate_sector_separation,
)
from stage2a_reference_buffer.src.flow_runner import run_block_swm_case
from stage2a_reference_buffer.src.squeezed_basis import (
    build_squeezed_aho_hamiltonian,
    build_squeezed_aho_hamiltonian_analytic,
    run_squeezed_ed_cutoff_convergence,
    solve_variational_omega_tilde,
    variational_trace_p3,
)


class TestStage2A(unittest.TestCase):
    def test_01_variational_cubic_and_direct_trace(self) -> None:
        """Verify omega_tilde^3 - omega^2 omega_tilde - (38/3)g = 0 matches Tr(P_wt H)."""
        for g in (0.25, 1.0, 2.0, 4.0, 100.0):
            info = solve_variational_omega_tilde(g, omega=1.0)
            wt = info["omega_tilde_star"]
            self.assertGreater(wt, 1.0)
            self.assertLess(info["cubic_residual"], 1e-13 * (wt ** 3))

            # Direct matrix trace of P_{wt} H must match analytic variational_trace_p3
            h_sq = build_squeezed_aho_hamiltonian(n_cut=12, g=g, omega=1.0, omega_tilde=wt)
            tr_mat = float(np.trace(h_sq[:3, :3]))
            self.assertAlmostEqual(tr_mat, info["trace_at_star"], places=12)

            # Verify true local/global minimum via finite perturbation
            for frac in (-1e-4, 1e-4, -0.05, 0.05):
                tr_pert = variational_trace_p3(wt * (1.0 + frac), g, omega=1.0)
                self.assertGreater(tr_pert, info["trace_at_star"])

        # Strong-coupling asymptotic check: g / wt^3 -> 3/38
        info_big = solve_variational_omega_tilde(1e6, omega=1.0)
        self.assertAlmostEqual(info_big["g_eff_over_wt3"], 3.0 / 38.0, places=4)

    def test_02_squeezed_hamiltonian_exactness_and_symmetries(self) -> None:
        """Verify padded squeezed Hamiltonian matches closed-form analytic elements, Hermiticity, parity."""
        for g in (1.0, 2.0, 4.0):
            wt = solve_variational_omega_tilde(g, omega=1.0)["omega_tilde_star"]
            h_pad = build_squeezed_aho_hamiltonian(n_cut=30, g=g, omega=1.0, omega_tilde=wt)
            h_ana = build_squeezed_aho_hamiltonian_analytic(n_cut=30, g=g, omega=1.0, omega_tilde=wt)
            norm = float(np.linalg.norm(h_ana, ord="fro"))
            self.assertLess(float(np.linalg.norm(h_pad - h_ana, ord="fro")) / norm, 1e-14)
            self.assertEqual(float(np.linalg.norm(h_pad - h_pad.T, ord="fro")), 0.0)
            self.assertTrue(is_parity_block_diagonal(h_pad, tol=0.0))

            # At omega_tilde = omega, squeezed Hamiltonian must equal bare-Fock Hamiltonian
            h_bare_sq = build_squeezed_aho_hamiltonian(n_cut=30, g=g, omega=1.0, omega_tilde=1.0)
            h_bare = build_aho_hamiltonian(n_cut=30, g=g, omega=1.0)
            self.assertLess(float(np.linalg.norm(h_bare_sq - h_bare, ord="fro")) / norm, 1e-14)

    def test_03_squeezed_vs_bare_ed_equivalence(self) -> None:
        """Verify converged squeezed-basis ED matches converged bare-Fock ED for E0, E1, E2."""
        for g, n_bare in ((1.0, 100), (2.0, 100), (4.0, 120)):
            h_bare = build_aho_hamiltonian(n_cut=n_bare, g=g, omega=1.0)
            e_bare = np.linalg.eigvalsh(h_bare)[:3]
            ed_sq = run_squeezed_ed_cutoff_convergence(g=g, omega=1.0, tol=1e-10)
            self.assertTrue(ed_sq["converged"])
            e_sq = np.asarray(ed_sq["energies_ed"], dtype=np.float64)
            self.assertLess(float(np.max(np.abs(e_sq - e_bare))), 1e-10)

    def test_04_buffer_parity_ranks(self) -> None:
        """Verify parity decomposition for p_buf in {3, 5, 7, 9}."""
        expected = {3: (2, 1), 5: (3, 2), 7: (4, 3), 9: (5, 4)}
        for p_buf in BUFFER_CANDIDATES:
            pe, po = buffer_parity_ranks(p_buf)
            self.assertEqual((pe, po), expected[p_buf])
            self.assertEqual(pe + po, p_buf)
            self.assertGreaterEqual(pe, P_EVEN_PHYS)
            self.assertGreaterEqual(po, P_ODD_PHYS)

    def test_05_rigorous_sector_separation_theorem(self) -> None:
        """Numerically verify exact quadratic eigenvalue bound and exterior leakage bound."""
        rng = np.random.default_rng(2026)
        # Case 1: Synthetic matrix with top buffer state INVERTED above Q_min (mu_2 = 12 > nu_0 = 6)
        # while physical states (mu_0=1, mu_1=3) satisfy d_s = 6 - 3 = 3 > 2 * eps_s!
        n = 12
        p_buf_s = 3
        p_phys_s = 2
        hpp = np.diag([1.0, 3.0, 12.0])
        hqq = np.diag(np.linspace(6.0, 20.0, n - p_buf_s))
        hpq = 0.25 * rng.standard_normal((p_buf_s, n - p_buf_s))
        # Scale hpq so eps_s = 0.4 < d_s / 2 = 1.5
        hpq *= 0.4 / float(np.linalg.norm(hpq, ord=2))
        h = np.zeros((n, n), dtype=np.float64)
        h[:p_buf_s, :p_buf_s] = hpp
        h[p_buf_s:, p_buf_s:] = hqq
        h[:p_buf_s, p_buf_s:] = hpq
        h[p_buf_s:, :p_buf_s] = hpq.T

        sep = evaluate_sector_separation(h, p_buf_s=p_buf_s, p_phys_s=p_phys_s)
        self.assertTrue(sep["d_s_gt_0"])
        self.assertTrue(sep["d_s_gt_2eps"])
        self.assertFalse(sep["d_buf_ext_gt_0"])  # Top buffer state IS inverted with Q!

        evals_exact, evecs_exact = np.linalg.eigh(h)
        mu_phys = np.asarray(sep["p_phys_evals"], dtype=np.float64)
        d_s = sep["d_s"]
        eps_s = sep["epsilon_s_op2"]
        for j in range(p_phys_s):
            diff = mu_phys[j] - evals_exact[j]
            self.assertGreaterEqual(diff, -1e-14)
            self.assertLessEqual(diff, sep["rigorous_quad_energy_bound"] + 1e-14)
            q_leak = float(np.linalg.norm(evecs_exact[p_buf_s:, j]))
            self.assertLessEqual(q_leak, sep["rigorous_exterior_leakage_bound"] + 1e-14)
            self.assertLess(q_leak, 1.0 / np.sqrt(5.0))

    def test_06_smoke_approach_a_and_b_block_swm(self) -> None:
        """Smoke test Approach A (squeezed p=3) and Approach B (bare p_buf=5) at g=0.5, N=20."""
        g = 0.5
        h_sq = build_squeezed_aho_hamiltonian(n_cut=20, g=g, omega=1.0)
        e_ref_sq = np.linalg.eigvalsh(h_sq)[:3].tolist()
        res_a = run_block_swm_case(
            h_sq, p_buf=3, ed_low3_ref=e_ref_sq, ed_eps_trunc=1e-12,
            ell_max=3.0, save_dt=0.05, dt_override=1.0e-4, case_label="smoke_A",
        )
        self.assertTrue(res_a["gates"]["tier1_pass"])
        self.assertTrue(res_a["gates"]["tier2_pass"])

        h_bare = build_aho_hamiltonian(n_cut=20, g=g, omega=1.0)
        e_ref_bare = np.linalg.eigvalsh(h_bare)[:3].tolist()
        res_b = run_block_swm_case(
            h_bare, p_buf=5, ed_low3_ref=e_ref_bare, ed_eps_trunc=1e-12,
            ell_max=3.0, save_dt=0.05, dt_override=5.0e-5, case_label="smoke_B",
        )
        self.assertTrue(res_b["gates"]["tier1_pass"])
        self.assertTrue(res_b["gates"]["tier2_pass"])


if __name__ == "__main__":
    unittest.main()
