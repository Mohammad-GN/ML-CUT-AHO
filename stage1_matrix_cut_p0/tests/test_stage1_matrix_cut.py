"""Unit tests for Stage 1 exact finite-matrix AHO CUT benchmark."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stage1_matrix_cut_p0.src.diagnostics import (
    classify_resonance_outcome,
    compute_block_channel_diagnostics,
    compute_block_resonance_diagnostics,
    compute_delta_r_max_plus,
    compute_reb_max,
    compute_suffix_ell_conv,
    track_invariant_subspace_channel,
)
from stage1_matrix_cut_p0.src.generators import (
    ALL_GENERATORS,
    BLOCK_GENERATORS,
    FULL_GENERATORS,
    GeneratorSpec,
    compute_generator,
    verify_lyapunov_block,
    verify_lyapunov_full,
)
from stage1_matrix_cut_p0.src.hamiltonian import (
    build_aho_hamiltonian,
    build_aho_hamiltonian_analytic,
    is_parity_block_diagonal,
    run_ed_cutoff_convergence,
    split_parity_sectors,
)
from stage1_matrix_cut_p0.src.integrator import compare_step_sizes, integrate_cut


class TestStage1MatrixCUT(unittest.TestCase):
    def test_01_hamiltonian_analytic_agreement_and_symmetries(self) -> None:
        for g, omega, n_cut in [(0.5, 1.0, 20), (1.0, 1.0, 40), (4.0, 2.0, 30)]:
            h_num = build_aho_hamiltonian(n_cut=n_cut, g=g, omega=omega)
            h_ana = build_aho_hamiltonian_analytic(n_cut=n_cut, g=g, omega=omega)
            max_diff = float(np.max(np.abs(h_num - h_ana)))
            self.assertLess(max_diff, 1e-13 * max(1.0, float(np.max(np.abs(h_ana)))))
            self.assertEqual(float(np.max(np.abs(h_num - h_num.T))), 0.0)
            self.assertTrue(is_parity_block_diagonal(h_num, tol=0.0))

    def test_02_ed_cutoff_convergence_ladder(self) -> None:
        expected = {0.5: 80, 1.0: 100, 2.0: 100, 4.0: 120}
        for g, n_exp in expected.items():
            res = run_ed_cutoff_convergence(g=g, omega=1.0, tol=1e-10)
            self.assertTrue(res["converged"])
            self.assertEqual(res["n_cut_star"], n_exp)
            self.assertLess(res["diff_backward_at_star"], 1e-10)
            self.assertLess(res["eps_trunc"], 1e-10)
            self.assertEqual(res["n_cut_verify_lower"], n_exp - 20)
            self.assertEqual(res["n_cut_verify_upper"], n_exp + 20)

    def test_03_generators_antihermiticity_and_lyapunov(self) -> None:
        h = build_aho_hamiltonian(n_cut=14, g=1.0, omega=1.0)
        p_dim = 3
        # Add an inverted Q state below P to test sign-inversion anti-damping
        h_inv = h.copy()
        h_inv[3, 3] = h_inv[2, 2] - 1.5
        h_inv[3, 0] = 0.4
        h_inv[0, 3] = 0.4
        h_inv[3, 2] = 0.5
        h_inv[2, 3] = 0.5
        h_inv = 0.5 * (h_inv + h_inv.T)

        for name in FULL_GENERATORS:
            spec = GeneratorSpec(name=name)
            eta = compute_generator(h_inv, spec, p_dim=p_dim)
            # Anti-Hermiticity
            self.assertLess(float(np.max(np.abs(eta + eta.T))), 1e-14)
            # Zero diagonal
            self.assertEqual(float(np.max(np.abs(np.diag(eta)))), 0.0)
            ly = verify_lyapunov_full(h_inv, eta, spec=spec)
            self.assertLess(ly["rel_error"], 1e-13)
            self.assertLess(ly["closed_form_rel_error"], 1e-13)
            if name in ("wegner", "swm_cut"):
                self.assertTrue(ly["is_non_increasing"])

        for name in BLOCK_GENERATORS:
            spec = GeneratorSpec(name=name)
            eta = compute_generator(h_inv, spec, p_dim=p_dim)
            self.assertLess(float(np.max(np.abs(eta + eta.T))), 1e-14)
            # Strictly zero PP and QQ blocks
            self.assertEqual(float(np.max(np.abs(eta[:p_dim, :p_dim]))), 0.0)
            self.assertEqual(float(np.max(np.abs(eta[p_dim:, p_dim:]))), 0.0)
            ly = verify_lyapunov_block(h_inv, eta, p_dim=p_dim, spec=spec)
            self.assertLess(ly["rel_error"], 1e-13)
            self.assertLess(ly["closed_form_rel_error"], 1e-13)
            if name in ("block_wegner", "block_swm"):
                self.assertTrue(ly["is_non_increasing"])

        # Explicitly verify fixed-sign anti-damps a pure inverted 2-level system
        h_2l_inv = np.array([[2.0, 0.3], [0.3, 1.0]], dtype=np.float64)
        eta_fs = compute_generator(h_2l_inv, GeneratorSpec("fixed_sign_pq"), p_dim=1)
        eta_bs = compute_generator(h_2l_inv, GeneratorSpec("block_swm"), p_dim=1)
        ly_fs = verify_lyapunov_block(h_2l_inv, eta_fs, 1, GeneratorSpec("fixed_sign_pq"))
        ly_bs = verify_lyapunov_block(h_2l_inv, eta_bs, 1, GeneratorSpec("block_swm"))
        self.assertGreater(ly_fs["direct_deriv"], 0.0)
        self.assertLess(ly_bs["direct_deriv"], 0.0)

        # Explicitly verify MKU anti-damps an inverted index-ordered 2-level system
        eta_mku = compute_generator(h_2l_inv, GeneratorSpec("mku"), p_dim=1)
        eta_swm = compute_generator(h_2l_inv, GeneratorSpec("swm_cut"), p_dim=1)
        ly_mku = verify_lyapunov_full(h_2l_inv, eta_mku, GeneratorSpec("mku"))
        ly_swm = verify_lyapunov_full(h_2l_inv, eta_swm, GeneratorSpec("swm_cut"))
        self.assertGreater(ly_mku["direct_deriv"], 0.0)
        self.assertLess(ly_swm["direct_deriv"], 0.0)

    def test_04_fast_backend_matches_numpy_all_generators(self) -> None:
        h = build_aho_hamiltonian(n_cut=12, g=0.5, omega=1.0)
        for name in ALL_GENERATORS:
            spec = GeneratorSpec(name=name)
            dt = 5e-5 if name in ("wegner", "block_wegner") else 1e-3
            ell_max = 2e-3 if name in ("wegner", "block_wegner") else 0.04
            save_dt = 5e-4 if name in ("wegner", "block_wegner") else 0.01

            for parity_split in (True, False):
                r_np = integrate_cut(
                    h, spec, dt=dt, ell_max=ell_max, save_dt=save_dt,
                    p_dim=3, backend="numpy", use_parity_split=parity_split,
                    refine_alerts=False, save_full_final=True,
                )
                r_fast = integrate_cut(
                    h, spec, dt=dt, ell_max=ell_max, save_dt=save_dt,
                    p_dim=3, backend="fast", use_parity_split=parity_split,
                    refine_alerts=False, save_full_final=True,
                )
                h_diff = float(np.max(np.abs(r_np["h_final"] - r_fast["h_final"])))
                r_diff = float(
                    np.max(
                        np.abs(
                            np.asarray(r_np["residuals"])
                            - np.asarray(r_fast["residuals"])
                        )
                    )
                )
                g_diff = abs(r_np["min_stage_gap_all"] - r_fast["min_stage_gap_all"])
                scale = max(1.0, float(np.max(np.abs(h))))
                self.assertLess(h_diff / scale, 1e-13, f"{name} split={parity_split}")
                self.assertLess(r_diff, 1e-13, f"{name} split={parity_split}")
                self.assertLess(g_diff, 1e-12, f"{name} split={parity_split}")

    def test_05_small_aho_rk4_order_and_convergence_all_generators(self) -> None:
        h = build_aho_hamiltonian(n_cut=10, g=0.5, omega=1.0)
        for name in ALL_GENERATORS:
            spec = GeneratorSpec(name=name)
            if name in ("wegner", "block_wegner"):
                dt = 2.5e-6
                ell_max = 0.005
                save_dt = 0.001
            else:
                dt = 2.5e-4
                ell_max = 0.1
                save_dt = 0.02
            r1 = integrate_cut(h, spec, dt=dt, ell_max=ell_max, save_dt=save_dt, p_dim=3)
            r2 = integrate_cut(h, spec, dt=dt / 2, ell_max=ell_max, save_dt=save_dt, p_dim=3)
            r4 = integrate_cut(h, spec, dt=dt / 4, ell_max=ell_max, save_dt=save_dt, p_dim=3)
            cmp = compare_step_sizes(r1, r2, r4)
            self.assertTrue(cmp["pass_dt_dt2_traj"], f"{name}: {cmp}")
            self.assertLess(r4["eps_spec_rel_max"], 1e-11, f"{name}")
            self.assertLess(r4["eps_frob_max"], 1e-11, f"{name}")
            self.assertLess(r4["eps_herm_max"], 1e-14, f"{name}")
            if cmp["empirical_rk4_order"] is not None:
                self.assertGreater(cmp["empirical_rk4_order"], 3.7, f"{name}: {cmp}")

    def test_06_stage_gap_monitoring_and_crossing_localization(self) -> None:
        # Synthetic 3x3 matrix with P={0}, Q={1,2}:
        # H_00 = 2.0, H_11 = 1.9 (initially below H_00), H_22 = 4.0, coupled to push H_00 down
        h0 = np.array(
            [
                [2.0, 0.15, 0.9],
                [0.15, 1.9, 0.0],
                [0.9, 0.0, 4.0],
            ],
            dtype=np.float64,
        )
        spec = GeneratorSpec("block_swm", phi=1.0, delta=0.5)
        res = integrate_cut(
            h0, spec, dt=1e-2, ell_max=0.4, save_dt=0.05, p_dim=1,
            use_parity_split=False, refine_alerts=True,
        )
        self.assertGreaterEqual(res["total_sign_change_steps"], 1)
        crossings = [r for r in res["refinements"] if r["crossing_ell"] is not None]
        self.assertGreaterEqual(len(crossings), 1)
        l_cross = crossings[0]["crossing_ell"]
        # Cross-check with fine-grid integration dt=1e-4
        res_fine = integrate_cut(
            h0, spec, dt=1e-4, ell_max=0.4, save_dt=0.05, p_dim=1,
            use_parity_split=False, refine_alerts=True,
        )
        crossings_fine = [r for r in res_fine["refinements"] if r["crossing_ell"] is not None]
        self.assertGreaterEqual(len(crossings_fine), 1)
        self.assertLess(abs(l_cross - crossings_fine[0]["crossing_ell"]), 1e-6)
        self.assertLess(res["reb_max"], 1e-10)

    def test_07_diagnostics_reb_max_and_resonance_helpers(self) -> None:
        # Strictly decreasing -> Reb_max == 0, Delta_R_max_plus == 0
        dec = [1.0, 0.5, 0.1, 1e-6, 1e-9]
        self.assertEqual(compute_reb_max(dec), 0.0)
        self.assertEqual(compute_delta_r_max_plus(dec), 0.0)
        self.assertEqual(compute_suffix_ell_conv([0, 1, 2, 3, 4], dec, 1e-8), 4.0)

        # Dip below 1e-8 followed by rebound -> NOT converged in strict suffix sense
        dip = [1.0, 1e-9, 1e-5, 1e-4]
        self.assertIsNone(compute_suffix_ell_conv([0, 1, 2, 3], dip, 1e-8))
        self.assertGreater(compute_reb_max(dip), 90.0)
        self.assertAlmostEqual(compute_delta_r_max_plus(dip), 9e-5, places=12)

        # Isolated exact 2-level resonance
        h_2l = np.array([[1.0, 0.2], [0.2, 1.0]], dtype=np.float64)
        rd = compute_block_resonance_diagnostics(h_2l, p_dim=1, norm0=float(np.linalg.norm(h_2l)))
        self.assertEqual(rd["delta_min_pq"], 0.0)
        self.assertAlmostEqual(rd["w_res"], 1.0, places=14)
        cls = classify_resonance_outcome([0.1, 0.1, 0.1], 0.0, 0.0, 0.0)
        self.assertEqual(cls, "stalled_persistent_resonant")

    def test_08_certified_tracker_accuracy_at_n40_g1(self) -> None:
        h = build_aho_hamiltonian(n_cut=40, g=1.0, omega=1.0)
        scale = max(1.0, float(np.max(np.abs(h))))
        for name in ("block_swm", "fixed_sign_pq"):
            spec = GeneratorSpec(name=name, phi=1.0, delta=1.0)
            r_np = integrate_cut(
                h, spec, dt=1e-4, ell_max=0.02, save_dt=0.005,
                p_dim=3, backend="numpy", use_parity_split=True,
                refine_alerts=False, save_full_final=True,
            )
            r_fast = integrate_cut(
                h, spec, dt=1e-4, ell_max=0.02, save_dt=0.005,
                p_dim=3, backend="fast", use_parity_split=True,
                refine_alerts=False, save_full_final=True,
            )
            h_diff = float(np.max(np.abs(r_np["h_final"] - r_fast["h_final"])))
            r_diff = float(
                np.max(
                    np.abs(
                        np.asarray(r_np["residuals"])
                        - np.asarray(r_fast["residuals"])
                    )
                )
            )
            g_diff = abs(r_np["min_stage_gap_all"] - r_fast["min_stage_gap_all"])
            self.assertLess(h_diff / scale, 1e-12, f"{name}: h_diff/scale={h_diff/scale}")
            self.assertLess(r_diff, 1e-12, f"{name}: r_diff={r_diff}")
            self.assertLess(g_diff, 1e-10, f"{name}: g_diff={g_diff}")

    def test_09_fast_non_sign_changing_avoided_crossing_alert(self) -> None:
        # 3x3 avoided crossing: P={0} at 2.00, Q={1,2} at (1.92, 12.0).
        # Gap starts at 0.080 (> 5 * eta_res = 0.05), dips to ~0.0036 (< eta_res = 0.01)
        # WITHOUT changing sign (total_sign_change_steps == 0), then rebounds!
        h0 = np.array(
            [
                [2.00, 0.45, 0.92],
                [0.45, 1.92, 0.0],
                [0.92, 0.0, 12.0],
            ],
            dtype=np.float64,
        )
        spec = GeneratorSpec("block_swm", phi=1.0, delta=0.5)
        for backend in ("fast", "numpy"):
            r = integrate_cut(
                h0, spec, dt=0.04, ell_max=0.40, save_dt=0.04, p_dim=1,
                eta_res=1e-2, backend=backend, use_parity_split=False,
                refine_alerts=True,
            )
            self.assertEqual(r["total_sign_change_steps"], 0, f"{backend}")
            self.assertGreaterEqual(r["n_alerts_recorded"], 1, f"{backend}")
            self.assertGreater(
                r["tracker_diagnostics"]["max_step_gap_speed_bound"], 0.05, f"{backend}"
            )
            self.assertGreaterEqual(len(r["refinements"]), 1, f"{backend}")
            # Deepest-dip bracket tracking resolves the non-sign-changing dip < eta_res
            min_ref = min(x["refined_min_gap"] for x in r["refinements"])
            self.assertLess(min_ref, 1e-2, f"{backend}: min_ref={min_ref}")
            self.assertLess(r["reb_max"], 1e-10, f"{backend}")

        # Verify step-dependent alert catches a case where stage gaps exceed 5*eta_res
        # (fixed 5*eta_res would miss it, while eta_res + 4*dt*||eta_PQ||*||H_PQ|| catches it)
        h_fast = np.array(
            [
                [2.00, 0.45, 0.92],
                [0.45, 1.88, 0.0],
                [0.92, 0.0, 12.0],
            ],
            dtype=np.float64,
        )
        r_short = integrate_cut(
            h_fast, spec, dt=0.04, ell_max=0.04, save_dt=0.04, p_dim=1,
            eta_res=1e-2, backend="fast", use_parity_split=False,
            refine_alerts=True,
        )
        # Over [0, 0.04], stage gap stays > 5*eta_res=0.05, yet step-dependent alert fires!
        self.assertGreater(r_short["min_stage_gap_all"], 0.05)
        self.assertGreaterEqual(r_short["n_alerts_recorded"], 1)

    def test_10_tracker_counters_and_channel_cluster_diagnostics(self) -> None:
        # 1. Verify exported RR counters (hits + refreshes) on N=24, g=0.5 over ell in [0, 1.5]
        h05 = build_aho_hamiltonian(n_cut=24, g=0.5, omega=1.0)
        r_bs = integrate_cut(
            h05, GeneratorSpec("block_swm"), dt=5e-4, ell_max=1.5, save_dt=0.25,
            p_dim=3, backend="fast", use_parity_split=True,
            refine_alerts=False, record_channel_diagnostics=True,
        )
        td_bs = r_bs["tracker_diagnostics"]
        self.assertGreater(td_bs["rr_refreshes"], 0)
        self.assertGreater(td_bs["rr_hits"], 0)
        self.assertEqual(td_bs["rr_fallbacks_full"], 0)
        self.assertGreater(td_bs["max_active_m"], 0)
        self.assertGreaterEqual(td_bs["max_accepted_rho"], 0.0)
        self.assertLessEqual(td_bs["max_accepted_rho"], 1e-13 * max(1.0, td_bs["max_vu_ref"]))
        self.assertEqual(len(r_bs["channel_diag_ckpt"]), len(r_bs["ells"]))
        self.assertEqual(r_bs["channel_diag_ckpt"][0]["positive_channel_count"], 0)

        # Verify Weyl counters and positive inverted-channel diagnostics on N=40, g=1.0
        h = build_aho_hamiltonian(n_cut=40, g=1.0, omega=1.0)
        r_fs = integrate_cut(
            h, GeneratorSpec("fixed_sign_pq"), dt=1e-4, ell_max=0.05, save_dt=0.025,
            p_dim=3, backend="fast", use_parity_split=True,
            refine_alerts=False, record_channel_diagnostics=True,
        )
        td_fs = r_fs["tracker_diagnostics"]
        self.assertGreater(td_fs["weyl_refreshes"], 0)
        self.assertGreater(td_fs["weyl_hits"], 0)
        # Bare AHO g=1.0 has an initially inverted even Q state -> positive channel in fixed_sign_pq
        self.assertGreater(r_fs["channel_diag_ckpt"][0]["positive_channel_count"], 0)
        self.assertGreater(r_fs["channel_diag_ckpt"][0]["positive_channel_sum"], 0.0)

        # 2. Verify cluster-resolved rotation invariance for an exact degenerate Q-cluster
        h_deg = np.array(
            [
                [1.0, 0.30, -0.40, 0.20],
                [0.30, 5.0,  0.00, 0.00],
                [-0.40, 0.0, 5.00, 0.00],
                [0.20, 0.0,  0.00, 9.00],
            ],
            dtype=np.float64,
        )
        # Apply arbitrary orthogonal rotation inside the 2D degenerate Q-cluster {1, 2}
        theta = 0.73
        rot = np.eye(4, dtype=np.float64)
        rot[1:3, 1:3] = np.array(
            [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
        )
        h_rot = rot.T @ h_deg @ rot
        d1 = compute_block_channel_diagnostics(h_deg, "block_swm", p_dim=1, cluster_tol=1e-4)
        d2 = compute_block_channel_diagnostics(h_rot, "block_swm", p_dim=1, cluster_tol=1e-4)
        self.assertEqual(d1["active_clusters"][0]["cluster_dim"], 2)
        self.assertEqual(d2["active_clusters"][0]["cluster_dim"], 2)
        self.assertAlmostEqual(
            d1["active_clusters"][0]["coupling_sq_sum"],
            d2["active_clusters"][0]["coupling_sq_sum"],
            places=13,
        )
        self.assertAlmostEqual(
            d1["active_clusters"][0]["lyapunov_contrib_sum"],
            d2["active_clusters"][0]["lyapunov_contrib_sum"],
            places=13,
        )

        # 3. Verify invariant-subspace tracking across snapshots
        u_cluster_init = np.eye(3, 2, dtype=np.float64)  # spans Q states {0, 1} (the degenerate pair)
        tr = track_invariant_subspace_channel(
            np.stack([h_deg, h_rot]), p_dim=1, u_subspace_init=u_cluster_init,
            p_index=0, cluster_tol=1e-4,
        )
        self.assertEqual(tr["cluster_dim"], [2, 2])
        self.assertAlmostEqual(tr["coupling_norm"][0], 0.5, places=13)
        self.assertAlmostEqual(tr["coupling_norm"][1], 0.5, places=13)


if __name__ == "__main__":
    unittest.main()
