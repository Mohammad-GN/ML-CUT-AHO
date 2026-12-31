#!/usr/bin/env python3
"""Generate Stage 1B-P1 diagnostic figures (PNG + SVG).

Run with system python3 (which has matplotlib) and MPLCONFIGDIR=/tmp/mpl_cache:
    MPLCONFIGDIR=/tmp/mpl_cache /usr/bin/python3 stage1_matrix_cut_p0/scripts/generate_stage1b_p1_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

P0_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = P0_DIR / "results"
FIG_DIR = P0_DIR / "figures"
SUMMARY_PATH = RESULTS_DIR / "stage1b_p1_summary.json"

COLORS_G = {
    "0.25": "#1f77b4",
    "0.50": "#ff7f0e",
    "1.00": "#d62728",
}

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "figure.dpi": 160,
    "axes.grid": True,
    "grid.alpha": 0.28,
})


def _load_summary() -> dict[str, Any]:
    with SUMMARY_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=180, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def make_fig1_residuals_and_rk4(summary: dict[str, Any]) -> None:
    cases = summary["cases"]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6))
    ax_r, ax_gap, ax_rk4, ax_inv = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # (a) Target residual R_target(ell)
    for g_key in ("0.25", "0.50", "1.00"):
        col = COLORS_G[g_key]
        for gen, ls, lbl_g in (("block_swm", "-", "block_swm"), ("fixed_sign_pq", "--", "fixed_sign_pq")):
            rd = cases[g_key][gen]["run_dt"]
            ells = np.asarray(rd["ells"], dtype=float)
            r_vals = np.maximum(np.asarray(rd["residuals"], dtype=float), 1e-16)
            ax_r.semilogy(ells, r_vals, color=col, linestyle=ls, linewidth=1.6,
                          label=f"g={g_key} {lbl_g}")
    ax_r.axhline(1e-8, color="black", linestyle=":", linewidth=1.1, label="target 1e-8")
    ax_r.set_xlabel(r"Flow parameter $\ell$")
    ax_r.set_ylabel(r"$R_{\mathrm{target}}(\ell) = \|H_{PQ}\|_F / \|H\|_F$")
    ax_r.set_title(r"(a) Block-decoupling residual ($P=\mathrm{span}\{|0\rangle,|1\rangle,|2\rangle\}$)")
    ax_r.legend(ncol=2, loc="upper right", framealpha=0.92)

    # (b) Minimum P-Q spectral gap along full flow
    for g_key in ("0.25", "0.50", "1.00"):
        col = COLORS_G[g_key]
        for gen, ls in (("block_swm", "-"), ("fixed_sign_pq", "--")):
            rd = cases[g_key][gen]["run_dt"]
            ells = np.asarray(rd["ells"], dtype=float)
            gaps = np.asarray(rd["gap_ckpt"], dtype=float)
            ax_gap.plot(ells, gaps, color=col, linestyle=ls, linewidth=1.5,
                        label=f"g={g_key} {gen}")
    ax_gap.axhline(0.0, color="black", linestyle=":", linewidth=1.0)
    ax_gap.set_xlabel(r"Flow parameter $\ell$")
    ax_gap.set_ylabel(r"$\Delta_{\min}^{PQ}(\ell)$")
    ax_gap.set_title(r"(b) Minimum $P$–$Q$ gap along full trajectory")
    ax_gap.legend(ncol=2, loc="lower right", framealpha=0.92)

    # (c) RK4 step-size convergence checks
    labels_rk4 = []
    traj12_vals, e12_vals, traj24_vals, e24_vals = [], [], [], []
    for g_key in ("0.25", "0.50", "1.00"):
        for gen, short in (("block_swm", "SWM"), ("fixed_sign_pq", "FS")):
            cmp = cases[g_key][gen]["rk4_comparison"]
            labels_rk4.append(f"g={g_key}\n{short}")
            traj12_vals.append(max(float(cmp["traj_diff_dt_dt2"]), 1e-18))
            e12_vals.append(max(float(cmp["energy_diff_dt_dt2"]), 1e-18))
            traj24_vals.append(
                max(float(cmp["traj_diff_dt2_dt4"]), 1e-18)
                if cmp["traj_diff_dt2_dt4"] is not None else np.nan
            )
            e24_vals.append(
                max(float(cmp["energy_diff_dt2_dt4"]), 1e-18)
                if cmp["energy_diff_dt2_dt4"] is not None else np.nan
            )

    x = np.arange(len(labels_rk4))
    w = 0.20
    ax_rk4.bar(x - 1.5 * w, traj12_vals, width=w, label=r"$\Delta R(\Delta\ell,\Delta\ell/2)$", color="#1f77b4")
    ax_rk4.bar(x - 0.5 * w, e12_vals, width=w, label=r"$\Delta E(\Delta\ell,\Delta\ell/2)$", color="#ff7f0e")
    t24_plot = [v if np.isfinite(v) else 0.0 for v in traj24_vals]
    e24_plot = [v if np.isfinite(v) else 0.0 for v in e24_vals]
    ax_rk4.bar(x + 0.5 * w, t24_plot, width=w, label=r"$\Delta R(\Delta\ell/2,\Delta\ell/4)$", color="#2ca02c")
    ax_rk4.bar(x + 1.5 * w, e24_plot, width=w, label=r"$\Delta E(\Delta\ell/2,\Delta\ell/4)$", color="#d62728")
    ax_rk4.set_yscale("log")
    ax_rk4.set_ylim(1e-18, 1e-7)
    ax_rk4.axhline(1e-9, color="#1f77b4", linestyle=":", linewidth=1.0, label="traj12 tol 1e-9")
    ax_rk4.axhline(1e-11, color="#ff7f0e", linestyle="--", linewidth=1.0, label="e12 tol 1e-11")
    ax_rk4.axhline(1e-12, color="#d62728", linestyle="-.", linewidth=1.0, label="e24 tol 1e-12")
    # Annotate strict e24 FAIL if any
    for idx_b, val_b in enumerate(e24_vals):
        if np.isfinite(val_b) and val_b >= 1e-12:
            ax_rk4.annotate(
                f"FAIL\n{val_b:.2e}",
                xy=(idx_b + 1.5 * w, val_b),
                xytext=(idx_b + 1.5 * w, val_b * 18.0),
                ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#d62728",
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.8),
            )
    ax_rk4.set_xticks(x)
    ax_rk4.set_xticklabels(labels_rk4)
    ax_rk4.set_ylabel("Max absolute difference")
    ax_rk4.set_title("(c) RK4 step-size convergence (3-step at g=0.50; 2-step at g=0.25, 1.00)")
    ax_rk4.legend(ncol=2, loc="upper right", fontsize=7.6, framealpha=0.92)

    # (d) Unitary invariance metrics
    low3_v, rel_v, frob_v, herm_v = [], [], [], []
    for g_key in ("0.25", "0.50", "1.00"):
        for gen in ("block_swm", "fixed_sign_pq"):
            rd = cases[g_key][gen]["run_dt"]
            low3_v.append(max(float(rd["eps_spec_low3_max"]), 1e-18))
            rel_v.append(max(float(rd["eps_spec_rel_max"]), 1e-18))
            frob_v.append(max(float(rd["eps_frob_max"]), 1e-18))
            herm_v.append(max(float(rd["eps_herm_max"]), 1e-18))
    ax_inv.bar(x - 1.5 * w, low3_v, width=w, label=r"$\varepsilon_{\mathrm{spec,low3}}$", color="#1f77b4")
    ax_inv.bar(x - 0.5 * w, rel_v, width=w, label=r"$\varepsilon_{\mathrm{spec,rel}}$", color="#ff7f0e")
    ax_inv.bar(x + 0.5 * w, frob_v, width=w, label=r"$\varepsilon_{\mathrm{Frob}}$", color="#2ca02c")
    ax_inv.bar(x + 1.5 * w, herm_v, width=w, label=r"$\varepsilon_{\mathrm{Herm}}$", color="#9467bd")
    ax_inv.set_yscale("log")
    ax_inv.set_ylim(1e-18, 1e-9)
    ax_inv.axhline(1e-11, color="black", linestyle="--", linewidth=1.0, label="spec/Frob tol 1e-11")
    ax_inv.axhline(1e-14, color="#9467bd", linestyle=":", linewidth=1.0, label="Herm tol 1e-14")
    ax_inv.set_xticks(x)
    ax_inv.set_xticklabels(labels_rk4)
    ax_inv.set_ylabel("Max invariance drift")
    ax_inv.set_title("(d) Unitary & Hermiticity invariance along full flow")
    ax_inv.legend(ncol=2, loc="upper right", fontsize=7.8, framealpha=0.92)

    fig.suptitle("Stage 1B-P1: Full-Horizon Block Decoupling, RK4 Checks, and Unitary Invariance",
                 fontsize=12.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save_fig(fig, "fig_p1_residuals_and_rk4")


def make_fig2_dense_early_crossing_and_channels(summary: dict[str, Any]) -> None:
    cases = summary["cases"]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6))
    ax_sgap, ax_coup, ax_pos, ax_tot = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # (a) Dense g=1.0 signed P-Q gap (tracked even-sector lowest Q minus lam2_P)
    for gen, col, ls in (("block_swm", "#1f77b4", "-"), ("fixed_sign_pq", "#d62728", "--")):
        rd = cases["1.00"][gen]["dense_early_run"]
        tr = rd["even_subspace_tracking_and_cluster_sensitivity"]["default_1e4_tracked_history"]
        ells = np.asarray(rd["ells"], dtype=float)
        sgap = np.asarray(tr["signed_gap_qmin_minus_p"], dtype=float)
        ax_sgap.plot(ells, sgap, color=col, linestyle=ls, linewidth=1.8, label=f"g=1.00 {gen}")
    ax_sgap.axhline(0.0, color="black", linestyle=":", linewidth=1.1, label="zero gap (crossing)")
    ax_sgap.set_xlabel(r"Flow parameter $\ell$ (dense early window)")
    ax_sgap.set_ylabel(r"$\lambda_{\min}^{(Q,\mathrm{even})}(\ell) - \lambda_2^{(P,\mathrm{even})}(\ell)$")
    ax_sgap.set_title(r"(a) $g=1.00$ dense early signed gap across level crossing")
    ax_sgap.legend(loc="upper left", framealpha=0.92)

    # (b) Tracked even-sector coupling |H_{2,0}(ell)| at g=1.00
    for gen, col, ls in (("block_swm", "#1f77b4", "-"), ("fixed_sign_pq", "#d62728", "--")):
        rd = cases["1.00"][gen]["dense_early_run"]
        tr = rd["even_subspace_tracking_and_cluster_sensitivity"]["default_1e4_tracked_history"]
        ells = np.asarray(rd["ells"], dtype=float)
        coup = np.asarray(tr["coupling_norm"], dtype=float)
        ax_coup.plot(ells, coup, color=col, linestyle=ls, linewidth=1.8, label=f"g=1.00 {gen}")
    ax_coup.set_xlabel(r"Flow parameter $\ell$ (dense early window)")
    ax_coup.set_ylabel(r"Tracked coupling $\|\widetilde{H}_{2,\alpha_0}(\ell)\|_2$")
    ax_coup.set_title(r"(b) $g=1.00$ tracked even-sector coupling (damped vs anti-damped)")
    ax_coup.legend(loc="upper right", framealpha=0.92)

    # (c) Positive (anti-damped) channel Lyapunov sum on dense [0, 0.15]
    any_pos = False
    for g_key in ("0.25", "0.50", "1.00"):
        col = COLORS_G[g_key]
        for gen, ls in (("block_swm", "-"), ("fixed_sign_pq", "--")):
            rd = cases[g_key][gen]["dense_early_run"]
            ells = np.asarray(rd["ells"], dtype=float)
            pos_sum = np.asarray([c["positive_channel_sum"] for c in rd["channel_diag_ckpt"]], dtype=float)
            if np.max(pos_sum) > 0.0:
                any_pos = True
            ax_pos.plot(ells, pos_sum, color=col, linestyle=ls, linewidth=1.6,
                        label=f"g={g_key} {gen}")
    ax_pos.set_xlabel(r"Flow parameter $\ell$ (dense early window)")
    ax_pos.set_ylabel(r"$\sum_{c:\,\dot{r}_c > 0} \dot{r}_c(\ell)$")
    ax_pos.set_title(r"(c) Anti-damped (positive) channel Lyapunov sum")
    if not any_pos:
        ax_pos.text(0.5, 0.5, "All channels strictly damped (sum = 0)",
                    transform=ax_pos.transAxes, ha="center", va="center")
    ax_pos.legend(ncol=2, loc="upper right", framealpha=0.92)

    # (d) Total Lyapunov damping magnitude -d/dell ||H_PQ||_F^2 on dense [0, 0.15]
    for g_key in ("0.25", "0.50", "1.00"):
        col = COLORS_G[g_key]
        for gen, ls in (("block_swm", "-"), ("fixed_sign_pq", "--")):
            rd = cases[g_key][gen]["dense_early_run"]
            ells = np.asarray(rd["ells"], dtype=float)
            neg_tot = np.maximum(-np.asarray([c["total_lyapunov_deriv"] for c in rd["channel_diag_ckpt"]], dtype=float), 1e-16)
            ax_tot.semilogy(ells, neg_tot, color=col, linestyle=ls, linewidth=1.5,
                            label=f"g={g_key} {gen}")
    ax_tot.set_xlabel(r"Flow parameter $\ell$ (dense early window)")
    ax_tot.set_ylabel(r"$-\frac{d}{d\ell}\|H_{PQ}\|_F^2$")
    ax_tot.set_title(r"(d) Total Lyapunov damping rate on dense early window")
    ax_tot.legend(ncol=2, loc="upper right", framealpha=0.92)

    fig.suptitle("Stage 1B-P1: Dense Early Crossing Resolution and Channel-Resolved Lyapunov Diagnostics",
                 fontsize=12.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save_fig(fig, "fig_p1_dense_early_crossing_and_channels")


def make_fig3_ed_and_spectral_accuracy(summary: dict[str, Any]) -> None:
    ed_p1 = summary["ed_cutoff_convergence"]
    cases = summary["cases"]
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.6))
    ax_ed, ax_err, ax_bnd = axes[0], axes[1], axes[2]

    # (a) ED cutoff convergence ladder (covering E0, E1, E2 only)
    for g_key in ("0.25", "0.50", "1.00"):
        entry = ed_p1[g_key]
        col = COLORS_G[g_key]
        n_star = int(entry["n_cut_star"])
        tag = "new" if g_key == "0.25" else "reused"
        ns = []
        errs = []
        e_ref = np.asarray(entry["energies_ed"], dtype=float)
        # Use stored per-cutoff table energies against max cutoff (N=140)
        table = entry.get("table", [])
        if table:
            e_max = np.asarray(table[-1]["energies"], dtype=float)
            for row in table[:-1]:
                ns.append(int(row["n_cut"]))
                ev = np.asarray(row["energies"], dtype=float)
                errs.append(max(float(np.max(np.abs(ev - e_max))), 1e-16))
            ax_ed.semilogy(ns, errs, marker="o", color=col, linewidth=1.6,
                           label=f"g={g_key} ({tag}, N*={n_star})")
            ax_ed.axvline(n_star, color=col, linestyle=":", linewidth=1.0, alpha=0.7)
    ax_ed.axhline(1e-10, color="black", linestyle="--", linewidth=1.0, label="tol 1e-10")
    ax_ed.set_xlabel(r"Fock cutoff $N_{\mathrm{cut}}$")
    ax_ed.set_ylabel(r"$\max_{n\in\{0,1,2\}} |E_n(N_{\mathrm{cut}}) - E_n(140)|$")
    ax_ed.set_title(r"(a) ED cutoff convergence ($E_0, E_1, E_2$ only)")
    ax_ed.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    # (b) Tier 2 physical energy & excitation-gap errors (Tier 2 PASS cases ONLY)
    pass_labels = []
    e0_v, e1_v, e2_v, g1_v, g2_v = [], [], [], [], []
    excluded = []
    for g_key in ("0.25", "0.50", "1.00"):
        for gen, short in (("block_swm", "SWM"), ("fixed_sign_pq", "FS")):
            gt = cases[g_key][gen]["gates"]
            if gt["tier2_physical_low_energy_pass"]:
                pass_labels.append(f"g={g_key}\n{short}")
                e_arr = gt["physical_energies_err_abs"]
                e0_v.append(max(float(e_arr[0]), 1e-17))
                e1_v.append(max(float(e_arr[1]), 1e-17))
                e2_v.append(max(float(e_arr[2]), 1e-17))
                g1_v.append(max(float(gt["physical_gap_errs_abs"]["E1_minus_E0"]), 1e-17))
                g2_v.append(max(float(gt["physical_gap_errs_abs"]["E2_minus_E0"]), 1e-17))
            else:
                excluded.append(f"g={g_key} {short}")

    x = np.arange(len(pass_labels))
    w = 0.16
    if len(pass_labels) > 0:
        ax_err.bar(x - 2 * w, e0_v, width=w, label=r"$|\Delta E_0|$")
        ax_err.bar(x - 1 * w, e1_v, width=w, label=r"$|\Delta E_1|$")
        ax_err.bar(x + 0 * w, e2_v, width=w, label=r"$|\Delta E_2|$")
        ax_err.bar(x + 1 * w, g1_v, width=w, label=r"$|\Delta(E_1-E_0)|$")
        ax_err.bar(x + 2 * w, g2_v, width=w, label=r"$|\Delta(E_2-E_0)|$")
        ax_err.set_yscale("log")
        ax_err.set_ylim(1e-17, 1e-9)
        ax_err.axhline(1e-10, color="black", linestyle="--", linewidth=1.0, label="Tier 2 tol 1e-10")
        ax_err.set_xticks(x)
        ax_err.set_xticklabels(pass_labels)
    if excluded:
        ax_err.text(0.5, 0.04, "Tier 2 FAIL (excluded): " + ", ".join(excluded),
                    transform=ax_err.transAxes, ha="center", va="bottom",
                    fontsize=7.8, color="#d62728",
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.85))
    ax_err.set_ylabel("Absolute error vs ED")
    ax_err.set_title("(b) Tier 2 PASS physical energy & gap errors")
    ax_err.legend(ncol=2, loc="upper right", fontsize=7.6, framealpha=0.92)

    # (c) Direct energy error vs Weyl bound & second-order diagnostic estimate
    all_labels = []
    actual_v, weyl_v, sec_v = [], [], []
    for g_key in ("0.25", "0.50", "1.00"):
        for gen, short in (("block_swm", "SWM"), ("fixed_sign_pq", "FS")):
            gt = cases[g_key][gen]["gates"]
            all_labels.append(f"g={g_key}\n{short}")
            actual_v.append(max(float(gt["raw_max_diff_vs_ed_diagnostic_only"]), 1e-17))
            weyl_v.append(max(float(gt["weyl_unconditional_bound_final"]), 1e-17))
            sec_v.append(max(float(gt["second_order_diagnostic_estimate_final"]), 1e-17))
    xa = np.arange(len(all_labels))
    wa = 0.25
    ax_bnd.bar(xa - wa, weyl_v, width=wa, label=r"Weyl bound $\|H_{PQ}\|_F$", color="#1f77b4")
    ax_bnd.bar(xa, sec_v, width=wa, label=r"2nd-order diag $\|H_{PQ}\|_F^2/\Delta_{\min}$", color="#ff7f0e")
    ax_bnd.bar(xa + wa, actual_v, width=wa, label=r"Observed $\max_n|E_n^{(P)}-E_n^{\mathrm{ED}}|$", color="#2ca02c")
    ax_bnd.set_yscale("log")
    ax_bnd.set_ylim(1e-17, 1e-2)
    ax_bnd.set_xticks(xa)
    ax_bnd.set_xticklabels(all_labels)
    ax_bnd.set_ylabel("Energy scale")
    ax_bnd.set_title("(c) Direct energy error vs Weyl & 2nd-order estimate")
    ax_bnd.legend(loc="upper left", fontsize=7.6, framealpha=0.92)

    fig.suptitle("Stage 1B-P1: Independent ED Cutoff Verification and Spectral Accuracy",
                 fontsize=12.0, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_fig(fig, "fig_p1_ed_and_spectral_accuracy")


def main() -> None:
    summary = _load_summary()
    make_fig1_residuals_and_rk4(summary)
    make_fig2_dense_early_crossing_and_channels(summary)
    make_fig3_ed_and_spectral_accuracy(summary)
    print("Generated all 3 Stage 1B-P1 figures (PNG + SVG) in", FIG_DIR, flush=True)


if __name__ == "__main__":
    main()
