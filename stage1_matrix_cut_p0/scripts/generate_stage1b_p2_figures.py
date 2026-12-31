#!/usr/bin/env python3
"""Generate Stage 1B-P2 diagnostic figures (PNG + SVG).

Run with system python3 (which has matplotlib) and MPLCONFIGDIR=/tmp/mpl_cache:
    MPLCONFIGDIR=/tmp/mpl_cache /usr/bin/python3 stage1_matrix_cut_p0/scripts/generate_stage1b_p2_figures.py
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
SUMMARY_PATH = RESULTS_DIR / "stage1b_p2_summary.json"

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


def make_fig1_decoupling_and_rk4(summary: dict[str, Any]) -> None:
    cases = summary["cases"]
    ed_ext = summary["ed_cutoff_convergence_e0_to_e5"]
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.6))
    ax_r, ax_gap, ax_rk4, ax_br = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # (a) Target residual R_target(ell)
    for gen, col, ls in (("block_swm", "#1f77b4", "-"), ("fixed_sign_pq", "#d62728", "--")):
        rd = cases[gen]["run_dt"]
        ells = np.asarray(rd["ells"], dtype=float)
        r_vals = np.maximum(np.asarray(rd["residuals"], dtype=float), 1e-16)
        ax_r.semilogy(ells, r_vals, color=col, linestyle=ls, linewidth=1.8, label=f"g=2.0 {gen}")
    ax_r.axhline(1e-8, color="black", linestyle=":", linewidth=1.1, label="target 1e-8")
    ax_r.set_xlabel(r"Flow parameter $\ell$")
    ax_r.set_ylabel(r"$R_{\mathrm{target}}(\ell) = \|H_{PQ}\|_F / \|H\|_F$")
    ax_r.set_title(r"(a) Block-decoupling residual at $g=2.0$ ($p=3$)")
    ax_r.legend(loc="upper right", framealpha=0.92)

    # (b) Minimum signed and absolute P-Q gap along full horizon
    for gen, col, ls in (("block_swm", "#1f77b4", "-"), ("fixed_sign_pq", "#d62728", "--")):
        rd = cases[gen]["run_dt"]
        ells = np.asarray(rd["ells"], dtype=float)
        sg = np.asarray(rd["signed_gap_ckpt"], dtype=float)
        ax_gap.plot(ells, sg, color=col, linestyle=ls, linewidth=1.7, label=f"{gen} min signed Q-P")
    ax_gap.axhline(0.0, color="black", linestyle=":", linewidth=1.0, label="zero gap")
    ax_gap.set_xlabel(r"Flow parameter $\ell$")
    ax_gap.set_ylabel(r"$\min_{a,\alpha}(\lambda_\alpha^{(Q)} - \lambda_a^{(P)})$")
    ax_gap.set_title(r"(b) Minimum signed $Q$–$P$ gap along full flow")
    ax_gap.legend(loc="lower right", framealpha=0.92)

    # (c) 2-step RK4 & unitary invariance checks
    metrics = [
        ("traj12", [cases[g]["rk4_comparison"]["traj_diff_dt_dt2"] for g in ("block_swm", "fixed_sign_pq")], 1e-9),
        ("e12", [cases[g]["rk4_comparison"]["energy_diff_dt_dt2"] for g in ("block_swm", "fixed_sign_pq")], 1e-11),
        ("spec_low3", [cases[g]["run_dt"]["eps_spec_low3_max"] for g in ("block_swm", "fixed_sign_pq")], 1e-11),
        ("spec_rel", [cases[g]["run_dt"]["eps_spec_rel_max"] for g in ("block_swm", "fixed_sign_pq")], 1e-11),
        ("frob", [cases[g]["run_dt"]["eps_frob_max"] for g in ("block_swm", "fixed_sign_pq")], 1e-11),
    ]
    x = np.arange(len(metrics))
    w = 0.34
    v_swm = [max(float(m[1][0]), 1e-18) for m in metrics]
    v_fs = [max(float(m[1][1]), 1e-18) for m in metrics]
    ax_rk4.bar(x - w / 2, v_swm, width=w, color="#1f77b4", label="block_swm (primary)")
    ax_rk4.bar(x + w / 2, v_fs, width=w, color="#d62728", alpha=0.85, label="fixed_sign_pq (baseline)")
    ax_rk4.set_yscale("log")
    ax_rk4.set_ylim(1e-18, 1e-7)
    ax_rk4.axhline(1e-9, color="#2ca02c", linestyle=":", linewidth=1.0, label="traj12 tol 1e-9")
    ax_rk4.axhline(1e-11, color="black", linestyle="--", linewidth=1.0, label="e12/spec/Frob tol 1e-11")
    ax_rk4.set_xticks(x)
    ax_rk4.set_xticklabels([m[0] for m in metrics])
    ax_rk4.set_ylabel("Max absolute / relative drift")
    ax_rk4.set_title("(c) 2-step RK4 & unitary invariance checks")
    ax_rk4.legend(ncol=2, loc="upper right", fontsize=7.8, framealpha=0.92)

    # (d) Spectral branch matching (initial N=100 spectrum vs final P-block eigenvalues)
    all6 = ed_ext["levels_E0_to_E5"]
    y_ref = [row["energy_at_N100"] for row in all6]
    for row in all6:
        idx = row["level_index"]
        col_l = "#2ca02c" if row["cutoff_converged_1e10"] else "#7f7f7f"
        ls_l = "-" if row["cutoff_converged_1e10"] else "--"
        tag_l = f"E{idx} (conv)" if row["cutoff_converged_1e10"] else f"λ{idx} (N=100 branch)"
        ax_br.axhline(row["energy_at_N100"], color=col_l, linestyle=ls_l, linewidth=1.0, alpha=0.75)
        ax_br.text(2.42, row["energy_at_N100"], tag_l, va="center", ha="left", fontsize=7.6, color=col_l)

    for xpos, gen, col_g in ((0.6, "block_swm", "#1f77b4"), (1.6, "fixed_sign_pq", "#d62728")):
        bm = cases[gen]["branch_matching"]
        p_rows = bm["p_even_matches"] + bm["p_odd_matches"]
        p_vals = sorted([r["eigenvalue_final"] for r in p_rows])
        q_low = sorted([r["eigenvalue_final"] for r in bm["q_even_lowest3_matches"] + bm["q_odd_lowest3_matches"]])[:3]
        ax_br.scatter([xpos] * len(p_vals), p_vals, s=75, color=col_g, marker="o", zorder=5,
                      label=f"{gen} final H_PP")
        ax_br.scatter([xpos + 0.25] * len(q_low), q_low, s=55, facecolors="none", edgecolors=col_g,
                      marker="s", linewidths=1.4, zorder=5, label=f"{gen} lowest H_QQ")

    ax_br.set_xlim(0.1, 3.35)
    ax_br.set_xticks([0.72, 1.72])
    ax_br.set_xticklabels(["block_swm\n(P / low Q)", "fixed_sign_pq\n(P / low Q)"])
    ax_br.set_ylabel("Energy eigenvalue")
    ax_br.set_title("(d) Final P/Q branch matching vs N=100 spectrum")
    ax_br.legend(loc="upper left", fontsize=7.6, framealpha=0.92)

    fig.suptitle(r"Stage 1B-P2 ($g=2.0$, $p=3$): Mathematical Decoupling, RK4 Checks, and Spectral Branch Matching",
                 fontsize=11.8, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save_fig(fig, "fig_p2_decoupling_and_rk4")


def make_fig2_three_channels_tracking(summary: dict[str, Any]) -> None:
    cases = summary["cases"]
    # Get ordered channel IDs from block_swm
    cids = list(cases["block_swm"]["dense_tracking"]["tracked_channels"].keys())
    n_ch = len(cids)
    fig, axes = plt.subplots(n_ch, 2, figsize=(12.6, 3.2 * n_ch), squeeze=False)

    for r_idx, cid in enumerate(cids):
        ax_sg = axes[r_idx, 0]
        ax_cp = axes[r_idx, 1]
        for gen, col, ls in (("block_swm", "#1f77b4", "-"), ("fixed_sign_pq", "#d62728", "--")):
            dt_res = cases[gen]["dense_tracking"]
            ells = np.asarray(dt_res["ells"], dtype=float)
            ch = dt_res["tracked_channels"][cid]
            hist = ch["history_1e4"]
            sg = np.asarray(hist["signed_gap"], dtype=float)
            cn = np.asarray(hist["coupling_norm"], dtype=float)
            ax_sg.plot(ells, sg, color=col, linestyle=ls, linewidth=1.7, label=f"{gen}")
            for xr in ch["sign_change_refinements"]:
                if xr["crossing_ell"] is not None:
                    ax_sg.axvline(xr["crossing_ell"], color=col, linestyle=":", linewidth=1.1, alpha=0.8)
                    ax_sg.scatter([xr["crossing_ell"]], [0.0], color=col, s=36, zorder=5)
            ax_cp.plot(ells, cn, color=col, linestyle=ls, linewidth=1.7, label=f"{gen}")

        ax_sg.axhline(0.0, color="black", linestyle=":", linewidth=1.0)
        ax_sg.set_ylabel(r"Signed gap $\Delta_k(\ell)$")
        ax_sg.set_title(f"Channel {cid}: tracked signed gap (P-side & Q-side overlap)")
        ax_sg.legend(loc="best", framealpha=0.9)

        ax_cp.set_ylabel(r"Coupling $\|U_P^T H_{PQ} U_Q\|_F$")
        ax_cp.set_title(f"Channel {cid}: tracked coupling amplitude")
        ax_cp.legend(loc="best", framealpha=0.9)
        if r_idx == n_ch - 1:
            ax_sg.set_xlabel(r"Flow parameter $\ell$ (dense window)")
            ax_cp.set_xlabel(r"Flow parameter $\ell$ (dense window)")

    fig.suptitle(r"Stage 1B-P2 ($g=2.0$): Independent Two-Sided Tracking of All Initially Inverted Channels",
                 fontsize=11.8, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save_fig(fig, "fig_p2_three_channels_tracking")


def make_fig3_ed_ladder_and_lyapunov(summary: dict[str, Any]) -> None:
    ed_ext = summary["ed_cutoff_convergence_e0_to_e5"]
    cases = summary["cases"]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8))
    ax_ed, ax_ly = axes[0], axes[1]

    # (a) Independent ED cutoff ladder for E0..E5 at g=2.0
    table = ed_ext["table"]
    e_max = np.asarray(table[-1]["energies_E0_to_E5"], dtype=float)
    ns = [int(row["n_cut"]) for row in table[:-1]]
    cols6 = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    for lvl in range(6):
        errs = [max(abs(row["energies_E0_to_E5"][lvl] - e_max[lvl]), 1e-16) for row in table[:-1]]
        conv = ed_ext["levels_E0_to_E5"][lvl]["cutoff_converged_1e10"]
        ls = "-" if conv else "--"
        tag = f"E{lvl} ({'conv' if conv else 'N=100 branch'})"
        ax_ed.semilogy(ns, errs, marker="o", linestyle=ls, color=cols6[lvl], linewidth=1.5, label=tag)
    ax_ed.axhline(1e-10, color="black", linestyle=":", linewidth=1.1, label="tol 1e-10")
    ax_ed.axvline(100, color="gray", linestyle="-.", linewidth=1.0, label="N*=100")
    ax_ed.set_xlabel(r"Fock cutoff $N_{\mathrm{cut}}$")
    ax_ed.set_ylabel(r"$|E_n(N_{\mathrm{cut}}) - E_n(140)|$")
    ax_ed.set_title(r"(a) Independent ED cutoff ladder for $E_0,\ldots,E_5$ at $g=2.0$")
    ax_ed.legend(ncol=2, loc="upper right", fontsize=7.6, framealpha=0.92)

    # (b) Positive (anti-damped) Lyapunov sum & inverted channel counts on dense window
    for gen, col, ls in (("block_swm", "#1f77b4", "-"), ("fixed_sign_pq", "#d62728", "--")):
        dt_res = cases[gen]["dense_tracking"]
        ells = np.asarray(dt_res["ells"], dtype=float)
        pos_sum = np.asarray([c["positive_channel_sum"] for c in dt_res["channel_diag_dense"]], dtype=float)
        ax_ly.plot(ells, pos_sum, color=col, linestyle=ls, linewidth=1.8, label=f"{gen} positive Lyap sum")
    ax_ly.set_xlim(-0.002, 0.06)
    ax_ly.set_xlabel(r"Flow parameter $\ell$ (zoomed early crossing window)")
    ax_ly.set_ylabel(r"Anti-damped sum $\sum_{c:\,\dot{r}_c > 0} \dot{r}_c(\ell)$")
    ax_ly.set_title(r"(b) Channel-resolved anti-damping on early window ($g=2.0$)")
    ax_ly.legend(loc="upper right", framealpha=0.92)

    fig.suptitle(r"Stage 1B-P2 ($g=2.0$): Independent $E_0$–$E_5$ ED Verification and Anti-Damping Diagnostics",
                 fontsize=11.8, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_fig(fig, "fig_p2_ed_ladder_and_lyapunov")


def main() -> None:
    summary = _load_summary()
    make_fig1_decoupling_and_rk4(summary)
    make_fig2_three_channels_tracking(summary)
    make_fig3_ed_ladder_and_lyapunov(summary)
    print("Generated all 3 Stage 1B-P2 figures (PNG + SVG) in", FIG_DIR, flush=True)


if __name__ == "__main__":
    main()
