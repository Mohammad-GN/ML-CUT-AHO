#!/usr/bin/env python3
"""Generate the 5 publication figures (PNG + SVG) for the Stage 1 report.

Run with system python3 (which has matplotlib 3.5.1):
    MPLCONFIGDIR=/tmp/mpl_cache /usr/bin/python3 stage1_matrix_cut/scripts/generate_stage1_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


STAGE1_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = STAGE1_DIR / "results"
FIG_DIR = STAGE1_DIR / "figures"

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})

GEN_COLORS = {
    "mku": "#1f77b4",
    "swm_cut": "#2ca02c",
    "wegner": "#9467bd",
    "block_swm": "#d62728",
    "fixed_sign_pq": "#ff7f0e",
    "block_wegner": "#8c564b",
}

GEN_LABELS = {
    "mku": "MKU",
    "swm_cut": r"SWM-CUT ($\delta=1$)",
    "wegner": "Wegner",
    "block_swm": r"Block-SWM ($\delta=1$)",
    "fixed_sign_pq": r"Fixed-sign $\eta_{P:Q}$",
    "block_wegner": "Block-Wegner",
}


def _save(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png")
    fig.savefig(FIG_DIR / f"{stem}.svg")
    plt.close(fig)


def make_fig1_ed(ed_all: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    gs = sorted(ed_all.keys(), key=float)
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]

    # Panel A: two-sided backward diff vs N_cut
    ax = axes[0]
    for g_str, col in zip(gs, colors):
        ed = ed_all[g_str]
        ns = [r["n_cut"] for r in ed["table"] if r["diff_backward"] is not None]
        db = [max(r["diff_backward"], 1e-16) for r in ed["table"] if r["diff_backward"] is not None]
        ax.semilogy(ns, db, "o-", color=col, lw=1.8, ms=5, label=f"$g = {float(g_str):.1f}$ ($N^*={ed['n_cut_star']}$)")
        n_star = ed["n_cut_star"]
        db_star = max(ed["diff_backward_at_star"], 1e-16)
        ax.semilogy([n_star], [db_star], "*", color=col, ms=12, mec="black", mew=0.6, zorder=5)
    ax.axhline(1e-10, color="black", ls="--", lw=1.1, label=r"Tolerance $10^{-10}$")
    ax.set_xlabel(r"Fock-space cutoff $N_{\mathrm{cut}}$")
    ax.set_ylabel(r"$\max_{n\in\{0,1,2\}} |E_n(N_{\mathrm{cut}}) - E_n(N_{\mathrm{cut}}-20)|$")
    ax.set_title(r"(a) Independent ED Cutoff Ladder ($\omega = 1$)")
    ax.set_xticks([40, 60, 80, 100, 120, 140])
    ax.legend(loc="upper right", frameon=True)

    # Panel B: Selected N* and physical truncation error eps_trunc
    ax = axes[1]
    g_vals = [float(g_str) for g_str in gs]
    n_stars = [ed_all[g_str]["n_cut_star"] for g_str in gs]
    eps_t = [max(ed_all[g_str]["eps_trunc"], 1e-16) for g_str in gs]
    bars = ax.bar(range(len(g_vals)), n_stars, color=colors, alpha=0.82, edgecolor="black", lw=0.7)
    ax.set_xticks(range(len(g_vals)))
    ax.set_xticklabels([f"$g={g:.1f}$" for g in g_vals])
    ax.set_ylabel(r"Selected interior cutoff $N_{\mathrm{cut}}^*$")
    ax.set_ylim(0, 155)
    ax.set_title(r"(b) Selected $N_{\mathrm{cut}}^*$ and Forward Error $\epsilon_{\mathrm{trunc}}$")
    for b, n_s, et in zip(bars, n_stars, eps_t):
        ax.text(
            b.get_x() + b.get_width() / 2,
            n_s + 3.5,
            f"$N^*={n_s}$\n" + r"$\epsilon_{\mathrm{trunc}}=$" + f"{et:.1e}",
            ha="center", va="bottom", fontsize=8.2,
        )

    fig.tight_layout()
    _save(fig, "fig1_ed_cutoff_convergence")


def make_fig2_resonance(res_data: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.8))

    # Panel A: Test R1 isolated 2-level persistent stalling
    ax = axes[0, 0]
    r1 = res_data["R1"]["results"]
    for gname, ls in (("block_swm", "-"), ("block_wegner", "--")):
        rd = r1[gname]["run_dt"]
        ax.plot(rd["ells"], rd["residuals"], ls=ls, lw=2.0, color=GEN_COLORS[gname],
                label=f"{GEN_LABELS[gname]} (max|dR0|={r1[gname]['max_dev_from_r0']:.1e})")
    ax.set_xlabel(r"Flow parameter $\ell$")
    ax.set_ylabel(r"$R_{\mathrm{target}}(\ell)$")
    ax.set_title(r"(a) Test R1: Isolated $2\times 2$ Exact Resonance ($E_0=E_1, v=0.2$)")
    ax.set_ylim(0.0, 0.25)
    ax.legend(loc="lower right", frameon=True)

    # Panel B: Test R2 eps_gap = -0.2 (Block-SWM vs Fixed-Sign)
    ax = axes[0, 1]
    c_inv = res_data["R2"]["-0.2"]
    for gname, ls in (("block_swm", "-"), ("fixed_sign_pq", "--")):
        rd = c_inv["generators"][gname]["run_dt"]
        ax.semilogy(rd["ells"], np.maximum(rd["residuals"], 1e-16), ls=ls, lw=2.0,
                    color=GEN_COLORS[gname],
                    label=f"{GEN_LABELS[gname]} ($R_{{\\mathrm{{target}}}}$, Reb={rd['reb_max']:.1e})")
        sh = c_inv["generators"][gname]["shifted_channel_history"]
        ax.semilogy(rd["ells"], np.maximum(np.array(sh["coupling_abs"]) / rd["norm0"], 1e-16),
                    ls=":", lw=1.7, color=GEN_COLORS[gname],
                    label=f"{GEN_LABELS[gname]} ($|\\widetilde{{H}}_{{2,0}}|/\\|H(0)\\|_F$)")
    ax.axhline(1e-8, color="black", ls="--", lw=0.9, alpha=0.6)
    ax.set_xlabel(r"Flow parameter $\ell$")
    ax.set_ylabel("Normalized residual / shifted coupling")
    ax.set_title(r"(b) Test R2 ($\epsilon_{\mathrm{gap}}=-0.2$): Inverted-$Q$ Contrast")
    ax.legend(loc="best", fontsize=7.6, frameon=True)

    # Panel C: Test R2 Block-SWM residuals for all eps_gap
    ax = axes[1, 0]
    eps_styles = [("-0.2", "#d62728", "-"), ("0.0", "#9467bd", "--"),
                  ("0.001", "#1f77b4", "-."), ("0.1", "#2ca02c", ":")]
    for eps_s, col, ls in eps_styles:
        rd = res_data["R2"][eps_s]["generators"]["block_swm"]["run_dt"]
        cls = res_data["R2"][eps_s]["generators"]["block_swm"]["classification"]
        ax.semilogy(rd["ells"], np.maximum(rd["residuals"], 1e-16), ls=ls, lw=1.9, color=col,
                    label=rf"$\epsilon_{{\mathrm{{gap}}}}={float(eps_s):+.3g}$ ({cls.replace('_', ' ')})")
    ax.axhline(1e-8, color="black", ls="--", lw=0.9, alpha=0.6)
    ax.set_xlabel(r"Flow parameter $\ell$")
    ax.set_ylabel(r"$R_{\mathrm{target}}(\ell)$")
    ax.set_title(r"(c) Test R2: Block-SWM $R_{\mathrm{target}}(\ell)$ Across $\epsilon_{\mathrm{gap}}$")
    ax.legend(loc="best", fontsize=7.6, frameon=True)

    # Panel D: Test R2 gap & W_res diagnostics for eps_gap = 0.0 and 1e-3
    ax = axes[1, 1]
    for eps_s, col in (("0.0", "#9467bd"), ("0.001", "#1f77b4")):
        rd = res_data["R2"][eps_s]["generators"]["block_swm"]["run_dt"]
        ax.semilogy(rd["ells"], np.maximum(rd["gap_ckpt"], 1e-16), "-", lw=1.9, color=col,
                    label=rf"$\Delta_{{\min}}^{{PQ}}$ ($\epsilon={float(eps_s):.3g}$)")
    ax.axhline(1e-2, color="black", ls="--", lw=0.9, label=r"Resonance band $\eta_{\mathrm{res}}=10^{-2}$")
    ax.set_xlabel(r"Flow parameter $\ell$")
    ax.set_ylabel(r"Minimum spectral separation $\Delta_{\min}^{PQ}(\ell)$")
    ax.set_title(r"(d) Test R2: Gap Evolution ($\epsilon_{\mathrm{gap}}=0, 10^{-3}$)")
    ax_r = ax.twinx()
    for eps_s, col in (("0.0", "#9467bd"), ("0.001", "#1f77b4")):
        rd = res_data["R2"][eps_s]["generators"]["block_swm"]["run_dt"]
        wr = [0.0 if v is None else v for v in rd["w_res_ckpt"]]
        ax_r.plot(rd["ells"], wr, ":", lw=1.6, color=col, alpha=0.85,
                  label=rf"$W_{{\mathrm{{res}}}}$ ($\epsilon={float(eps_s):.3g}$)")
    ax_r.set_ylabel(r"Diagnostic fraction $W_{\mathrm{res}}(\ell)$")
    ax_r.set_ylim(-0.05, 1.1)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right", fontsize=7.5, frameon=True)

    fig.tight_layout()
    _save(fig, "fig2_resonance_r1_r2")


def make_fig3_residuals(phys_data: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.8))
    gs = (0.5, 1.0, 2.0, 4.0)
    styles = [("-", 1.9), ("--", 1.8), ("-.", 1.8), (":", 1.9)]

    # Top row: Objective 1 (mku, swm_cut)
    for col_idx, gname in enumerate(("mku", "swm_cut")):
        ax = axes[0, col_idx]
        for g, (ls, lw) in zip(gs, styles):
            item = phys_data[f"phys_{gname}_g{g:.1f}"]
            rd = item["run_dt"]
            lc = rd["ell_conv_1e8"]
            lc_str = f"{lc:.2f}" if lc is not None else "n/c"
            ax.semilogy(rd["ells"], np.maximum(rd["residuals"], 1e-16), ls=ls, lw=lw,
                        label=rf"$g={g:.1f}$ ($N^*={item['n_cut']}$, $\ell_{{10^{{-8}}}}={lc_str}$)")
        ax.axhline(1e-8, color="black", ls="--", lw=0.9, alpha=0.6)
        ax.set_xlabel(r"Flow parameter $\ell$")
        ax.set_ylabel(r"$R_{\mathrm{full}}(\ell)$")
        ax.set_title(f"Objective 1 (Full Diag): {GEN_LABELS[gname]}")
        ax.legend(loc="best", fontsize=8.0, frameon=True)

    # Bottom row: Objective 2 (block_swm, fixed_sign_pq)
    for col_idx, gname in enumerate(("block_swm", "fixed_sign_pq")):
        ax = axes[1, col_idx]
        for g, (ls, lw) in zip(gs, styles):
            item = phys_data[f"phys_{gname}_g{g:.1f}"]
            rd = item["run_dt"]
            lc = rd["ell_conv_1e8"]
            lc_str = f"{lc:.2f}" if lc is not None else "n/c"
            ax.semilogy(rd["ells"], np.maximum(rd["residuals"], 1e-16), ls=ls, lw=lw,
                        label=rf"$g={g:.1f}$ ($N^*={item['n_cut']}$, $\ell_{{10^{{-8}}}}={lc_str}$)")
        ax.axhline(1e-8, color="black", ls="--", lw=0.9, alpha=0.6)
        ax.set_xlabel(r"Flow parameter $\ell$")
        ax.set_ylabel(r"$R_{\mathrm{target}}(\ell)$")
        ax.set_title(f"Objective 2 (Fixed Block $P$): {GEN_LABELS[gname]}")
        ax.legend(loc="best", fontsize=8.0, frameon=True)

    fig.tight_layout()
    _save(fig, "fig3_physical_residuals_by_objective")


def make_fig4_gap_and_swapping(phys_data: dict, ed_all: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.8))
    gs = (0.5, 1.0, 2.0, 4.0)

    for ax, g in zip(axes.flat, gs):
        item = phys_data[f"phys_block_swm_g{g:.1f}"]
        rd = item["run_dt"]
        ells = rd["ells"]
        ep_arr = np.asarray(rd["ep_ckpt"], dtype=np.float64)
        eq_arr = np.asarray(rd["eq_low3_ckpt"], dtype=np.float64)
        ed = ed_all[str(g)]["energies_ed"]

        for k in range(ep_arr.shape[1]):
            ax.plot(ells, ep_arr[:, k], "-", lw=1.9, color=["#1f77b4", "#2ca02c", "#d62728"][k],
                    label=rf"$\lambda_{k}^{{(P)}}(\ell)$")
            ax.axhline(ed[k], color=["#1f77b4", "#2ca02c", "#d62728"][k], ls=":", lw=1.0, alpha=0.7)
        for k in range(min(2, eq_arr.shape[1])):
            ax.plot(ells, eq_arr[:, k], "--", lw=1.6, color=["#7f7f7f", "#9467bd"][k],
                    label=rf"$\lambda_{k}^{{(Q)}}(\ell)$")

        ok = rd["energy_info"]["no_level_swapping_ordering"]
        xings = rd["total_sign_change_steps"]
        status = "NO SWAP" if ok else "LEVEL SWAP"
        ax.set_title(
            rf"$g={g:.1f}$ ($N^*={item['n_cut']}$): Block-SWM ({status}, crossings={xings})"
        )
        ax.set_xlabel(r"Flow parameter $\ell$")
        ax.set_ylabel("Block eigenvalues")
        ax.legend(loc="best", ncol=2, fontsize=7.6, frameon=True)

    fig.tight_layout()
    _save(fig, "fig4_spectral_gap_and_level_swapping")


def make_fig5_rk4_and_stiffness(phys_data: dict, obj1_ref: dict, weg_data: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3))

    # Panel A: Spectral drift epsilon_spec_rel vs dt at g=0.5 (Objective 1 refinement vs Block-SWM)
    ax = axes[0]
    for gname in ("mku", "swm_cut"):
        rows = obj1_ref["generators"][gname]
        dts = [r["dt"] for r in rows]
        srels = [max(r["eps_spec_rel_max"], 1e-16) for r in rows]
        ax.loglog(dts, srels, "o-", lw=1.8, ms=5, color=GEN_COLORS[gname],
                  label=f"{GEN_LABELS[gname]} (Obj 1, $\\ell\\le 0.05$)")
    # Overlay Block-SWM & Fixed-Sign at g=0.5 from main sweep (dt, dt/2, dt/4)
    for gname in ("block_swm", "fixed_sign_pq"):
        it = phys_data[f"phys_{gname}_g0.5"]
        dts = [it["run_dt"]["dt"], it["run_dt2_summary"]["dt"]]
        srels = [it["run_dt"]["eps_spec_rel_max"], it["run_dt2_summary"]["eps_spec_rel_max"]]
        if it["run_dt4_summary"] is not None:
            dts.append(it["run_dt4_summary"]["dt"])
            srels.append(it["run_dt4_summary"]["eps_spec_rel_max"])
        ax.loglog(dts, np.maximum(srels, 1e-16), "s--", lw=1.7, ms=5,
                  color=GEN_COLORS[gname], label=f"{GEN_LABELS[gname]} (Obj 2, $\\ell\\le 3.5$)")
    # O(dt^4) reference slope
    dt_ref = np.array([1e-6, 1e-5])
    ax.loglog(dt_ref, 5e-12 * (dt_ref / 1e-6) ** 4, "k:", lw=1.2, label=r"$\mathcal{O}(\Delta\ell^4)$ slope")
    ax.axhline(1e-11, color="black", ls="--", lw=0.9)
    ax.set_xlabel(r"Step size $\Delta\ell$")
    ax.set_ylabel(r"$\epsilon_{\mathrm{spec,rel}}$")
    ax.set_title(r"(a) Spectral Drift vs. $\Delta\ell$ ($g=0.5, N^*=80$)")
    ax.legend(loc="best", fontsize=7.4, frameon=True)

    # Panel B: Trajectory RK4 convergence errors |R(dt)-R(dt/2)| across g
    ax = axes[1]
    g_vals = [0.5, 1.0, 2.0, 4.0]
    x = np.arange(len(g_vals))
    w = 0.2
    for idx, gname in enumerate(("mku", "swm_cut", "block_swm", "fixed_sign_pq")):
        vals = [max(phys_data[f"phys_{gname}_g{g:.1f}"]["rk4_comparison"]["traj_diff_dt_dt2"], 1e-16) for g in g_vals]
        ax.bar(x + (idx - 1.5) * w, vals, width=w, color=GEN_COLORS[gname],
               edgecolor="black", lw=0.4, label=GEN_LABELS[gname])
    ax.set_yscale("log")
    ax.axhline(1e-9, color="black", ls="--", lw=0.9, label=r"Threshold $10^{-9}$")
    ax.set_xticks(x)
    ax.set_xticklabels([f"$g={g:.1f}$" for g in g_vals])
    ax.set_ylabel(r"$\max_j |R^{(\Delta\ell)}(\ell_j) - R^{(\Delta\ell/2)}(\ell_j)|$")
    ax.set_title(r"(b) RK4 $\Delta\ell$ vs. $\Delta\ell/2$ Trajectory Agreement")
    ax.legend(loc="best", fontsize=7.4, frameon=True)

    # Panel C: Quadratic stiffness step-count lower bound for Wegner & Block-Wegner
    ax = axes[2]
    for gname in ("wegner", "block_wegner"):
        est = [weg_data[str(g)]["short_window_runs"][gname]["estimated_steps_to_1e8"] for g in g_vals]
        ax.semilogy(g_vals, est, "o-", lw=2.0, ms=6, color=GEN_COLORS[gname],
                    label=f"{GEN_LABELS[gname]} (est. steps to $10^{{-8}}$)")
    # Compare with actual Block-SWM / Fixed-Sign step counts to reach 1e-8 (where converged)
    bs_steps = []
    bs_gs = []
    for g in g_vals:
        it = phys_data[f"phys_block_swm_g{g:.1f}"]
        lc = it["run_dt"]["ell_conv_1e8"]
        if lc is not None:
            bs_gs.append(g)
            bs_steps.append(lc / it["run_dt"]["dt"])
    if bs_gs:
        ax.semilogy(bs_gs, bs_steps, "s--", lw=2.0, ms=6, color=GEN_COLORS["block_swm"],
                    label=r"Block-SWM (actual steps to $10^{-8}$)")
    ax.set_xlabel(r"Coupling $g$")
    ax.set_ylabel(r"Explicit RK4 step count to $10^{-8}$")
    ax.set_title(r"(c) Stiffness Step-Count Scaling")
    ax.legend(loc="best", fontsize=7.8, frameon=True)

    fig.tight_layout()
    _save(fig, "fig5_rk4_convergence_and_stiffness")


def main() -> None:
    with (RESULTS_DIR / "stage1_summary.json").open("r", encoding="utf-8") as fh:
        s = json.load(fh)
    make_fig1_ed(s["ed_cutoff_convergence"])
    make_fig2_resonance(s["resonance"])
    make_fig3_residuals(s["physical_bounded"])
    make_fig4_gap_and_swapping(s["physical_bounded"], s["ed_cutoff_convergence"])
    make_fig5_rk4_and_stiffness(
        s["physical_bounded"], s["objective1_refinement_g05"], s["wegner_stiffness"]
    )
    print(f"Generated 5 figures (PNG + SVG) in {FIG_DIR}")


if __name__ == "__main__":
    main()
