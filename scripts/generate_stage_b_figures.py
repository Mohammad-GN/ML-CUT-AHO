#!/usr/bin/env python3
"""Part III: Generate publication-quality PNG and SVG figures from docs/data/ raw files.

Reads ONLY saved machine-readable data under ``docs/data/`` and writes PNG (300 DPI)
and SVG figures into ``docs/figures/``:
  1. fig1_rod_comparison_m4_m6.{png,svg}     — M=4 and M=6 ROD(l) vs ell (log scale)
  2. fig2_m6_per_group_residuals.{png,svg}   — M=6 per-group residuals vs ell at g=0.5
  3. fig3_m6_weights_vs_g.{png,svg}          — 4 optimized M=6 group weights vs g + stability map
  4. fig4_m6_direct_vs_transfer.{png,svg}    — Direct OPT vs Transferred alpha*(0.5) vs MKU
  5. fig5_ed_energy_errors.{png,svg}         — E0, E1, E2 absolute errors vs ED (M=4 & M=6, log scale)
  6. fig6_m6_g1_divergence.{png,svg}         — M=6 g=1.0 step-size halving + l_div(g) across g in [0.75, 4]

Usage (using system python3 with matplotlib):
    python3 scripts/generate_stage_b_figures.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "docs" / "data"
FIG_DIR = PROJECT_ROOT / "docs" / "figures"

plt.rcParams.update({
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10.5,
    "legend.fontsize": 9.0,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
})


def _save(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    study = json.loads((DATA_DIR / "m6_coupling_study.json").read_text(encoding="utf-8"))
    trajs = json.loads((DATA_DIR / "plot_trajectories.json").read_text(encoding="utf-8"))
    m4_rob = json.loads((PROJECT_ROOT / "docs" / "stage_b_o4_mh_robustness_results.json").read_text(encoding="utf-8"))
    m4_short = json.loads((PROJECT_ROOT / "docs" / "stage_b_o4_omin_results.json").read_text(encoding="utf-8"))

    # --- Figure 1: M=4 and M=6 ROD vs ell (g=0.5, omega=1.0) ---
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), sharey=True)
    ax = axes[0]
    for tag, label, ls, col in (
        ("mku", "M=4 MKU ($\\alpha=1$)", "-", "#1f77b4"),
        ("short_l1", "M=4 Short-Horizon ($\\ell_T=1$)", "--", "#d62728"),
        ("multi_l125", "M=4 Multi-Horizon ($\\ell\\in\\{1,2,5\\}$)", "-", "#2ca02c"),
    ):
        d = trajs["m4_g05"][tag]
        ax.semilogy(d["ell"], np.maximum(d["rod"], 1e-18), ls, color=col, lw=2.0, label=label)
    ax.axhline(1e-6, color="gray", ls=":", lw=1.0)
    ax.axhline(1e-8, color="gray", ls="-.", lw=1.0)
    ax.set_title("DeepCUT M=4 ($g=0.5, \\omega=1.0$)")
    ax.set_xlabel("Flow parameter $\\ell$")
    ax.set_ylabel("Weighted residual $\\mathrm{ROD}_w(\\ell)$")
    ax.set_xlim(0, 10)
    ax.set_ylim(1e-17, 5.0)
    ax.legend(loc="lower left")

    ax = axes[1]
    for tag, label, ls, col in (
        ("mku", "M=6 MKU ($\\alpha=1$)", "-", "#1f77b4"),
        ("direct_opt", "M=6 4-Group Multi-Horizon ($\\ell\\in\\{1,2,5\\}$)", "-", "#2ca02c"),
    ):
        d = trajs["m6_stable"]["0.500"][tag]
        ax.semilogy(d["ell"], np.maximum(d["rod"], 1e-18), ls, color=col, lw=2.0, label=label)
    ax.axhline(1e-6, color="gray", ls=":", lw=1.0, label="$10^{-6}$ threshold")
    ax.axhline(1e-8, color="gray", ls="-.", lw=1.0, label="$10^{-8}$ threshold")
    ax.set_title("DeepCUT M=6 ($g=0.5, \\omega=1.0$)")
    ax.set_xlabel("Flow parameter $\\ell$")
    ax.set_xlim(0, 10)
    ax.legend(loc="lower left")

    fig.suptitle("Generator-Independent Off-Diagonal Residual $\\mathrm{ROD}_w(\\ell)$: M=4 vs M=6", y=1.02)
    fig.tight_layout()
    _save(fig, "fig1_rod_comparison_m4_m6")

    # --- Figure 2: M=6 Per-Group Residuals vs ell (g=0.5) ---
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), sharey=True)
    grp_labels = [
        "Group 0: $O_{\\min}\\in\\{1,2,3\\}$ (size 7)",
        "Group 1: $O_{\\min}=4$ (size 2)",
        "Group 2: $O_{\\min}=5$ (size 2)",
        "Group 3: $O_{\\min}=6$ (size 2)",
    ]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    for idx, (tag, title) in enumerate((("mku", "M=6 Standard MKU ($g=0.5$)"), ("direct_opt", "M=6 4-Group Multi-Horizon ($g=0.5$)"))):
        ax = axes[idx]
        d = trajs["m6_stable"]["0.500"][tag]
        ell = np.array(d["ell"])
        pg = np.array(d["per_group"])
        for c in range(4):
            ax.semilogy(ell, np.maximum(pg[:, c], 1e-20), color=colors[c], lw=1.9, label=grp_labels[c])
        ax.axhline(1e-8, color="gray", ls="-.", lw=1.0)
        ax.set_title(title)
        ax.set_xlabel("Flow parameter $\\ell$")
        ax.set_xlim(0, 10)
        ax.set_ylim(1e-19, 5.0)
        if idx == 0:
            ax.set_ylabel("Per-group residual $R_c(\\ell)$")
        ax.legend(loc="lower left", fontsize=8.5)
    fig.suptitle("M=6 Per-Group Residual Evolution at $g=0.5, \\omega=1.0$", y=1.02)
    fig.tight_layout()
    _save(fig, "fig2_m6_per_group_residuals")

    # --- Figure 3: Optimized M=6 Group Weights vs g ---
    gs = study["stable_nonzero_couplings"]
    alphas = np.array([
        study["stable_comparisons"][f"{g:.3f}"]["optimization"]["optimized_group_alpha"]
        for g in gs
    ])
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    markers = ["o", "s", "^", "D"]
    for c in range(4):
        ax.plot(gs, alphas[:, c], marker=markers[c], lw=2.0, ms=7, color=colors[c], label=grp_labels[c])
    ax.axhline(1.0, color="black", ls="--", lw=1.2, label="MKU baseline ($\\alpha_c=1$)")
    ax.axvspan(0.625, 0.75, color="#d62728", alpha=0.14, label="M=6 MKU stability boundary $g_c\\in(0.625, 0.75)$")
    ax.set_title("Optimized M=6 4-Group Weights $\\alpha_c^*(g)$ Across Stable Couplings")
    ax.set_xlabel("Dimensionless coupling $g$ ($\\omega=1.0$)")
    ax.set_ylabel("Group weight $\\alpha_c$")
    ax.set_xlim(0.18, 0.78)
    ax.set_ylim(0.3, 1.65)
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    _save(fig, "fig3_m6_weights_vs_g")

    # --- Figure 4: Direct OPT vs Transferred alpha*(0.50) vs MKU ---
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    x = np.arange(len(gs))
    width = 0.25
    l8_mku = [study["stable_comparisons"][f"{g:.3f}"]["mku"]["l_conv_1e8"] for g in gs]
    l8_dir = [study["stable_comparisons"][f"{g:.3f}"]["direct_opt"]["l_conv_1e8"] for g in gs]
    l8_trn = [study["stable_comparisons"][f"{g:.3f}"]["transferred_050"]["l_conv_1e8"] for g in gs]

    ax = axes[0]
    ax.bar(x - width, l8_mku, width, label="MKU ($\\alpha=1$)", color="#1f77b4")
    ax.bar(x, l8_dir, width, label="Direct OPT $\\alpha^*(g)$", color="#2ca02c")
    ax.bar(x + width, l8_trn, width, label="Transferred $\\alpha^*(0.50)$", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels([f"$g={g:.3f}$" for g in gs])
    ax.set_ylabel("Flow parameter $\\ell(10^{-8})$ (lower is faster)")
    ax.set_title("M=6 Threshold Crossing $\\ell(10^{-8})$")
    ax.legend(loc="upper left")

    ax = axes[1]
    for g_key, col, ls in (("0.250", "#1f77b4", "-"), ("0.625", "#d62728", "-")):
        d_m = trajs["m6_stable"][g_key]["mku"]
        d_d = trajs["m6_stable"][g_key]["direct_opt"]
        d_t = trajs["m6_stable"][g_key]["transferred_050"]
        ax.semilogy(d_m["ell"], np.maximum(d_m["rod"], 1e-18), ls=":", color=col, lw=1.6, label=f"$g={float(g_key):.3f}$ MKU")
        ax.semilogy(d_d["ell"], np.maximum(d_d["rod"], 1e-18), ls="-", color=col, lw=2.0, label=f"$g={float(g_key):.3f}$ Direct OPT")
        ax.semilogy(d_t["ell"], np.maximum(d_t["rod"], 1e-18), ls="--", color=col, lw=1.6, label=f"$g={float(g_key):.3f}$ Transferred")
    ax.axhline(1e-8, color="gray", ls="-.", lw=1.0)
    ax.set_xlim(0, 8)
    ax.set_ylim(1e-14, 5.0)
    ax.set_xlabel("Flow parameter $\\ell$")
    ax.set_ylabel("$\\mathrm{ROD}_w(\\ell)$")
    ax.set_title("Weight Transfer Trajectories at $g=0.250$ and $g=0.625$")
    ax.legend(loc="lower left", fontsize=8.0, ncol=2)
    fig.suptitle("M=6 Direct Optimization vs Transferred $\\alpha^*(0.50)$ vs Standard MKU", y=1.02)
    fig.tight_layout()
    _save(fig, "fig4_m6_direct_vs_transfer")

    # --- Figure 5: E0, E1, E2 Absolute Errors vs ED (M=4 and M=6, log scale) ---
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))
    levels = ["$|\\Delta E_0|$", "$|\\Delta E_1|$", "$|\\Delta E_2|$"]
    x3 = np.arange(3)
    w = 0.25

    ax = axes[0]
    e_m4_mku = m4_rob["mku_baselines"]["0.5"]["abs_energy_errors_vs_ed"]
    e_m4_sh = m4_short["experiments"]["0.5"]["validation_opt"]["abs_energy_errors_vs_ed"]
    e_m4_mh = m4_rob["lambda_sensitivity_g05"]["0.0"]["validation_dt_1e3"]["abs_energy_errors_vs_ed"]
    ax.bar(x3 - w, e_m4_mku, w, label="M=4 MKU", color="#1f77b4")
    ax.bar(x3, e_m4_sh, w, label="M=4 Short ($\\ell=1$)", color="#d62728")
    ax.bar(x3 + w, e_m4_mh, w, label="M=4 Multi ($\\ell\\in\\{1,2,5\\}$)", color="#2ca02c")
    ax.set_yscale("log")
    ax.set_xticks(x3)
    ax.set_xticklabels(levels)
    ax.set_ylabel("Absolute energy error vs ED (log scale)")
    ax.set_title("M=4 Spectral Errors at $g=0.50$")
    ax.set_ylim(1e-5, 1e-1)
    ax.legend(loc="upper left")

    ax = axes[1]
    e_m6_mku = study["stable_comparisons"]["0.500"]["mku"]["abs_energy_errors_vs_ed"]
    e_m6_dir = study["stable_comparisons"]["0.500"]["direct_opt"]["abs_energy_errors_vs_ed"]
    e_m6_mku_25 = study["stable_comparisons"]["0.250"]["mku"]["abs_energy_errors_vs_ed"]
    e_m6_dir_25 = study["stable_comparisons"]["0.250"]["direct_opt"]["abs_energy_errors_vs_ed"]
    w4 = 0.19
    ax.bar(x3 - 1.5 * w4, e_m6_mku_25, w4, label="M=6 MKU ($g=0.25$)", color="#aec7e8")
    ax.bar(x3 - 0.5 * w4, e_m6_dir_25, w4, label="M=6 OPT ($g=0.25$)", color="#98df8a")
    ax.bar(x3 + 0.5 * w4, e_m6_mku, w4, label="M=6 MKU ($g=0.50$)", color="#1f77b4")
    ax.bar(x3 + 1.5 * w4, e_m6_dir, w4, label="M=6 OPT ($g=0.50$)", color="#2ca02c")
    ax.set_yscale("log")
    ax.set_xticks(x3)
    ax.set_xticklabels(levels)
    ax.set_ylabel("Absolute energy error vs ED (log scale)")
    ax.set_title("M=6 Spectral Errors at $g=0.25$ and $g=0.50$")
    ax.set_ylim(1e-6, 1e-1)
    ax.legend(loc="upper left", fontsize=8.5)
    fig.suptitle("Independent ED Spectral Validation (ED Never Used in Optimization Loss)", y=1.02)
    fig.tight_layout()
    _save(fig, "fig5_ed_energy_errors")

    # --- Figure 6: M=6 g=1.0 Divergence Diagnostic + l_div(g) across g in [0.75, 4] ---
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))
    ax = axes[0]
    div_curves = trajs["m6_g1_divergence_curves"]
    styles = [
        ("0.002", "$\\Delta\\ell=2.0\\times 10^{-3}$", "-", "#1f77b4"),
        ("0.001", "$\\Delta\\ell=1.0\\times 10^{-3}$", "--", "#ff7f0e"),
        ("0.0005", "$\\Delta\\ell=5.0\\times 10^{-4}$", "-.", "#2ca02c"),
        ("0.00025", "$\\Delta\\ell=2.5\\times 10^{-4}$", ":", "#d62728"),
    ]
    for k, lbl, ls, col in styles:
        c = div_curves[k]
        ax.semilogy(c["ell"], np.maximum(c["rod"], 1e-12), ls, color=col, lw=2.0, label=f"{lbl} ($\\ell_{{\\mathrm{{div}}}}={c['l_div_1e2']:.4f}$)")
    ax.axvline(0.2235, color="black", ls="--", lw=1.1, label="Converged blow-up $\\ell_*\\approx 0.2235$")
    ax.set_xlim(0.0, 0.24)
    ax.set_ylim(0.1, 1e7)
    ax.set_xlabel("Flow parameter $\\ell$")
    ax.set_ylabel("Weighted residual $\\mathrm{ROD}_w(\\ell)$")
    ax.set_title("M=6 MKU Blow-Up at $g=1.0$ Under Step-Size Halving")
    ax.legend(loc="upper left", fontsize=8.0)

    ax = axes[1]
    div_g = []
    div_l = []
    with (DATA_DIR / "m6_stability_grid.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["diverged"] == "True":
                div_g.append(float(row["g"]))
                div_l.append(float(row["l_div"]))
    ax.plot(div_g, div_l, "o-", color="#d62728", lw=2.0, ms=6, label="Finite-$\\ell$ divergence $\\ell_{\\mathrm{div}}(g)$")
    ax.axvspan(0.0, 0.625, color="#2ca02c", alpha=0.14, label="Stable & converged ($g\\leq 0.625$)")
    ax.axvspan(0.625, 0.75, color="#ff7f0e", alpha=0.18, label="Boundary bracket $(0.625, 0.75)$")
    ax.set_xlabel("Dimensionless coupling $g$ ($\\omega=1.0$)")
    ax.set_ylabel("Divergence location $\\ell_{\\mathrm{div}}$ ($\\mathrm{ROD}_w > 10^2$)")
    ax.set_title("M=6 MKU Stability Map Across $g\\in[0, 4]$")
    ax.set_xlim(0.0, 4.1)
    ax.set_ylim(0.0, 0.65)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.suptitle("M=6 Finite-$\\ell$ Flow Singularity and Stability Screening Across $g\\in[0, 4]$", y=1.02)
    fig.tight_layout()
    _save(fig, "fig6_m6_g1_divergence")

    print("Generated 6 PNG + 6 SVG figures in:", FIG_DIR)


if __name__ == "__main__":
    main()
