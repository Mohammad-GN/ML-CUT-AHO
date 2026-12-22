#!/usr/bin/env python3
"""Part II: Generate the 7 energy-spectrum figures (PNG + SVG) from docs/data/energy_spectra/.

Produces under ``docs/figures/energy_spectra/`` (preserving all existing diagnostic figures):
  1. spectrum_M2.{png,svg}
  2. spectrum_M3.{png,svg}
  3. spectrum_M4.{png,svg}
  4. spectrum_M5.{png,svg}
  5. spectrum_M6.{png,svg}
  6. excitation_gaps_m2_to_m6.{png,svg}
  7. energy_errors_m2_to_m6.{png,svg}

Reads ONLY saved machine-readable CSV/JSON files in ``docs/data/energy_spectra/``.

Usage (using system python3 with matplotlib):
    python3 scripts/generate_energy_spectra_figures.py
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
DATA_DIR = PROJECT_ROOT / "docs" / "data" / "energy_spectra"
FIG_DIR = PROJECT_ROOT / "docs" / "figures" / "energy_spectra"

plt.rcParams.update({
    "font.size": 10.0,
    "axes.titlesize": 11.0,
    "axes.labelsize": 10.0,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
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
    summary = json.loads((DATA_DIR / "spectra_summary.json").read_text(encoding="utf-8"))

    # Load raw_energies.csv
    raw_by_m: dict[int, dict[str, dict[str, list[tuple[float, float]]]]] = {
        M: {meth: {"E0": [], "E1": [], "E2": []} for meth in ("ED", "MKU", "OPT")}
        for M in (2, 3, 4, 5, 6)
    }
    err_by_m: dict[int, dict[str, dict[str, list[tuple[float, float]]]]] = {
        M: {meth: {"E0": [], "E1": [], "E2": []} for meth in ("MKU", "OPT")}
        for M in (2, 3, 4, 5, 6)
    }
    with (DATA_DIR / "raw_energies.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            M = int(row["truncation_order_M"])
            g = float(row["coupling_g"])
            meth = row["method"]
            lvl = row["energy_level"]
            val_s = row["energy_value"]
            err_s = row["absolute_error"]
            if val_s != "":
                raw_by_m[M][meth][lvl].append((g, float(val_s)))
            if meth in ("MKU", "OPT") and err_s != "" and g > 0.0:
                err_by_m[M][meth][lvl].append((g, float(err_s)))

    # Load excitation_gaps.csv
    gaps_by_m: dict[int, dict[str, list[tuple[float, float, float]]]] = {
        M: {meth: [] for meth in ("ED", "MKU", "OPT")}
        for M in (2, 3, 4, 5, 6)
    }
    with (DATA_DIR / "excitation_gaps.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            M = int(row["truncation_order_M"])
            g = float(row["coupling_g"])
            meth = row["method"]
            if row["Delta_E1"] != "" and row["Delta_E2"] != "":
                gaps_by_m[M][meth].append((g, float(row["Delta_E1"]), float(row["Delta_E2"])))

    # --- 1..5: Individual spectrum_M{2..6}.{png,svg} ---
    for M in (2, 3, 4, 5, 6):
        info = summary["orders"][str(M)]
        first_div = info["first_divergent_g"]
        fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))
        for idx, lvl in enumerate(("E0", "E1", "E2")):
            ax = axes[idx]
            ed_pts = sorted(raw_by_m[M]["ED"][lvl])
            mku_pts = sorted(raw_by_m[M]["MKU"][lvl])
            opt_pts = sorted(raw_by_m[M]["OPT"][lvl])

            ax.plot(
                [p[0] for p in ed_pts], [p[1] for p in ed_pts],
                "-", color="black", lw=2.1, label="ED (converged)"
            )
            ax.plot(
                [p[0] for p in mku_pts], [p[1] for p in mku_pts],
                "--o", color="#1f77b4", lw=1.7, ms=4.5, label=f"MKU ($M={M}$)"
            )
            ax.plot(
                [p[0] for p in opt_pts], [p[1] for p in opt_pts],
                "s", color="#2ca02c", ms=6.2, markerfacecolor="none", markeredgewidth=1.8,
                label=f"Optimized ($M={M}$)"
            )

            if first_div is not None:
                ax.axvspan(
                    first_div, 4.05, color="#d62728", alpha=0.13,
                    label=f"MKU divergent ($g\\geq {first_div:.2f}$)" if idx == 0 else None,
                )
                ax.axvline(first_div, color="#d62728", ls=":", lw=1.2)

            ax.set_title(f"${lvl[0]}_{lvl[1]}(g)$ at $M={M}$")
            ax.set_xlabel("Coupling $g$ ($\\omega=1.0$)")
            if idx == 0:
                ax.set_ylabel("Energy $E_n(g)$")
            ax.set_xlim(-0.05, 4.05)
            ax.legend(loc="upper left", fontsize=8.0)

        fig.suptitle(
            f"DeepCUT($M={M}$) Energy Spectrum vs Exact Diagonalization ($g\\in[0,4]$)",
            y=1.03,
        )
        fig.tight_layout()
        _save(fig, f"spectrum_M{M}")

    # --- 6: Excitation gaps Delta E1 and Delta E2 across M=2..6 ---
    order_colors = {2: "#9467bd", 3: "#8c564b", 4: "#1f77b4", 5: "#ff7f0e", 6: "#2ca02c"}
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    for p_idx, (gap_col, title, ylabel) in enumerate((
        (1, "First Excitation Gap $\\Delta E_1 = E_1 - E_0$", "$\\Delta E_1(g)$"),
        (2, "Second Excitation Gap $\\Delta E_2 = E_2 - E_0$", "$\\Delta E_2(g)$"),
    )):
        ax = axes[p_idx]
        ed_g = sorted(gaps_by_m[3]["ED"])
        ax.plot([p[0] for p in ed_g], [p[gap_col] for p in ed_g], "-", color="black", lw=2.3, label="ED (exact ref)")
        for M in (2, 3, 4, 5, 6):
            col = order_colors[M]
            mku_g = sorted(gaps_by_m[M]["MKU"])
            opt_g = sorted(gaps_by_m[M]["OPT"])
            ax.plot([p[0] for p in mku_g], [p[gap_col] for p in mku_g], "--", color=col, lw=1.5, label=f"MKU $M={M}$")
            ax.plot(
                [p[0] for p in opt_g], [p[gap_col] for p in opt_g],
                "o", color=col, ms=4.5, markerfacecolor="none", markeredgewidth=1.4,
                label=f"OPT $M={M}$" if p_idx == 1 else None,
            )
        ax.set_title(title)
        ax.set_xlabel("Coupling $g$ ($\\omega=1.0$)")
        ax.set_ylabel(ylabel)
        ax.set_xlim(-0.05, 4.05)
        ax.legend(loc="upper left", fontsize=7.8, ncol=2)
    fig.suptitle("Excitation Gaps Across DeepCUT Orders $M=2,\\dots,6$ (MKU Lines, OPT Markers, ED Solid Black)", y=1.02)
    fig.tight_layout()
    _save(fig, "excitation_gaps_m2_to_m6")

    # --- 7: Absolute energy errors vs ED across M=2..6 (log scale) ---
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4), sharey=True)
    for idx, lvl in enumerate(("E0", "E1", "E2")):
        ax = axes[idx]
        for M in (2, 3, 4, 5, 6):
            col = order_colors[M]
            mku_e = sorted(err_by_m[M]["MKU"][lvl])
            opt_e = sorted(err_by_m[M]["OPT"][lvl])
            ax.semilogy(
                [p[0] for p in mku_e], [max(p[1], 1e-12) for p in mku_e],
                "-", color=col, lw=1.8, label=f"MKU $M={M}$",
            )
            ax.semilogy(
                [p[0] for p in opt_e], [max(p[1], 1e-12) for p in opt_e],
                "o", color=col, ms=5.2, markerfacecolor="none", markeredgewidth=1.5,
                label=f"OPT $M={M}$" if idx == 0 else None,
            )
        ax.set_title(f"$|\\Delta {lvl[0]}_{lvl[1]}(g)|$ vs ED")
        ax.set_xlabel("Coupling $g$ ($\\omega=1.0$)")
        if idx == 0:
            ax.set_ylabel("Absolute energy error vs ED (log scale)")
        ax.set_xlim(0.0, 4.08)
        ax.set_ylim(5e-7, 2.0)
        ax.legend(loc="lower right", fontsize=7.6, ncol=2)
    fig.suptitle("Absolute Spectral Errors Relative to ED Across $M=2,\\dots,6$ (Lines: MKU, Open Circles: OPT)", y=1.02)
    fig.tight_layout()
    _save(fig, "energy_errors_m2_to_m6")

    print("Generated 7 PNG + 7 SVG figures in:", FIG_DIR)


if __name__ == "__main__":
    main()
