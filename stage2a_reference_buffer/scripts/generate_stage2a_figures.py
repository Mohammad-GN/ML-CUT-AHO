#!/usr/bin/env python3
"""Generate Stage 2A publication-quality diagnostic figures (PNG + SVG).

Run with system python3 (matplotlib) and MPLCONFIGDIR=/tmp/mpl_cache:
    MPLCONFIGDIR=/tmp/mpl_cache /usr/bin/python3 stage2a_reference_buffer/scripts/generate_stage2a_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STAGE2A_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = STAGE2A_DIR / "results"
FIG_DIR = STAGE2A_DIR / "figures"
FROZEN_ED_PATH = STAGE2A_DIR.parent / "stage1_matrix_cut" / "results" / "ed_cutoff_convergence.json"

COLORS_G = {"1.0": "#1f77b4", "2.0": "#ff7f0e", "4.0": "#d62728"}
COLORS_P = {3: "#d62728", 5: "#1f77b4", 7: "#2ca02c", 9: "#9467bd"}

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "figure.dpi": 160,
    "axes.grid": True,
    "grid.alpha": 0.28,
})


def _load(p: Path) -> Any:
    with p.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _save(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=180, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def make_fig1_approach_a(sum_a: dict[str, Any], ed_bare: dict[str, Any]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.6))
    ax_var, ax_ed, ax_r, ax_acc = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # (a) Variational omega_tilde*(g) & g / omega_tilde*^3 saturation
    gs = np.linspace(0.05, 6.0, 200)
    wts = []
    for gv in gs:
        roots = np.roots([1.0, 0.0, -1.0, -(38.0 / 3.0) * gv])
        real_pos = [r.real for r in roots if abs(r.imag) < 1e-10 and r.real > 0]
        wts.append(max(real_pos))
    wts_arr = np.asarray(wts)
    c0 = ((38.0 / 3.0) * gs) ** (1.0 / 3.0)
    c2 = c0 * (1.0 + 1.0 / (3.0 * c0 * c0))

    ax_var.plot(gs, wts_arr, color="#1f77b4", linewidth=2.0, label=r"Exact $\tilde{\omega}^*(g)$")
    ax_var.plot(gs, c2, color="#ff7f0e", linestyle="--", linewidth=1.4, label=r"2-term asymptote")
    for gk in ("1.0", "2.0", "4.0"):
        vi = sum_a["cases"][f"a_g{gk}_N60"]["variational_info"]
        ax_var.scatter([float(gk)], [vi["omega_tilde_star"]], color=COLORS_G[gk], s=50, zorder=5)
    ax_var.set_xlabel(r"Coupling $g$ ($\omega = 1$)")
    ax_var.set_ylabel(r"Variational frequency $\tilde{\omega}^*$", color="#1f77b4")
    ax_var.set_title(r"(a) Exact variational $\tilde{\omega}^*(g)$ and bounded $g/(\tilde{\omega}^*)^3$")

    ax_var2 = ax_var.twinx()
    ax_var2.grid(False)
    ax_var2.plot(gs, gs / (wts_arr ** 3), color="#2ca02c", linestyle="-.", linewidth=1.6, label=r"$g/(\tilde{\omega}^*)^3$")
    ax_var2.axhline(3.0 / 38.0, color="#2ca02c", linestyle=":", linewidth=1.1, label=r"Limit $3/38 \approx 0.0789$")
    ax_var2.set_ylabel(r"$g / (\tilde{\omega}^*)^3$", color="#2ca02c")
    ax_var2.set_ylim(0.0, 0.105)
    lines1, lbl1 = ax_var.get_legend_handles_labels()
    lines2, lbl2 = ax_var2.get_legend_handles_labels()
    ax_var.legend(lines1 + lines2, lbl1 + lbl2, loc="lower right", fontsize=7.6, framealpha=0.92)

    # (b) Squeezed vs bare ED cutoff convergence ladder
    sq_ed = sum_a["squeezed_ed_convergence"]
    for gk in ("1.0", "2.0", "4.0"):
        col = COLORS_G[gk]
        # Squeezed ladder
        t_sq = sq_ed[gk]["table"]
        e_max_sq = np.asarray(t_sq[-1]["energies"], dtype=float)
        ns_sq = [int(r["n_cut"]) for r in t_sq[:-1]]
        err_sq = [max(float(np.max(np.abs(np.asarray(r["energies"]) - e_max_sq))), 1e-16) for r in t_sq[:-1]]
        ax_ed.semilogy(ns_sq, err_sq, marker="o", linestyle="-", color=col, linewidth=1.7,
                       label=f"g={gk} Squeezed (N*={sq_ed[gk]['n_cut_star']})")
        # Bare ladder
        t_ba = ed_bare[gk]["table"]
        e_max_ba = np.asarray(t_ba[-1]["energies"], dtype=float)
        ns_ba = [int(r["n_cut"]) for r in t_ba[:-1]]
        err_ba = [max(float(np.max(np.abs(np.asarray(r["energies"]) - e_max_ba))), 1e-16) for r in t_ba[:-1]]
        ax_ed.semilogy(ns_ba, err_ba, marker="s", linestyle="--", color=col, linewidth=1.2, alpha=0.65,
                       label=f"g={gk} Bare (N*={ed_bare[gk]['n_cut_star']})")
    ax_ed.axhline(1e-10, color="black", linestyle=":", linewidth=1.1, label="tol 1e-10")
    ax_ed.set_xlabel(r"Fock cutoff $N_{\mathrm{cut}}$")
    ax_ed.set_ylabel(r"$\max_{n<3} |E_n(N_{\mathrm{cut}}) - E_n(140)|$")
    ax_ed.set_title(r"(b) ED cutoff convergence: Squeezed vs Bare ($E_0, E_1, E_2$)")
    ax_ed.legend(ncol=2, loc="upper right", fontsize=7.2, framealpha=0.92)

    # (c) Approach A R_target(ell) trajectories
    for tag, lbl, ls, col in (
        ("a_g1.0_N60", "g=1.0 N=60", "-", COLORS_G["1.0"]),
        ("a_g2.0_N60", "g=2.0 N=60", "-", COLORS_G["2.0"]),
        ("a_g4.0_N60", "g=4.0 N=60", "-", COLORS_G["4.0"]),
        ("a_g4.0_N80_cutcheck", "g=4.0 N=80 (check)", "--", "#7f0000"),
    ):
        rd = sum_a["cases"][tag]["run_dt"]
        ax_r.semilogy(rd["ells"], np.maximum(rd["residuals"], 1e-16), color=col, linestyle=ls, linewidth=1.7, label=lbl)
    ax_r.axhline(1e-8, color="black", linestyle=":", linewidth=1.1, label="target 1e-8")
    ax_r.set_xlabel(r"Flow parameter $\ell$")
    ax_r.set_ylabel(r"$R_{\mathrm{target}}(\ell)$")
    ax_r.set_title(r"(c) Approach A Block-SWM decoupling (0 inversions, Reb=0)")
    ax_r.legend(loc="upper right", framealpha=0.92)

    # (d) Approach A accuracy & strict tolerances
    tags_acc = ["a_g1.0_N60", "a_g2.0_N60", "a_g4.0_N60", "a_g4.0_N80_cutcheck"]
    lbls_acc = ["g=1.0\nN=60", "g=2.0\nN=60", "g=4.0\nN=60", "g=4.0\nN=80"]
    x = np.arange(len(tags_acc))
    w = 0.20
    v_e12 = [max(sum_a["cases"][t]["rk4_comparison"]["e12_phys"], 1e-17) for t in tags_acc]
    v_low3 = [max(sum_a["cases"][t]["run_dt"]["eps_spec_low3_max"], 1e-17) for t in tags_acc]
    v_rel = [max(sum_a["cases"][t]["run_dt"]["eps_spec_rel_max"], 1e-17) for t in tags_acc]
    v_ed = [max(sum_a["cases"][t]["gates"]["raw_max_diff_vs_ed_diagnostic_only"], 1e-17) for t in tags_acc]
    ax_acc.bar(x - 1.5 * w, v_e12, width=w, label=r"$e_{12,\mathrm{phys}}$", color="#1f77b4")
    ax_acc.bar(x - 0.5 * w, v_low3, width=w, label=r"$\varepsilon_{\mathrm{spec,low3}}$", color="#ff7f0e")
    ax_acc.bar(x + 0.5 * w, v_rel, width=w, label=r"$\varepsilon_{\mathrm{spec,rel}}$", color="#2ca02c")
    ax_acc.bar(x + 1.5 * w, v_ed, width=w, label=r"$\max|E^{(P)}-E^{\mathrm{ED}}|$", color="#9467bd")
    ax_acc.set_yscale("log")
    ax_acc.set_ylim(1e-16, 1e-8)
    ax_acc.axhline(1e-10, color="#9467bd", linestyle=":", linewidth=1.0, label="ED tol 1e-10")
    ax_acc.axhline(1e-11, color="black", linestyle="--", linewidth=1.0, label="Tier 1 tol 1e-11")
    ax_acc.set_xticks(x)
    ax_acc.set_xticklabels(lbls_acc)
    ax_acc.set_ylabel("Error / Drift")
    ax_acc.set_title("(d) Approach A: All Tier 1 & Tier 2 checks PASS")
    ax_acc.legend(ncol=2, loc="upper left", fontsize=7.6, framealpha=0.92)

    fig.suptitle("Stage 2A Phase II — Approach A: Variational Squeezed-Oscillator Reference Basis (p=3)",
                 fontsize=11.8, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, "fig_2a_approach_a_squeezed")


def make_fig2_approach_b(sum_b: dict[str, Any], ed_bare: dict[str, Any]) -> None:
    cases = sum_b["cases"]
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.6))
    ax_r, ax_gap, ax_inv, ax_cost = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # (a) R_target(ell) at g=2.0 & g=4.0 across p_buf
    for gk, ls_g in (("2.0", "-"), ("4.0", "--")):
        nc = int(ed_bare[gk]["n_cut_star"])
        for pb in (3, 5, 7, 9):
            tag = f"b_g{gk}_p{pb}_N{nc}"
            if tag not in cases:
                continue
            rd = cases[tag]["run_dt"]
            ax_r.semilogy(rd["ells"], np.maximum(rd["residuals"], 1e-16),
                          color=COLORS_P[pb], linestyle=ls_g, linewidth=1.5,
                          label=f"g={gk} p_buf={pb}")
    ax_r.axhline(1e-8, color="black", linestyle=":", linewidth=1.1, label="target 1e-8")
    ax_r.set_xlabel(r"Flow parameter $\ell$")
    ax_r.set_ylabel(r"$R_{\mathrm{target}}(\ell)$")
    ax_r.set_title(r"(a) Approach B Block-SWM decoupling ($g=2.0$ solid, $g=4.0$ dashed)")
    ax_r.legend(ncol=2, loc="upper right", fontsize=7.2, framealpha=0.92)

    # (b) Final min(d_e, d_o) across (g, p_buf) showing sector separation
    x_pb = np.array([3, 5, 7, 9], dtype=float)
    for gk in ("1.0", "2.0", "4.0"):
        nc = int(ed_bare[gk]["n_cut_star"])
        d_mins = []
        t2_flags = []
        for pb in (3, 5, 7, 9):
            tag = f"b_g{gk}_p{pb}_N{nc}"
            c = cases[tag]
            fns = c["final_separation"]
            d_mins.append(min(fns["even"]["d_s"], fns["odd"]["d_s"]))
            t2_flags.append(c["gates"]["tier2_pass"])
        ax_gap.plot(x_pb, d_mins, marker="o", color=COLORS_G[gk], linewidth=1.8, label=f"g={gk} (N={nc})")
        for xv, yv, ok in zip(x_pb, d_mins, t2_flags):
            if not ok:
                ax_gap.scatter([xv], [yv], s=110, color="black", marker="x", linewidths=2.0, zorder=6)
    ax_gap.axhline(0.0, color="black", linestyle=":", linewidth=1.1, label=r"$d_s = 0$ (swap boundary)")
    ax_gap.set_xticks([3, 5, 7, 9])
    ax_gap.set_xlabel(r"Buffer dimension $p_{\mathrm{buf}}$")
    ax_gap.set_ylabel(r"Final $\min(d_{\mathrm{even}}, d_{\mathrm{odd}})$")
    ax_gap.set_title(r"(b) Final physical-to-exterior gap (X = Tier 2 FAIL)")
    ax_gap.legend(loc="lower right", framealpha=0.92)

    # (c) Initial inversions: inv_all (dashed) vs inv_phys (solid)
    for gk in ("1.0", "2.0", "4.0"):
        nc = int(ed_bare[gk]["n_cut_star"])
        inv_all = [cases[f"b_g{gk}_p{pb}_N{nc}"]["init_separation"]["total_inverted_buf_all"] for pb in (3, 5, 7, 9)]
        inv_phys = [cases[f"b_g{gk}_p{pb}_N{nc}"]["init_separation"]["total_inverted_phys_only"] for pb in (3, 5, 7, 9)]
        ax_inv.plot(x_pb, inv_phys, marker="o", linestyle="-", color=COLORS_G[gk], linewidth=1.8, label=f"g={gk} inv_phys")
        ax_inv.plot(x_pb, inv_all, marker="s", linestyle="--", color=COLORS_G[gk], linewidth=1.2, alpha=0.65, label=f"g={gk} inv_all")
    ax_inv.set_xticks([3, 5, 7, 9])
    ax_inv.set_xlabel(r"Buffer dimension $p_{\mathrm{buf}}$")
    ax_inv.set_ylabel("Initial inverted channel count")
    ax_inv.set_title("(c) Initial inversions: physical slots vs total buffer")
    ax_inv.legend(ncol=2, loc="upper left", fontsize=7.6, framealpha=0.92)

    # (d) Wall time (dt run) & eps_spec_low3 vs p_buf
    for gk in ("1.0", "2.0", "4.0"):
        nc = int(ed_bare[gk]["n_cut_star"])
        walls = [cases[f"b_g{gk}_p{pb}_N{nc}"]["run_dt"]["wall_time_integrate_s"] for pb in (3, 5, 7, 9)]
        ax_cost.plot(x_pb, walls, marker="o", color=COLORS_G[gk], linewidth=1.8, label=f"g={gk} (N={nc})")
    ax_cost.set_xticks([3, 5, 7, 9])
    ax_cost.set_xlabel(r"Buffer dimension $p_{\mathrm{buf}}$")
    ax_cost.set_ylabel("Single-dt integration wall time (s)")
    ax_cost.set_title("(d) Approach B computational cost vs buffer size")
    ax_cost.legend(loc="upper left", framealpha=0.92)

    fig.suptitle("Stage 2A Phase III — Approach B: Enlarged Low-Energy Buffer Projector (Bare Fock)",
                 fontsize=11.8, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, "fig_2a_approach_b_buffers")


def make_fig3_comparison_a_vs_b(sum_a: dict[str, Any], sum_b: dict[str, Any], ed_bare: dict[str, Any]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.6))
    ax_stiff, ax_wall, ax_spec, ax_ed = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    g_list = ["1.0", "2.0", "4.0"]
    x = np.arange(len(g_list))
    w = 0.26

    # Pick bare baseline (p_buf=3), smallest Tier-2 valid Approach B, and Approach A (p=3)
    best_b_tags = []
    best_b_lbls = []
    for gk in g_list:
        nc = int(ed_bare[gk]["n_cut_star"])
        pb_sel = sum_b["selection_by_g"][gk]["smallest_posthoc_tier2_pass_p_buf"]
        if pb_sel is None:
            pb_sel = 9
            best_b_lbls.append("B: p=9\n(T2 FAIL)")
        else:
            best_b_lbls.append(f"B: p={pb_sel}")
        best_b_tags.append(f"b_g{gk}_p{pb_sel}_N{nc}")

    # (a) ||H_QQ||_2 stiffness comparison (log scale)
    stiff_a, stiff_b = [], []
    for gk, bt in zip(g_list, best_b_tags):
        ca = sum_a["cases"][f"a_g{gk}_N60"]
        cb = sum_b["cases"][bt]
        stiff_a.append(ca["dt_hqq_norm"] / ca["dt"])
        stiff_b.append(cb["dt_hqq_norm"] / cb["dt"])
    ax_stiff.bar(x - w / 2, stiff_a, width=w, color="#1f77b4", label="Approach A (Squeezed, N*=60)")
    ax_stiff.bar(x + w / 2, stiff_b, width=w, color="#ff7f0e", label="Approach B (Bare Fock, N*=100/120)")
    ax_stiff.set_yscale("log")
    ax_stiff.set_xticks(x)
    ax_stiff.set_xticklabels([f"g={g}" for g in g_list])
    ax_stiff.set_ylabel(r"Exterior stiffness $\|H_{QQ}\|_2$")
    ax_stiff.set_title(r"(a) Spectral stiffness $\|H_{QQ}\|_2$: 18x–62x reduction in Approach A")
    ax_stiff.legend(loc="upper left", framealpha=0.92)

    # (b) Wall-clock integration time (dt run, log scale)
    wall_a = [sum_a["cases"][f"a_g{gk}_N60"]["run_dt"]["wall_time_integrate_s"] for gk in g_list]
    wall_b3 = [sum_b["cases"][f"b_g{gk}_p3_N{ed_bare[gk]['n_cut_star']}"]["run_dt"]["wall_time_integrate_s"] for gk in g_list]
    wall_bb = [sum_b["cases"][bt]["run_dt"]["wall_time_integrate_s"] for bt in best_b_tags]
    ax_wall.bar(x - w, wall_a, width=w, color="#1f77b4", label="Approach A (Squeezed p=3)")
    ax_wall.bar(x, wall_b3, width=w, color="#d62728", alpha=0.8, label="Bare baseline (p_buf=3)")
    ax_wall.bar(x + w, wall_bb, width=w, color="#2ca02c", label="Approach B (smallest valid p_buf)")
    ax_wall.set_yscale("log")
    ax_wall.set_ylim(8.0, 5000.0)
    ax_wall.set_xticks(x)
    ax_wall.set_xticklabels([f"g={g}\n({lb})" for g, lb in zip(g_list, best_b_lbls)])
    ax_wall.set_ylabel("Single-dt wall time (s)")
    ax_wall.set_title("(b) Computational cost comparison (single-dt integration)")
    ax_wall.legend(loc="upper left", fontsize=7.8, framealpha=0.92)

    # (c) Strict eps_spec_low3 invariance drift (vs 1e-11 threshold)
    sp_a = [max(sum_a["cases"][f"a_g{gk}_N60"]["run_dt"]["eps_spec_low3_max"], 1e-16) for gk in g_list]
    sp_b3 = [max(sum_b["cases"][f"b_g{gk}_p3_N{ed_bare[gk]['n_cut_star']}"]["run_dt"]["eps_spec_low3_max"], 1e-16) for gk in g_list]
    sp_bb = [max(sum_b["cases"][bt]["run_dt"]["eps_spec_low3_max"], 1e-16) for bt in best_b_tags]
    ax_spec.bar(x - w, sp_a, width=w, color="#1f77b4", label="Approach A (Squeezed p=3)")
    ax_spec.bar(x, sp_b3, width=w, color="#d62728", alpha=0.8, label="Bare baseline (p_buf=3)")
    ax_spec.bar(x + w, sp_bb, width=w, color="#2ca02c", label="Approach B (smallest valid p_buf)")
    ax_spec.axhline(1e-11, color="black", linestyle="--", linewidth=1.1, label="Strict Tier 1 tol 1e-11")
    ax_spec.set_yscale("log")
    ax_spec.set_ylim(1e-14, 1e-8)
    ax_spec.set_xticks(x)
    ax_spec.set_xticklabels([f"g={g}\n({lb})" for g, lb in zip(g_list, best_b_lbls)])
    ax_spec.set_ylabel(r"$\varepsilon_{\mathrm{spec,low3}}$")
    ax_spec.set_title(r"(c) Low-3 unitary invariance drift vs strict $10^{-11}$ gate")
    ax_spec.legend(loc="upper left", fontsize=7.6, framealpha=0.92)

    # (d) Post-hoc ED error on lowest 3 physical slots
    ed_a = [max(sum_a["cases"][f"a_g{gk}_N60"]["gates"]["raw_max_diff_vs_ed_diagnostic_only"], 1e-16) for gk in g_list]
    ed_b3 = [max(sum_b["cases"][f"b_g{gk}_p3_N{ed_bare[gk]['n_cut_star']}"]["gates"]["raw_max_diff_vs_ed_diagnostic_only"], 1e-16) for gk in g_list]
    ed_bb = [max(sum_b["cases"][bt]["gates"]["raw_max_diff_vs_ed_diagnostic_only"], 1e-16) for bt in best_b_tags]
    ax_ed.bar(x - w, ed_a, width=w, color="#1f77b4", label="Approach A (Squeezed p=3)")
    ax_ed.bar(x, ed_b3, width=w, color="#d62728", alpha=0.8, label="Bare baseline (p_buf=3)")
    ax_ed.bar(x + w, ed_bb, width=w, color="#2ca02c", label="Approach B (smallest valid p_buf)")
    ax_ed.axhline(1e-10, color="black", linestyle="--", linewidth=1.1, label="Tier 2 ED tol 1e-10")
    ax_ed.set_yscale("log")
    ax_ed.set_ylim(1e-14, 1e2)
    ax_ed.set_xticks(x)
    ax_ed.set_xticklabels([f"g={g}\n({lb})" for g, lb in zip(g_list, best_b_lbls)])
    ax_ed.set_ylabel(r"$\max_{n<3}|E_n^{(P_{\mathrm{phys}})} - E_n^{\mathrm{ED}}|$")
    ax_ed.set_title("(d) Post-hoc ED accuracy (note bare p=3 level-swap failure at g=2,4)")
    ax_ed.legend(loc="upper left", fontsize=7.6, framealpha=0.92)

    fig.suptitle("Stage 2A Phase V — Direct Comparison: Approach A (Squeezed Basis) vs Approach B (Enlarged Buffer)",
                 fontsize=11.8, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, "fig_2a_direct_comparison_a_vs_b")


def main() -> None:
    sum_a = _load(RESULTS_DIR / "approach_a_summary.json")
    sum_b = _load(RESULTS_DIR / "approach_b_summary.json")
    ed_bare = _load(FROZEN_ED_PATH)
    make_fig1_approach_a(sum_a, ed_bare)
    make_fig2_approach_b(sum_b, ed_bare)
    make_fig3_comparison_a_vs_b(sum_a, sum_b, ed_bare)
    print("Generated all 3 Stage 2A figures (PNG + SVG) in", FIG_DIR, flush=True)


if __name__ == "__main__":
    main()
