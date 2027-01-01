#!/usr/bin/env python3
"""Draw Supplementary Figures 1, 2, 3, 5, 6 and 7 of the FreeWater Brain Charts paper from group-level data.

Supplementary Figure 4 shows screenshots of the web tool (index.html) and is not drawn by code.

Usage:
  python make_supplementary_figures.py
  python make_supplementary_figures.py --figures 1 3 --out figures --format pdf
"""

import argparse
import json
import sys
from pathlib import Path

import cmcrameri.cm as cmc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_library import (
    APP,
    COHORT_NAMES,
    DIVERGING,
    FAT_COLOR,
    FIG_WIDTH,
    FW_COLOR,
    INK,
    INPUTS,
    PATTERN_COLOR,
    SINGLE_SHELL_COLOR,
    TRACT_NAMES,
    VIEWER,
    colour_bar,
    dot_rows,
    draw_surface,
    draw_tracts,
    group_map,
    map_slice,
    new_figure,
    sample_on_surface,
)
from figure_library import VALUES as MAIN_VALUES
from common_paths import FIG_DIR

with open(INPUTS / "supplementary_figure_values.json", encoding="utf-8") as f:
    VALUES = json.load(f)


def fisher_interval(r, n):
    """95% confidence interval of a correlation."""
    return tuple(np.tanh(np.arctanh(r) + sign * 1.96 / np.sqrt(n - 3)) for sign in (-1, 1))


def figure_s1():
    """Average maps by age group."""
    height = 3.5
    fig, axes_at, _ = new_figure(height)
    groups = ["CN_lt25", "CN_25_34", "CN_35_49", "CN_50_59", "CN_60_69", "CN_70_79", "CN_80plus"]
    labels = ["<25", "25–34", "35–49", "50–59", "60–69", "70–79", "80+"]
    layers = (
        ("fw_u8_b64", "fw_range", plt.cm.Blues, 0.05, 0.35, "Free water", FW_COLOR),
        ("fat_u8_b64", "fat_range", cmc.navia_r, 0.3, 0.8, "Tissue\nanisotropy", FAT_COLOR),
    )
    for row, (layer, scale, cmap, low, high, name, color) in enumerate(layers):
        for col, group in enumerate(groups):
            volume = group_map(group, layer, VIEWER[scale])
            map_slice(
                axes_at(0.68 + col * 0.8, 2.0 - row * 1.62, 0.78, 1.3),
                volume,
                z=20,
                cmap=cmap,
                vmin=low,
                vmax=high,
                bg="t1",
            )
            if row == 0:
                x = (0.68 + col * 0.8 + 0.39) / FIG_WIDTH
                fig.text(x, 3.36 / height, labels[col], ha="center", fontsize=7, fontweight="bold")
        y = (2.65 - row * 1.62) / height
        fig.text(0.34 / FIG_WIDTH, y, name, ha="center", va="center", fontsize=7, fontweight="bold", color=color)
        cax = fig.add_axes([6.42 / FIG_WIDTH, (2.2 - row * 1.62) / height, 0.08 / FIG_WIDTH, 0.9 / height])
        bar = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(low, high), cmap), cax=cax)
        bar.set_ticks([low, (low + high) / 2, high])
        bar.outline.set_linewidth(0.5)
        cax.tick_params(labelsize=6.8, length=2)
    return fig


def figure_s2():
    """White matter surface maps of clinical groups; colours run from the 20th to the 80th centile."""
    height = 3.55
    fig, axes_at, _ = new_figure(height)
    groups = [
        ("DX_MCI", "Mild cognitive\nimpairment"),
        ("DX_AD", "Alzheimer’s\ndisease"),
        ("DX_Epilepsy", "Focal epilepsy"),
        ("DX_SHIVA_cSVD", "Small vessel\ndisease"),
        ("DX_SHIVA_Control", "SHIVA controls"),
    ]
    layers = (("fw_pct_u8_b64", "Free water", FW_COLOR), ("fat_pct_u8_b64", "Tissue\nanisotropy", FAT_COLOR))
    for row, (layer, name, color) in enumerate(layers):
        for col, (group, label) in enumerate(groups):
            centile = sample_on_surface(group_map(group, layer, (0, 100)))
            colors = DIVERGING(np.clip(centile / 60 - 1 / 3, 0, 1))[:, :3]
            draw_surface(axes_at(0.66 + col * 1.27, 1.98 - row * 1.35, 1.3, 1.32), "lq", colors)
            if row == 0:
                x = (0.66 + col * 1.27 + 0.65) / FIG_WIDTH
                fig.text(x, 3.4 / height, label, ha="center", va="center", fontsize=7, fontweight="bold")
        y = (2.63 - row * 1.35) / height
        fig.text(0.34 / FIG_WIDTH, y, name, ha="center", va="center", fontsize=7, fontweight="bold", color=color)
    ticks = [20, 35, 50, 65, 80]
    rect = [2.7 / FIG_WIDTH, 0.42 / height, 2.2 / FIG_WIDTH, 0.08 / height]
    colour_bar(
        fig, rect, DIVERGING, 20, 80, "Centile relative to healthy reference", ticks, fmt=[str(t) for t in ticks]
    )
    return fig


def figure_s3():
    """Exploratory clustering: silhouette width, gap statistic and WMH volume by group."""
    fig, axes_at, letter = new_figure(2.6)
    letter("a", 0.05, 2.4)
    ax = axes_at(0.62, 0.5, 1.5, 1.75)
    k, silhouette = zip(*VALUES["figS3a"]["rows"])
    ax.plot(k, silhouette, "-o", color=FW_COLOR, ms=4, lw=1.4)
    ax.set(xlim=(1.7, 6.3), ylim=(0, 0.3), xticks=k)
    ax.set_xlabel("Number of groups")
    ax.set_ylabel("Silhouette width")

    letter("b", 2.35, 2.4)
    ax = axes_at(3.0, 0.5, 1.5, 1.75)
    k, gap, error = zip(*VALUES["figS3b"]["rows"])
    ax.errorbar(k, gap, yerr=error, fmt="-o", color=FW_COLOR, ms=4, lw=1.4, elinewidth=1)
    ax.set(xlim=(0.6, 6.4), ylim=(1.30, 1.46), xticks=k)
    ax.set_xlabel("Number of groups")
    ax.set_ylabel("Gap statistic")

    letter("c", 4.7, 2.4)
    ax = axes_at(5.35, 0.5, 1.6, 1.75)
    rows = VALUES["figS3c"]["rows"]
    for i, (row, color) in enumerate(zip(rows, ("#7A7F8A", FW_COLOR, PATTERN_COLOR))):
        _, _, p05, p25, p50, p75, p95 = row
        ax.plot([i, i], [p05, p95], color=color, lw=1)
        ax.add_patch(plt.Rectangle((i - 0.24, p25), 0.48, p75 - p25, fc=color, alpha=0.45, lw=0))
        ax.plot([i - 0.24, i + 0.24], [p50, p50], color=color, lw=2)
    ax.set(yscale="log", xlim=(-0.6, 2.6), ylim=(0.15, 150), xticks=[0, 1, 2], yticks=[1, 10, 100])
    ax.set_yticklabels(["1", "10", "100"])
    ax.set_xticklabels([row[0] for row in rows])
    ax.set_ylabel("WMH volume (mL)")
    ax.minorticks_off()
    return fig


def figure_s5():
    """Biomarkers and the pattern score."""
    height = 3.05
    fig, axes_at, letter = new_figure(height)
    letter("a", 0.05, 2.85)
    ax = axes_at(1.95, 0.42, 1.72, 2.3)
    y, ticks, labels = 0, [], []
    for row in VALUES["figS5a"]["rows"]:
        if row is None:
            y -= 0.5
            continue
        label, r_all, n_all, r_cn, n_cn = row
        points = [(r_all, n_all, FAT_COLOR), (r_cn, n_cn, "white")]
        shifts = (0.17, -0.17) if r_all is not None else (0, 0)
        for (r, n, fill), shift in zip(points, shifts):
            if r is not None:
                ax.plot(fisher_interval(r, n), [y + shift] * 2, color=FAT_COLOR, lw=1.1)
                ax.scatter([r], [y + shift], s=17, fc=fill, ec=FAT_COLOR, lw=1, zorder=3)
        ticks.append(y)
        labels.append(label)
        y -= 1
    ax.axvline(0, color="#777", lw=0.8, zorder=1)
    ax.set(
        yticks=ticks, yticklabels=labels, xlim=(-0.35, 0.35), ylim=(y + 0.4, 0.6), xticks=[-0.3, -0.15, 0, 0.15, 0.3]
    )
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#E8E8E8", lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel("Partial correlation, tissue anisotropy", labelpad=1)
    handles = [plt.Line2D([], [], ls="", marker="o", mfc=c, mec=FAT_COLOR, ms=4.2) for c in (FAT_COLOR, "white")]
    fig.legend(
        handles,
        ["Everyone", "Healthy people only"],
        ncol=2,
        loc="center",
        bbox_to_anchor=(2.81 / FIG_WIDTH, 0.07 / height),
        fontsize=6.8,
        handletextpad=0.2,
        columnspacing=1,
        frameon=False,
    )

    letter("b", 4.0, 2.85)
    ax = axes_at(5.38, 1.28, 1.55, 1.44)
    dot_rows(ax, [(*row, "o", 1) for row in VALUES["figS5b_centile"]["rows"]], PATTERN_COLOR, (10, 65))
    ax.axvline(50, color="#777", lw=0.8, zorder=1)
    ax.set_xlabel("Pattern score centile", labelpad=1)
    ax.set_xticks([20, 35, 50, 65])
    ax = axes_at(5.38, 0.42, 1.55, 0.4)
    effects = [(name, b, b - 1.96 * se, b + 1.96 * se, "o", 1) for name, b, se in VALUES["figS5b_effect"]["rows"]]
    dot_rows(ax, effects, "#444A55", (-0.4, 0.4))
    ax.axvline(0, color="#777", lw=0.8, zorder=1)
    ax.set_xlabel("Effect on pattern score (β)", labelpad=1)
    return fig


def figure_s6():
    """Single-shell and multi-shell estimates in the same scans; colours show the method in every panel."""
    height = 5.15
    fig, axes_at, letter = new_figure(height)
    multi, single, plain = FW_COLOR, SINGLE_SHELL_COLOR, "#6B7280"
    methods = APP["ss_vs_ms_lifespan"]["methods"]
    age = np.array(APP["ss_vs_ms_lifespan"]["age_grid"])
    top, bottom = 3.02, 0.5  # lower edges of the two rows, inches

    # a why one shell is not enough: three mixtures with the same signal at b = 0 and b = 1,000
    letter("a", 0.05, 4.72)
    ax = axes_at(0.5, top, 1.5, 1.55)
    b = np.linspace(0, 1.15, 200)
    signal_1000 = 0.2 * np.exp(-3.0) + 0.8 * np.exp(-0.7)
    for fraction, color, style in ((0.05, "#F4B183", "-"), (0.2, single, "-"), (0.4, "#A3163A", "-")):
        tissue = -np.log((signal_1000 - fraction * np.exp(-3.0)) / (1 - fraction))
        mixture = fraction * np.exp(-3.0 * b) + (1 - fraction) * np.exp(-tissue * b)
        ax.plot(b, mixture, color=color, ls=style, lw=1.5, label=f"{100 * fraction:.0f}% free water")
    ax.scatter([0, 1], [1, signal_1000], s=30, color=INK, zorder=5, lw=0)
    at_500 = 0.2 * np.exp(-1.5) + 0.8 * np.exp(-0.35)
    ax.scatter([0.5], [at_500], s=34, fc="white", ec=multi, lw=1.5, zorder=5)
    ax.annotate(
        "extra\nlow shell",
        (0.5, at_500),
        (0.25, 0.46),
        fontsize=6.8,
        color=multi,
        ha="center",
        va="top",
        arrowprops=dict(arrowstyle="-", color=multi, lw=0.8, shrinkB=4),
    )
    ax.set(xlim=(-0.05, 1.15), ylim=(0.3, 1.04), xticks=[0, 0.5, 1], yticks=[0.4, 0.6, 0.8, 1])
    ax.set_xticklabels(["0", "500", "1,000"])
    ax.set_xlabel("b (s/mm²)", labelpad=1.5)
    ax.set_ylabel("Signal")
    ax.legend(loc="upper right", fontsize=6.8, handlelength=1.3, borderaxespad=0, bbox_to_anchor=(1.05, 1.0))

    # b free water, c anisotropy
    def curve(ax, method, measure, color, style):
        record = methods[method]
        ax.fill_between(age, record[measure + "_lo"], record[measure + "_hi"], color=color, alpha=0.2, lw=0)
        ax.plot(age, record[measure + "_med"], color=color, lw=1.8, ls=style)

    dashed = (0, (4, 1.5))
    letter("b", 2.3, 4.72)
    ax = axes_at(2.82, top, 1.72, 1.55)
    ax.axvspan(18, 50, color="#EEF0F4", lw=0, zorder=0)
    ax.text(34, 0.117, "single-shell\ndirection\nuncertain", fontsize=6.8, color="#5A6170", ha="center", va="center")
    curve(ax, "ms_hoy", "fw", multi, "-")
    curve(ax, "ss_fixed_md065", "fw", single, dashed)
    for method, color, row, y in (("ms_hoy", multi, 0, 0.186), ("ss_fixed_md065", single, 1, 0.078)):
        rise = MAIN_VALUES["figS6f_free_water"]["rows"][row][1] / 1000
        ax.text(69, y, f"+{rise:.3f}", fontsize=7, color=color, ha="center", va="center", fontweight="bold")
    ax.set(xlim=(18, 92), ylim=(0.05, 0.2), xticks=[20, 50, 80], yticks=[0.05, 0.1, 0.15, 0.2])
    ax.set_xlabel("Age (years)", labelpad=1.5)
    ax.set_ylabel("White matter free water")

    letter("c", 4.78, 4.72)
    ax = axes_at(5.3, top, 1.72, 1.55)
    curve(ax, "ms_hoy", "fat", multi, "-")
    curve(ax, "ss_fixed_md065", "fat", single, dashed)
    curve(ax, "ss_dti_raw", "fat", plain, (0, (1, 1)))
    ax.set(xlim=(18, 92), ylim=(0.37, 0.56), xticks=[20, 50, 80], yticks=[0.4, 0.45, 0.5, 0.55])
    ax.set_xlabel("Age (years)", labelpad=1.5)
    ax.set_ylabel("Fractional anisotropy")

    # d the same scans, cohort by cohort
    letter("d", 0.05, 2.28)
    ax = axes_at(1.2, bottom, 1.32, 1.62)
    rows = sorted(MAIN_VALUES["figS6d"]["rows"], key=lambda row: row[2])
    for i, (cohort, _, full, one) in enumerate(rows):
        ax.plot([one, full], [i, i], color="#C9CED8", lw=2.2, solid_capstyle="round", zorder=1)
        ax.scatter([one], [i], s=22, fc="white", ec=single, lw=1.3, zorder=3)
        ax.scatter([full], [i], s=24, color=multi, lw=0, zorder=3)
    ax.set(xlim=(0, 0.2), ylim=(-0.6, len(rows) - 0.4), xticks=[0, 0.1, 0.2], yticks=range(len(rows)))
    ax.set_xticklabels(["0", "0.1", "0.2"])
    ax.set_yticklabels([COHORT_NAMES[row[0]] for row in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Free water, raw median", labelpad=1.5)

    # e the level depends on the assumed tissue diffusivity
    letter("e", 2.72, 2.28)
    ax = axes_at(3.25, bottom, 0.92, 1.62)
    shades = {"multi": multi, "0.60": "#F4B183", "0.65": single, "0.70": "#A3163A"}
    for label, at_50, at_85 in MAIN_VALUES["figS6e"]["rows"]:
        ax.plot([0, 1], [at_50, at_85], color=shades[label], lw=1.8, ls="-" if label == "multi" else dashed)
        ax.scatter([0, 1], [at_50, at_85], s=20, color=shades[label], lw=0, zorder=3)
        name = "Multi-shell" if label == "multi" else label
        shift = {"multi": -0.005, "0.60": 0.005}.get(label, 0)
        ax.text(1.12, at_85 + shift, name, fontsize=6.8, va="center", color=multi if label == "multi" else INK)
    ax.set(xlim=(-0.2, 1.15), ylim=(0, 0.2), xticks=[0, 1], yticks=[0, 0.05, 0.1, 0.15, 0.2])
    ax.set_xticklabels(["50", "85"])
    ax.set_xlabel("Age (years)", labelpad=1.5)
    ax.set_ylabel("White matter free water")

    # f size of the change with age
    letter("f", 4.78, 2.28)
    colors = {
        "Multi-shell": multi,
        "Single-shell, fixed": single,
        "Single-shell, constrained": single,
        "Uncorrected": plain,
    }
    markers = {"Single-shell, constrained": "D"}

    def change(ax, key, limits, ticks, label):
        rows = MAIN_VALUES[key]["rows"]
        for i, (name, value, low, high) in enumerate(rows):
            ax.plot([low, high], [-i, -i], color=colors[name], lw=1.4, zorder=2)
            ax.scatter([value], [-i], s=24, marker=markers.get(name, "o"), color=colors[name], lw=0, zorder=3)
        ax.axvline(0, color="#777", lw=0.8)
        ax.set(xlim=limits, xticks=ticks, ylim=(-len(rows) + 0.4, 0.6), yticks=[-i for i in range(len(rows))])
        ax.set_yticklabels([row[0].replace("Single-shell, ", "").capitalize() for row in rows])
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel(label, labelpad=1.5)

    change(
        axes_at(5.6, 1.53, 1.42, 0.59),
        "figS6f_free_water",
        (0, 60),
        (0, 20, 40, 60),
        "Free water, 50–85 years ($×10^{-3}$)",
    )
    change(
        axes_at(5.6, bottom, 1.42, 0.62), "figS6f_anisotropy", (-12.5, 0), (-10, -5, 0), "Anisotropy, 25–85 years (%)"
    )

    titles = (
        (1.25, 4.72, "One signal, three answers"),
        (3.68, 4.72, "Free water"),
        (6.16, 4.72, "Anisotropy"),
        (1.86, 2.28, "Inside each cohort"),
        (3.71, 2.28, "Assumed diffusivity"),
        (6.31, 2.28, "Change with age"),
    )
    for x, y, title in titles:
        fig.text(x / FIG_WIDTH, y / height, title, fontsize=7.5, fontweight="bold", ha="center", va="bottom")

    handles = [
        plt.Line2D([], [], color=c, lw=1.8, ls=s) for c, s in ((multi, "-"), (single, dashed), (plain, (0, (1, 1))))
    ]
    fig.legend(
        handles,
        ["Multi-shell", "Single-shell, fixed tissue diffusivity", "Uncorrected single-shell"],
        ncol=3,
        loc="center",
        bbox_to_anchor=(0.5, 5.02 / height),
        fontsize=7,
        handlelength=2.4,
        columnspacing=2,
        frameon=False,
    )
    return fig


def figure_s7():
    """Extreme values in single tracts, and local controls needed at a new site."""
    height = 7.6
    fig, axes_at, letter = new_figure(height)
    shares = pd.read_csv(INPUTS / "extreme_values_by_tract.csv")
    shares = shares[shares["threshold"] == 1.96].copy()
    shares["share"] = pd.to_numeric(shares["pct"], errors="coerce")  # "<5" people becomes missing
    groups = (
        ("MCI", "Mild cognitive\nimpairment"),
        ("Dementia", "Dementia"),
        ("cSVD_extensive", "Small vessel\ndisease"),
        ("Epilepsy", "Focal\nepilepsy"),
    )
    tails = (("fw", "high", "High\nfree water", FW_COLOR), ("fat", "low", "Low\nanisotropy", FAT_COLOR))

    def tail(group, metric, direction):
        keep = (shares["group"] == group) & (shares["metric"] == metric) & (shares["direction"] == direction)
        return shares[keep].set_index("tract")["share"]

    letter("a", 0.05, 7.35)
    cmap = plt.cm.magma_r
    for col, (group, label) in enumerate(groups):
        x = 0.72 + col * 1.4
        fig.text(
            (x + 0.68) / FIG_WIDTH, 7.42 / height, label, ha="center", va="center", fontsize=7.5, fontweight="bold"
        )
        for row, (metric, direction, _, _) in enumerate(tails):
            values = tail(group, metric, direction).reindex(TRACT_NAMES).fillna(0).to_numpy()
            ax = axes_at(x, 6.13 - row * 1.12, 1.36, 1.1)
            draw_tracts(ax, "left", np.repeat(values[:, None], 100, 1), cmap, 0, 35, lw=0.4)
    for row, (_, _, label, color) in enumerate(tails):
        y = (6.68 - row * 1.12) / height
        fig.text(0.38 / FIG_WIDTH, y, label, ha="center", va="center", fontsize=7.5, fontweight="bold", color=color)
    rect = [6.5 / FIG_WIDTH, 5.35 / height, 0.08 / FIG_WIDTH, 1.5 / height]
    colour_bar(fig, rect, cmap, 0, 35, "People with an extreme value (%)", [0, 10, 20, 30], orient="vertical")

    letter("b", 0.05, 4.62)
    ax = axes_at(0.62, 3.05, 6.35, 1.55)
    rng = np.random.default_rng(3)
    for i, (group, _) in enumerate(groups):
        healthy = "CN_OOF" if group == "Epilepsy" else "CN_OOF_age50plus"
        for j, (metric, direction, label, color) in enumerate(tails):
            x = i + (-0.2, 0.2)[j]
            share = tail(group, metric, direction)
            control = tail(healthy, metric, direction)
            ax.add_patch(
                plt.Rectangle(
                    (x - 0.17, control.min()), 0.34, control.max() - control.min(), fc="#B9BEC9", lw=0, zorder=1
                )
            )
            shown = share.dropna()
            spots = x + rng.uniform(-0.13, 0.13, len(shown))
            ax.scatter(spots, shown, s=9, marker="os"[j], color=color, alpha=0.65, lw=0, zorder=2)
            hidden = int(share.isna().sum())
            if hidden:
                ax.text(
                    x,
                    -2.4,
                    f"{hidden} tract{'s' if hidden > 1 else ''}",
                    fontsize=6.6,
                    ha="center",
                    va="center",
                    color="#555",
                )
            if hidden < 36:
                middle = share.fillna(0).median()
                if group != "Epilepsy" or metric != "fw":
                    ax.plot([x - 0.17, x + 0.17], [middle] * 2, color="#111", lw=1.6, zorder=3)
    ax.text(-0.44, -2.4, "<5 people", fontsize=6.6, ha="right", va="center", color="#555")
    ax.set(xlim=(-0.42, 3.42), ylim=(-4, 37), xticks=range(4), yticks=[0, 10, 20, 30])
    ax.set_xticklabels([label.replace("\n", " ") for _, label in groups])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("People with an\nextreme value (%)")
    handles = [
        plt.Line2D([], [], ls="", marker="o", color=FW_COLOR, ms=4),
        plt.Line2D([], [], ls="", marker="s", color=FAT_COLOR, ms=4),
        plt.Rectangle((0, 0), 1, 1, fc="#B9BEC9", lw=0),
    ]
    names = ["High free water", "Low anisotropy", "Healthy people, range over tracts"]
    ax.legend(handles, names, loc="upper left", fontsize=6.8, handletextpad=0.4, labelspacing=0.3, frameon=False)

    curve = pd.read_csv(INPUTS / "site_adaptation_curve.csv")
    curve = curve[curve["site_type"] != "pooled_summary"]
    sites = curve.groupby("site")["n_ctrl_total"].first().sort_values()
    short = {
        "SHIVA": "SHIVA",
        "IDEAS_GE_HDxt": "IDEAS",
        "pan_Philips_500_1000": "Precision Aging, Philips",
        "nacc_clariti_Siemens_500_1000": "NACC CLARiTI",
        "adni3_Siemens_Prisma_500_1000": "ADNI-3",
        "nacc_scan_Siemens_500_1000": "NACC SCAN",
        "adni4_Siemens_Prisma_500_1000": "ADNI-4",
        "wand_Siemens_Connectom_500_1200": "WAND",
        "pan_Siemens_500_1000": "Precision Aging, Siemens",
        "mcsa_Siemens_Prisma_500_1000": "Mayo Clinic",
    }
    shades = plt.cm.viridis(np.linspace(0, 0.88, len(sites)))
    marks = "oDsv^<>PXh"
    for panel, (metric, title) in enumerate((("fw", "Free water"), ("fat", "Tissue anisotropy"))):
        letter("cd"[panel], 0.05 + panel * 2.72, 2.48)
        ax = axes_at(0.62 + panel * 2.5, 0.45, 2.15, 1.95)
        k = np.linspace(4, 100, 200)
        ax.plot(k, 22.5 / np.sqrt(k), color="#111", ls=(0, (4, 2)), lw=1.1, zorder=4)
        for site, color, mark in zip(sites.index, shades, marks):
            rows = curve[(curve["site"] == site) & (curve["metric"] == metric)]
            none = rows[rows["method"] == "zero_shot_pop"]["person_mae_cp_mean"].iloc[0]
            fit = rows[rows["method"] == "eb_loc_scale"].sort_values("k_adapt_num")
            ax.scatter([-2], [none], s=17, marker=mark, color=color, lw=0, zorder=3, clip_on=False)
            ax.plot(fit["k_adapt_num"], fit["person_mae_cp_mean"], color=color, marker=mark, ms=2.8, lw=1)
        ax.set(xlim=(-5, 103), ylim=(0, 40), xticks=[-2, 20, 40, 60, 80, 100], yticks=[0, 10, 20, 30, 40])
        ax.set_xticklabels(["0", "20", "40", "60", "80", "100"])
        ax.set_xlabel("Local controls used", labelpad=2)
        ax.set_ylabel("Error for one person (centile points)" if panel == 0 else "")
        ax.set_title(title, fontsize=7.5, fontweight="bold", loc="center", pad=3)
    handles = [plt.Line2D([], [], color=c, marker=m, ms=3.6, lw=1) for c, m in zip(shades, marks)] + [
        plt.Line2D([], [], color="#111", ls=(0, (4, 2)), lw=1.1)
    ]
    names = [f"{short[s]} ({n})" for s, n in sites.items()] + ["Sampling error alone"]
    fig.legend(
        handles,
        names,
        loc="center left",
        bbox_to_anchor=(5.4 / FIG_WIDTH, 1.45 / height),
        fontsize=6.8,
        handlelength=1.8,
        labelspacing=0.45,
        title="Site (all controls)",
        title_fontsize=7,
        alignment="left",
        frameon=False,
    )
    return fig


FIGURES = {1: figure_s1, 2: figure_s2, 3: figure_s3, 5: figure_s5, 6: figure_s6, 7: figure_s7}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--figures", type=int, nargs="+", choices=sorted(FIGURES), default=sorted(FIGURES))
    parser.add_argument("--out", type=Path, default=Path(FIG_DIR), help="output folder")
    parser.add_argument("--format", choices=["png", "pdf", "svg"], default="png")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for number in args.figures:
        fig = FIGURES[number]()
        path = args.out / f"Supplementary_Figure_{number}.{args.format}"
        fig.savefig(path)
        plt.close(fig)
        print("saved", path)


if __name__ == "__main__":
    main()
