#!/usr/bin/env python3
"""Draw Supplementary Figures 1, 2, 3 and 5 of the FreeWater Brain Charts paper from group-level data.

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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_library import (
    DIVERGING, FAT_COLOR, FIG_WIDTH, FW_COLOR, INPUTS, PATTERN_COLOR, VIEWER,
    colour_bar, dot_rows, draw_surface, group_map, map_slice, new_figure, sample_on_surface,
)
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
        ("DX_MCI", "Mild cognitive\nimpairment"), ("DX_AD", "Alzheimer’s\ndisease"), ("DX_Epilepsy", "Focal epilepsy"),
        ("DX_SHIVA_cSVD", "Small vessel\ndisease"), ("DX_SHIVA_Control", "SHIVA controls"),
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
    colour_bar(fig, rect, DIVERGING, 20, 80, "Centile relative to healthy reference", ticks, fmt=[str(t) for t in ticks])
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
    ax.set(yticks=ticks, yticklabels=labels, xlim=(-0.35, 0.35), ylim=(y + 0.4, 0.6), xticks=[-0.3, -0.15, 0, 0.15, 0.3])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#E8E8E8", lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel("Partial correlation, tissue anisotropy", labelpad=1)
    handles = [plt.Line2D([], [], ls="", marker="o", mfc=c, mec=FAT_COLOR, ms=4.2) for c in (FAT_COLOR, "white")]
    fig.legend(
        handles, ["Everyone", "Healthy people only"], ncol=2, loc="center",
        bbox_to_anchor=(2.81 / FIG_WIDTH, 0.07 / height), fontsize=6.8, handletextpad=0.2, columnspacing=1, frameon=False,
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


FIGURES = {1: figure_s1, 2: figure_s2, 3: figure_s3, 5: figure_s5}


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
