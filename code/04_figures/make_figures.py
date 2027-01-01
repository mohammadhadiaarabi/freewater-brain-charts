#!/usr/bin/env python3
"""Draw the seven main figures of the FreeWater Brain Charts paper from group-level data.

Usage:
  python make_figures.py                      # all seven figures
  python make_figures.py --figures 4 6        # some of them
  python make_figures.py --out figures --format pdf
"""

import argparse
import sys
from pathlib import Path

import cmcrameri.cm as cmc
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, to_rgb
from matplotlib.path import Path as MplPath
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Polygon, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_library import (
    AGE_GRID,
    APP,
    BINS,
    COHORT_NAMES,
    CONTRASTS,
    DECADE_PROFILES,
    DIVERGING,
    FAT_COLOR,
    FIG_WIDTH,
    FRAME_GREY,
    FW_COLOR,
    GROUP_Z,
    INK,
    LOBES,
    MODELS,
    NATIVE,
    PATTERN_COLOR,
    PATTERN_MAPS,
    PATTERN_TESTS,
    PREVALENCE,
    PVS_COLOR,
    RED,
    SINGLE_SHELL_COLOR,
    SLOPES,
    TRACT_EFFECTS,
    TRACT_NAMES,
    VALUES,
    VIEWER,
    VOL_AGE,
    VOL_GROUP,
    WMH_COLOR,
    colour_bar,
    dot_rows,
    draw_direction_tracts,
    draw_surface,
    draw_tracts,
    group_map,
    map_slice,
    nearest_label,
    new_figure,
    panel_letter,
    prevalence_slice,
    random_effects,
    sample_on_surface,
    sex_average,
)
from common_paths import FIG_DIR


def median_curve(metric, region):
    """Fitted median by age, averaged over women and men."""
    return sex_average(metric, region)[3]  # rows: 5th, 10th, 25th, 50th, 75th, 90th, 95th centile


def fig1():
    """Study workflow."""
    H = 6.72
    W_ = FIG_WIDTH
    fig = plt.figure(figsize=(W_, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, W_), ylim=(0, H))
    ax.axis("off")
    Rn = fig.canvas.get_renderer()
    T = lambda x, y, s, fs=7, ha="center", va="center", c=INK, **k: ax.text(
        x, y, s, fontsize=fs, ha=ha, va=va, color=c, linespacing=1.12, **k
    )

    def mix(x, y, parts, fs):
        for s, b_ in parts:
            t = T(x, y, s, fs, "left", "baseline", fontweight="bold" if b_ else "normal")
            x += t.get_window_extent(Rn).width / fig.dpi

    def frame(l, x, y, w, h, parts):
        ax.add_patch(Rectangle((x, y), w, h, fc="white", ec=FRAME_GREY, lw=1.6, zorder=1))
        T(x, y + h + 0.1, l, 10, "left", "center", fontweight="bold")
        ax.add_patch(Rectangle((x + 0.07, y + h - 0.25), 0.025, 0.18, fc=RED, ec="none", zorder=3))
        mix(x + 0.13, y + h - 0.205, parts, 8.5)

    def poly(p, c, **k):
        ax.add_patch(Polygon(p, closed=True, fc=c, ec="none", **{"zorder": 3, **k}))

    def flow(x0, y0, x1, y1):
        u = np.array([x1 - x0, y1 - y0])
        u = u / np.hypot(*u)
        n = np.array([-u[1], u[0]])
        a = np.array([x0, y0])
        e = np.array([x1, y1])
        q_ = e - u * 0.09
        poly(
            [a + n * 0.028, q_ + n * 0.028, q_ + n * 0.075, e, q_ - n * 0.075, q_ - n * 0.028, a - n * 0.028],
            FRAME_GREY,
            zorder=4,
        )

    def person(x, y, s, c):
        ax.add_patch(Circle((x, y + s * 0.62), s * 0.24, fc=c, ec="none", zorder=4))
        v = [(-0.42, 0), (-0.42, 0.36), (-0.2, 0.38), (0, 0.38), (0.2, 0.38), (0.42, 0.36), (0.42, 0), (-0.42, 0)]
        ax.add_patch(
            PathPatch(
                MplPath([(x + a * s, y + b_ * s) for a, b_ in v], [1, 3, 3, 2, 3, 3, 2, 79]), fc=c, ec="none", zorder=4
            )
        )

    def shell(cx, cy, r, n, c, ms):
        i = np.arange(n) + 0.5
        ph = np.arccos(1 - 2 * i / n)
        th = np.pi * (1 + 5**0.5) * i
        x, y, zz = (np.cos(th) * np.sin(ph), np.cos(ph), np.sin(th) * np.sin(ph))
        f = zz > 0
        ax.add_patch(Circle((cx, cy), r, fc=c, ec=c, lw=0.8, alpha=0.1, zorder=2))
        ax.add_patch(Circle((cx, cy), r, fc="none", ec=c, lw=0.8, alpha=0.7, zorder=2))
        ax.scatter(cx + r * x[~f], cy + r * y[~f], s=ms * 0.6, color=c, alpha=0.3, lw=0, zorder=2)
        ax.scatter(cx + r * x[f], cy + r * y[f], s=ms, color=c, lw=0, zorder=3)

    def sub(x, y, w, h):
        return fig.add_axes([x / W_, y / H, w / W_, h / H], zorder=6)

    def clean(a, xl=None, yl=None):
        a.tick_params(labelsize=6.8, pad=1.5, length=2)
        if xl:
            a.set_xlabel(xl, fontsize=6.8, labelpad=1)
        if yl:
            a.set_ylabel(yl, fontsize=6.8, labelpad=1.5)

    mix(0.05, 6.5, (("White matter free water ", 0), ("brain charts framework", 1)), 13)
    # a cohorts
    y, h = (4.12, 2.08)
    x, w = (0.05, 2.72)
    frame("a", x, y, w, h, (("Multi-shell", 1), (" data", 0)))
    cx = x + 0.5
    cy = y + 1.47
    ax.add_patch(
        FancyBboxPatch(
            (cx - 0.36, cy - 0.27),
            0.72,
            0.5,
            boxstyle="round,pad=0,rounding_size=0.09",
            fc="#DDE1E8",
            ec=INK,
            lw=1,
            zorder=2,
        )
    )
    ax.add_patch(Circle((cx, cy), 0.185, fc="white", ec=INK, lw=1, zorder=3))
    ax.add_patch(Circle((cx, cy), 0.14, fc="#3A3F4A", ec="none", zorder=3))
    tb = [(cx - 0.055, cy - 0.02), (cx + 0.055, cy - 0.02), (cx + 0.125, cy - 0.25), (cx - 0.125, cy - 0.25)]
    poly(tb, "white", zorder=5)
    ax.plot(*zip(*tb + tb[:1]), color=INK, lw=0.9, zorder=6)
    ax.add_patch(Rectangle((cx - 0.125, cy - 0.31), 0.25, 0.06, fc="#B9BFCA", ec=INK, lw=0.9, zorder=6))
    ax.add_patch(Rectangle((cx - 0.29, cy + 0.11), 0.08, 0.05, fc=FAT_COLOR, ec="none", zorder=4))
    for i in range(12):
        person(cx - 0.35 + i % 6 * 0.14, y + 0.92 - i // 6 * 0.18, 0.155, FW_COLOR if i % 3 else FAT_COLOR)
    T(cx, y + 0.6, "4,720 scans", 7, fontweight="bold")
    T(cx, y + 0.32, "4,521 people\n21 cohorts\n3 vendors", 7)
    G = VALUES["fig1a"]["rows"]
    cg = [FW_COLOR, "#6F9BD8", FAT_COLOR, PATTERN_COLOR]
    a = sub(x + 1.77, y + 0.42, 0.86, 1.36)
    for i, (n_, l_, u_, g_) in enumerate(G):
        a.plot([l_, u_], [-i] * 2, color=cg[g_], lw=3.4, solid_capstyle="round")
        a.text(8, -i, n_, ha="right", va="center", fontsize=6.6)
    a.set(xlim=(13, 98), ylim=(-12.6, 0.6), yticks=[], xticks=[20, 55, 90])
    a.spines["left"].set_visible(False)
    clean(a, "Age (years)")
    for i, (s_, c_) in enumerate((("Healthy", cg[0]), ("Mixed", cg[1]), ("Patients", cg[2]), ("External", cg[3]))):
        xx = x + [1.0, 1.41, 1.77, 2.2][i]
        ax.add_patch(Rectangle((xx, y + 0.055), 0.05, 0.06, fc=c_, ec="none", zorder=4))
        T(xx + 0.07, y + 0.083, s_, 6.5, "left")
    # b preprocessing
    flow(2.79, 5.1, 2.97, 5.1)
    x, w = (3.0, 1.27)
    frame("b", x, y, w, h, (("Image", 1), (" processing", 0)))
    shell(x + 0.36, y + 1.45, 0.27, 42, FW_COLOR, 5)
    shell(x + 0.36, y + 1.45, 0.14, 14, FAT_COLOR, 4)
    ax.scatter([x + 0.36], [y + 1.45], s=9, color=INK, zorder=5)
    for i, (c_, s_) in enumerate(((INK, "b = 0"), (FAT_COLOR, "Low shell"), (FW_COLOR, "Main"))):
        ax.scatter([x + 0.7], [y + 1.6 - i * 0.15], s=9, color=c_, lw=0, zorder=4)
        T(x + 0.75, y + 1.6 - i * 0.15, s_, 6.8, "left")
    poly([(x + w / 2 - 0.1, y + 1.12), (x + w / 2 + 0.1, y + 1.12), (x + w / 2, y + 1.05)], INK)
    for i, s_ in enumerate(("Denoising", "Gibbs-ringing removal", "Motion and distortion", "Quality control")):
        ax.add_patch(
            Rectangle((x + 0.07, y + 0.8 - i * 0.235), w - 0.14, 0.19, fc="#F0F0F0", ec="#444", lw=0.8, zorder=2)
        )
        T(x + w / 2, y + 0.89 - i * 0.235, s_, 6.8)
    # c model
    flow(4.29, 5.1, 4.47, 5.1)
    x, w = (4.5, 2.54)
    frame("c", x, y, w, h, (("Two-compartment", 1), (" model", 0)))
    a = sub(x + 0.36, y + 1.17, 0.88, 0.6)
    bb = np.linspace(0, 1.2, 60)
    f_ = 0.2
    a.plot(bb, np.exp(-3 * bb), color=FW_COLOR, lw=1.5)
    a.plot(bb, np.exp(-0.7 * bb), color=FAT_COLOR, lw=1.5)
    a.plot(bb, f_ * np.exp(-3 * bb) + (1 - f_) * np.exp(-0.7 * bb), color=INK, lw=1.3, ls=(0, (3, 1.5)))
    a.set(xlim=(0, 1.2), ylim=(0, 1.03), xticks=[0, 0.6, 1.2], yticks=[0, 1])
    a.set_xticklabels(["0", "600", "1,200"])
    clean(a, "b (s/mm²)", "Signal")
    for i, (s_, c_, l_) in enumerate(
        (("Tissue", FAT_COLOR, "-"), ("Measured", INK, (0, (3, 1.5))), ("Free water", FW_COLOR, "-"))
    ):
        ax.plot([x + 1.4, x + 1.58], [y + 1.64 - i * 0.17] * 2, color=c_, lw=1.5, ls=l_, zorder=4)
        T(x + 1.63, y + 1.64 - i * 0.17, s_, 7, "left")
    ax.add_patch(Rectangle((x + 0.3, y + 0.7), w - 0.6, 0.2, fc="white", ec="none", zorder=2))
    T(x + w / 2 + 0.05, y + 0.82, "$S/S_0 = f\\,e^{-bD_w} + (1-f)\\,e^{-bD_t}$", 8)
    for j, (m, r_, cm, lo, hi, nm, cc) in enumerate(
        (
            ("fw_u8_b64", "fw_range", plt.cm.Blues, 0.05, 0.35, "Free water", FW_COLOR),
            ("fat_u8_b64", "fat_range", cmc.navia_r, 0.3, 0.8, "Tissue anisotropy", FAT_COLOR),
        )
    ):
        V = group_map("CN_70_79", m, VIEWER[r_])
        xx = x + 0.08 + j * 1.24
        map_slice(sub(xx, y + 0.17, 0.46, 0.54), V, z=22, cmap=cm, vmin=lo, vmax=hi, bg="t1")
        map_slice(sub(xx + 0.47, y + 0.19, 0.66, 0.5), V, x=-26, cmap=cm, vmin=lo, vmax=hi, bg="t1")
        T(xx + 0.57, y + 0.1, nm, 7, fontweight="bold", c=cc)
    # connector c -> d
    y2, h2 = (2.02, 1.72)
    xc = 5.77
    ax.plot(
        [xc, xc, 0.95, 0.95],
        [y - 0.01, 3.95, 3.95, 3.88],
        color=FRAME_GREY,
        lw=3.6,
        solid_joinstyle="miter",
        solid_capstyle="butt",
        zorder=2,
    )
    poly([(0.86, 3.89), (1.04, 3.89), (0.95, y2 + h2 + 0.01)], FRAME_GREY, zorder=4)
    # d harmonization
    x, w = (0.05, 1.85)
    frame("d", x, y2, w, h2, (("Site", 1), (" harmonization", 0)))
    pass
    of = APP["harmonization_global"]["fw"]["offsets"]
    ks = sorted([k for k in of if k != "shiva_ext"], key=lambda k: of[k])
    co = plt.cm.viridis(np.linspace(0.05, 0.88, len(ks)))
    for j, s_ in enumerate(("Before", "After")):
        a = sub(x + 0.05 + j * 0.95, y2 + 0.5, 0.8, 0.82)
        xs = np.linspace(-0.1, 0.1, 260)
        for i, k in enumerate(ks[::-1]):
            m = of[k] if j == 0 else 0
            yb = i * 0.33
            g_ = np.exp(-(((xs - m) / 0.013) ** 2) / 2)
            a.fill_between(xs, yb, yb + g_, color=co[::-1][i], alpha=0.9, lw=0, zorder=30 - i)
            a.plot(xs, yb + g_, color="white", lw=0.5, zorder=30 - i)
        a.plot([0, 0], [0, len(ks) * 0.33 + 0.6], color="#555", lw=0.6, ls=(0, (3, 2)), zorder=40)
        a.set(xlim=(-0.1, 0.085), ylim=(-0.05, len(ks) * 0.33 + 0.8))
        a.axis("off")
        T(x + 0.48 + j * 0.95, y2 + 1.39, s_, 6.8, fontweight="bold")
    poly([(x + 0.87, y2 + 0.98), (x + 0.87, y2 + 0.8), (x + 0.96, y2 + 0.89)], INK)
    T(x + w / 2, y2 + 0.42, "Free water by cohort", 6.8, c="#444")
    T(x + w / 2, y2 + 0.17, "3,297 reference scans\n3,249 healthy people", 7, fontweight="bold")
    # e charts
    flow(1.92, 2.88, 2.1, 2.88)
    x, w = (2.13, 4.91)
    frame("e", x, y2, w, h2, (("Reference", 1), (" charts from 18 to 92 years", 0)))
    for j, (k, c_, nm, yl, yt) in enumerate(
        (
            ("fw", FW_COLOR, "Free water", (0.115, 0.235), [0.12, 0.16, 0.2]),
            ("fat", FAT_COLOR, "Tissue anisotropy", (0.43, 0.585), [0.45, 0.5, 0.55]),
        )
    ):
        g = (np.array(APP["models"][k]["mni_wm"]["grid_m"]) + np.array(APP["models"][k]["mni_wm"]["grid_f"])) / 2
        a = sub(x + 0.38 + j * 1.3, y2 + 0.36, 0.88, 0.95)
        for a_, b_, al in ((0, 6, 0.14), (1, 5, 0.18), (2, 4, 0.3)):
            a.fill_between(AGE_GRID, g[a_], g[b_], color=c_, alpha=al, lw=0)
        a.plot(AGE_GRID, g[3], color=c_, lw=1.6)
        a.set(xlim=(18, 92), ylim=yl, xticks=[20, 50, 80], yticks=yt)
        clean(a, "Age (years)")
        T(x + 0.82 + j * 1.3, y2 + 1.37, nm, 7, fontweight="bold", c=c_)
    lab = nearest_label(np.where(np.isin(LOBES, [3, 6, 5, 8, 4, 2]), LOBES, 0))
    lcol = np.full((256, 3), 0.8)
    for k, c_ in {3: "#4C78C4", 6: "#E2703A", 5: "#2BA59B", 8: "#E3B23C", 4: "#7A3E9D", 2: "#C43E3E"}.items():
        lcol[k] = to_rgb(c_)
    draw_surface(sub(x + 2.62, y2 + 0.3, 1.08, 1.0), "lq", lcol[lab])
    draw_direction_tracts(sub(x + 3.74, y2 + 0.3, 1.12, 1.0), "left", lw=0.42)
    T(x + 3.16, y2 + 1.4, "61 regions", 7, fontweight="bold")
    T(x + 4.3, y2 + 1.4, "72 tracts", 7, fontweight="bold")
    T(x + 3.16, y2 + 0.2, "standard space", 6.8, c="#444")
    T(x + 4.3, y2 + 0.2, "each person’s own space", 6.8, c="#444")
    # f evaluation
    y3, h3 = (0.05, 1.62)
    flow(4.58, 2.01, 4.58, 1.68)
    x, w = (0.05, 6.99)
    frame("f", x, y3, w, h3, (("Tests", 1), (" and applications", 0)))
    TW_ = 1.3
    X = [x + 0.09 + i * 1.373 for i in range(5)]
    bg = ["#FBEDE9", "#EAF1FA", "#F1EAF5", "#E7F4F2", "#F1F2F5"]
    nm = ["Disease groups", "WMH and PVS", "Within-cohort ageing", "Single- vs multi-shell", "Open web tool"]
    for i in range(5):
        ax.add_patch(
            FancyBboxPatch(
                (X[i], y3 + 0.26),
                TW_,
                0.98,
                boxstyle="round,pad=0,rounding_size=0.05",
                fc=bg[i],
                ec="#444",
                lw=0.8,
                zorder=2,
            )
        )
        T(X[i] + TW_ / 2, y3 + 0.14, nm[i], 7, fontweight="bold")
    for j, (g_, s_) in enumerate((("Dementia", "Dementia"), ("cSVD_extensive", "Small vessel"))):
        draw_tracts(
            sub(X[0] + 0.02 + j * 0.64, y3 + 0.39, 0.63, 0.68),
            "left",
            GROUP_Z[g_][:, j],
            plt.cm.RdBu_r,
            -0.8,
            0.8,
            lw=0.28,
        )
        T(X[0] + 0.335 + j * 0.64, y3 + 1.13, s_, 6.6)
        T(X[0] + 0.335 + j * 0.64, y3 + 0.35, ("free water", "anisotropy")[j], 6.6, c=(FW_COLOR, "#1B7A70")[j])
    for j, (m_, s_, e_, k_) in enumerate(
        (("wmh_anisotropy", "WMH", "anisotropy", "#1B7A70"), ("pvs_free_water", "PVS", "free water", FW_COLOR))
    ):
        draw_tracts(
            sub(X[1] + 0.02 + j * 0.64, y3 + 0.39, 0.63, 0.68),
            "left",
            TRACT_EFFECTS[m_],
            plt.cm.RdBu_r,
            -0.3,
            0.3,
            lw=0.28,
        )
        T(X[1] + 0.335 + j * 0.64, y3 + 1.13, s_, 6.6)
        T(X[1] + 0.335 + j * 0.64, y3 + 0.35, e_, 6.6, c=k_)
    a = sub(X[2] + 0.14, y3 + 0.5, 1.04, 0.69)
    a.patch.set_alpha(0)
    t_ = SLOPES[SLOPES.metric == "fw"].to_dict("records")
    for i, q_ in enumerate(t_):
        a.plot(1000.0 * np.array([q_["ci_low"], q_["ci_high"]]), [-i] * 2, color=FW_COLOR, lw=1.1)
        a.scatter([1000.0 * q_["slope_per_decade"]], [-i], s=9, color=FW_COLOR, lw=0, zorder=3)
    a.axvline(0, color="#777", lw=0.7)
    a.set(xlim=(-11, 21), ylim=(-7.6, 0.6), yticks=[], xticks=[0, 10])
    a.set_xticklabels(["0", "+0.01"])
    a.spines["left"].set_visible(False)
    a.tick_params(labelsize=6.6, pad=1, length=2)
    T(X[2] + TW_ / 2 + 0.1, y3 + 0.325, "per decade", 6.6)
    a = sub(X[3] + 0.3, y3 + 0.47, 0.9, 0.7)
    a.patch.set_alpha(0)
    sm = APP["ss_vs_ms_lifespan"]
    sa = np.array(sm["age_grid"])
    a.plot(sa, sm["methods"]["ms_hoy"]["fw_med"], color=FW_COLOR, lw=1.6)
    a.plot(sa, sm["methods"]["ss_fixed_md065"]["fw_med"], color=SINGLE_SHELL_COLOR, lw=1.6, ls=(0, (4, 1.5)))
    a.set(xlim=(18, 92), ylim=(0.06, 0.215), xticks=[20, 50, 80], yticks=[0.1, 0.2])
    a.tick_params(labelsize=6.6, pad=1, length=2)
    a.text(22, 0.17, "Multi", fontsize=6.6, color=FW_COLOR)
    a.text(26, 0.105, "Single", fontsize=6.6, color="#B9501F")
    ax.add_patch(Rectangle((X[4] + 0.09, y3 + 0.33), 1.12, 0.83, fc="white", ec=INK, lw=0.8, zorder=3))
    ax.add_patch(Rectangle((X[4] + 0.09, y3 + 1.06), 1.12, 0.1, fc="#5C6470", ec=INK, lw=0.8, zorder=3))
    ax.scatter(
        [X[4] + 0.15 + i * 0.06 for i in range(3)],
        [y3 + 1.11] * 3,
        s=4,
        color=["#E2703A", "#E3B23C", "#2BA59B"],
        lw=0,
        zorder=5,
    )
    map_slice(
        sub(X[4] + 0.11, y3 + 0.36, 0.5, 0.66),
        group_map("CN_70_79", "fw_u8_b64", VIEWER["fw_range"]),
        z=22,
        cmap=plt.cm.Blues,
        vmin=0.05,
        vmax=0.35,
        bg="t1",
    )
    a = sub(X[4] + 0.68, y3 + 0.46, 0.48, 0.48)
    g = np.array(APP["models"]["fw"]["mni_wm"]["grid_f"])
    a.fill_between(AGE_GRID, g[0], g[6], color=FW_COLOR, alpha=0.18, lw=0)
    a.fill_between(AGE_GRID, g[2], g[4], color=FW_COLOR, alpha=0.3, lw=0)
    a.plot(AGE_GRID, g[3], color=FW_COLOR, lw=1.2)
    a.scatter([74], [0.2], s=16, color=RED, zorder=5, lw=0)
    a.set(xlim=(18, 92), xticks=[], yticks=[])
    return fig


def fig2():
    """Centile charts of free water and tissue anisotropy."""
    H = 7.2
    fig = plt.figure(figsize=(FIG_WIDTH, H))
    R = lambda x, y, w, h: fig.add_axes([x / FIG_WIDTH, y / H, w / FIG_WIDTH, h / H])
    # a coverage
    for j, (k, c, nm, yl, x0) in enumerate(
        (
            ("fw", FW_COLOR, "White matter free water", (0.115, 0.232), 0.55),
            ("fat", FAT_COLOR, "Tissue fractional anisotropy", (0.425, 0.605), 4.2),
        )
    ):
        ax = R(x0, 4.2, 2.62, 2.0)
        g = sex_average(k, "mni_wm")
        for a_, b_, al in ((0, 6, 0.13), (1, 5, 0.16), (2, 4, 0.25)):
            ax.fill_between(AGE_GRID, g[a_], g[b_], color=c, alpha=al, lw=0)
        for sx, mk, ls, mfc in (("F", "o", "-", c), ("M", "s", (0, (4, 1.6)), "white")):
            ax.plot(
                AGE_GRID,
                MODELS[k]["mni_wm"]["grid_" + sx.lower()][3],
                color=c,
                lw=1.7,
                ls=ls,
                zorder=4,
                label={"F": "Female median", "M": "Male median"}[sx],
            )
            bb = [q_ for q_ in APP["binned_cn"][k] if q_["sex"] == sx]
            ax.scatter(
                [q_["age"] for q_ in bb],
                [q_["med"] for q_ in bb],
                s=[9 * np.log10(q_["n"]) for q_ in bb],
                marker=mk,
                fc=mfc,
                ec=c,
                lw=0.7,
                alpha=0.75,
                zorder=3,
            )
        for q_, l in ((0, "5th"), (2, "25th"), (3, "50th"), (4, "75th"), (6, "95th")):
            ax.text(93, g[q_][-1], l, fontsize=6.8, va="center", color=c)
        ax.set(xlim=(17, 92), ylim=yl, xticks=range(20, 91, 10))
        ax.set_xlabel("Age (years)", labelpad=1.5)
        ax.set_ylabel(nm)
        ax.legend(loc="upper left" if j == 0 else "lower left", fontsize=6.8, handlelength=2.2, borderaxespad=0.2)
        panel_letter(None, "ab"[j], fig=fig, xy=((x0 - 0.5) / FIG_WIDTH, 6.93 / H))
        h_ = R(x0, 6.25, 2.62, 0.55)
        n = APP["cn_decades"]
        xs = [20, 30, 40, 50, 60, 70, 80, 88.5]
        h_.bar(xs, [d_["total"] for d_ in n], width=[9.2] * 7 + [6.2], color=c, alpha=0.35, lw=0)
        h_.set_yscale("log")
        h_.set(xlim=(17, 92), ylim=(10, 9000), yticks=[10, 100, 1000], yticklabels=["10", "100", "1k"], xticks=[])
        h_.minorticks_off()
        h_.spines["bottom"].set_visible(False)
        for x_, d_ in zip(xs, n):
            h_.text(
                x_ + (1.9 if d_["total"] > 1000 else 0),
                d_["total"] * 1.25,
                f"{d_['total']:,}",
                fontsize=6.8,
                ha="center",
                va="bottom",
                color=INK,
            )
        h_.set_ylabel("Scans", fontsize=7)
    # c brains
    panel_letter(None, "c", fig=fig, xy=(0.05 / FIG_WIDTH, 3.72 / H))
    ms = ["CN_25_34", "CN_35_49", "CN_50_59", "CN_60_69", "CN_70_79", "CN_80plus"]
    lb = ["25–34", "35–49", "50–59", "60–69", "70–79", "80 or older"]
    for r_, (k, rg, lim, nm) in enumerate(
        (("fw_u8_b64", "fw_range", 0.1, "Free water"), ("fat_u8_b64", "fat_range", 0.1, "Tissue\nanisotropy"))
    ):
        base = group_map("CN_lt25", k, VIEWER[rg])
        for j, m in enumerate(ms):
            ax = R(0.62 + j * 1.075, 2.3 - r_ * 1.14, 1.1, 1.25)
            vv = sample_on_surface(group_map(m, k, VIEWER[rg]) - base)
            draw_surface(ax, "lq", DIVERGING(np.clip((vv + lim) / (2 * lim), 0, 1))[:, :3])
            if r_ == 0:
                fig.text(
                    (0.62 + j * 1.075 + 0.55) / FIG_WIDTH,
                    3.55 / H,
                    lb[j],
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    fontweight="bold",
                )
        fig.text(
            0.36 / FIG_WIDTH,
            (2.95 - r_ * 1.14) / H,
            nm,
            ha="center",
            va="center",
            fontsize=7,
            fontweight="bold",
            color=(FW_COLOR, FAT_COLOR)[r_],
        )
    colour_bar(
        fig,
        [2.35 / FIG_WIDTH, 1.02 / H, 2.4 / FIG_WIDTH, 0.08 / H],
        DIVERGING,
        -0.1,
        0.1,
        "Difference from people younger than 25 years",
        [-0.1, -0.05, 0, 0.05, 0.1],
        fmt=["−0.10", "−0.05", "0", "+0.05", "+0.10"],
    )
    return fig


def fig3():
    """Where white matter changes with age."""
    pc = 100 * (DECADE_PROFILES["80+"] - DECADE_PROFILES["18-29"]) / DECADE_PROFILES["18-29"]
    H = 7.35
    fig = plt.figure(figsize=(FIG_WIDTH, H))
    R = lambda x, y, w, h: fig.add_axes([x / FIG_WIDTH, y / H, w / FIG_WIDTH, h / H])
    panel_letter(None, "a", fig=fig, xy=(0.05 / FIG_WIDTH, 7.1 / H))
    for r_, (k, lim, nm, c) in enumerate(((0, 45, "Free water", FW_COLOR), (1, 18, "Tissue\nanisotropy", FAT_COLOR))):
        y = 5.45 - r_ * 1.72
        for j, (v, w) in enumerate((("left", 1.98), ("top", 1.28), ("front", 1.46))):
            draw_tracts(R(0.68 + [0, 1.98, 3.26][j], y, w, 1.68), v, pc[:, k], DIVERGING, -lim, lim, lw=0.42)
        fig.text(0.38 / FIG_WIDTH, (y + 0.84) / H, nm, ha="center", va="center", fontsize=7, fontweight="bold", color=c)
        colour_bar(
            fig,
            [5.66 / FIG_WIDTH, (y + 0.95) / H, 1.2 / FIG_WIDTH, 0.08 / H],
            DIVERGING,
            -lim,
            lim,
            "Change, 80+ versus\n18–29 years (%)",
            [-lim, 0, lim],
            fmt=[f"−{lim}", "0", f"+{lim}"],
        )
    # b regions
    panel_letter(None, "b", fig=fig, xy=(0.05 / FIG_WIDTH, 3.42 / H))
    rg = [
        ("pv", "Periventricular"),
        ("distal", "Away from ventricles"),
        None,
        ("lobe_parietal", "Parietal"),
        ("lobe_insula", "Insula"),
        ("lobe_occipital", "Occipital"),
        ("lobe_frontal", "Frontal"),
        ("lobe_temporal", "Temporal"),
        ("lobe_cerebellum", "Cerebellum"),
        None,
        ("art_pca", "Posterior cerebral a."),
        ("art_mca", "Middle cerebral a."),
        ("art_aca", "Anterior cerebral a."),
        ("art_vb", "Vertebrobasilar a."),
    ]
    for j, (k, c, xl, nm) in enumerate(
        (
            ("fw", FW_COLOR, (0, 38), "Free water change (%)"),
            ("fat", FAT_COLOR, (-14, 0), "Tissue anisotropy change (%)"),
        )
    ):
        ax = R(1.22 + j * 1.32, 0.45, 1.2, 2.85)
        y = 0
        tk = []
        tl = []
        for q_ in rg:
            if q_ is None:
                y -= 0.55
                continue
            m = MODELS[k][q_[0]]["milestones"]
            lo, hi = m["delta_25_85_pct_ci"]
            ax.plot([lo, hi], [y, y], color=c, lw=1.3, solid_capstyle="butt")
            ax.scatter([m["delta_25_85_pct"]], [y], s=20, color=c, zorder=3, lw=0)
            tk.append(y)
            tl.append(q_[1])
            y -= 1
        gm = MODELS[k]["mni_wm"]["milestones"]["delta_25_85_pct"]
        ax.axvline(gm, color="#999", lw=0.8, ls=(0, (3, 2)), zorder=0)
        ax.set(yticks=tk, yticklabels=tl if j == 0 else [], xlim=xl, ylim=(y + 0.4, 0.7))
        ax.set_xlabel(nm.replace(" change", "\nchange"), labelpad=2)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#E8E8E8", lw=0.5)
        ax.set_axisbelow(True)
        ax.text(gm, 0.75, "all white matter", fontsize=6.8, color="#666", ha="center", va="bottom")
    # c profiles
    panel_letter(None, "c", fig=fig, xy=(3.98 / FIG_WIDTH, 3.42 / H))
    ds = ["18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80+"]
    cc = plt.cm.viridis(np.linspace(0, 0.9, 7))
    for j, (t, nm) in enumerate((("CG_left", "Cingulum"), ("UF_left", "Uncinate"), ("CST_left", "Corticospinal"))):
        for r_, k in enumerate((0, 1)):
            ax = R(4.55 + j * 0.86, 1.93 - r_ * 1.3, 0.74, 1.12)
            for d_, c in zip(ds, cc):
                ax.plot(np.arange(5, 95), DECADE_PROFILES[d_][TRACT_NAMES.index(t), k, 5:95], color=c, lw=1)
            ax.set(
                xlim=(5, 94),
                xticks=[5, 94],
                xticklabels=[] if r_ == 0 else ["0", "1"],
                ylim=(0.1, 0.33) if r_ == 0 else (0.3, 0.8),
                yticks=[0.1, 0.2, 0.3] if r_ == 0 else [0.4, 0.6, 0.8],
            )
            if j:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(("Free water", "Tissue anisotropy")[r_], fontsize=7, labelpad=2)
            if r_ == 0:
                ax.set_title(nm, fontsize=7, loc="center", pad=3)
            if r_ == 1 and j == 1:
                ax.set_xlabel("Position along tract", labelpad=1)
    hs = [plt.Line2D([], [], color=c, lw=1.6) for c in cc]
    fig.legend(
        hs,
        ["18–29", "30s", "40s", "50s", "60s", "70s", "80+"],
        ncol=7,
        loc="center",
        bbox_to_anchor=(5.55 / FIG_WIDTH, 0.14 / H),
        fontsize=6.8,
        handlelength=0.9,
        columnspacing=0.7,
        handletextpad=0.3,
        frameon=False,
    )
    return fig


def fig4():
    """Robustness and repeatability of the charts."""
    H = 7.2
    fig, R, L = new_figure(H)
    L("a", 0.05, 6.95)
    for j, (k, c, xl, nm) in enumerate(
        (
            ("fw", FW_COLOR, (-11, 21), "Free water, change\nper decade ($×10^{-3}$)"),
            ("fat", FAT_COLOR, (-30, 12), "Tissue anisotropy, change\nper decade ($×10^{-3}$)"),
        )
    ):
        T_, y, ci, m, hk, p, pi = random_effects(k)
        it = [
            (f"{COHORT_NAMES[t_['cohort']]} ({t_['n']:,})", 1000.0 * y[i], *1000.0 * ci[i], "o", True)
            for i, t_ in enumerate(T_)
        ] + [None, ("Pooled", 1000.0 * m, 1000.0 * hk[0], 1000.0 * hk[1], "D", True)]
        ax = R(1.25 + j * 1.5, 4.35, 1.35, 2.45)
        tk = dot_rows(ax, it, c, xl, labels=j == 0)
        ax.plot([1000.0 * pi[0], 1000.0 * pi[1]], [tk[-1]] * 2, color=c, lw=0.8, ls=(0, (2, 1.5)))
        ax.axvline(0, color="#777", lw=0.8, zorder=1)
        ax.set_xlabel(nm, labelpad=2)
    L("b", 4.25, 6.95)
    F, F2 = [
        [
            None if q_ is None else (*q_, "s" if "raw" in q_[0] else "o", "raw" not in q_[0])
            for q_ in VALUES["fig4b"][k_]
        ]
        for k_ in ("free_water", "tissue_anisotropy")
    ]
    for j, (it, c, xl, nm) in enumerate(
        (
            (F, FW_COLOR, (0, 50), "Free water\n($×10^{-3}$)"),
            (F2, FAT_COLOR, (-63, 0), "Tissue anisotropy\n($×10^{-3}$)"),
        )
    ):
        ax = R(5.72 + j * 0.72, 4.35, 0.62, 2.45)
        dot_rows(ax, it, c, xl, labels=j == 0, ms=16)
        ax.set_xlabel(nm, labelpad=2, fontsize=7)
        ax.set_xticks([0, 25, 50] if j == 0 else [-50, -25, 0])
        ax.set_xticklabels(["0", "25", "50"] if j == 0 else ["−50", "−25", "0"])
    L("c", 0.05, 3.45)
    S = VALUES["fig4c"]["rows"]
    ax = R(1.45, 0.62, 2.35, 2.55)
    tk = []
    tl = []
    for i, (l, a1, a2, b1, b2, n0, n1) in enumerate(S):
        for d_, u, v, c, m in ((0.17, a1, a2, "#3B6FB6", "o"), (-0.17, b1, b2, PATTERN_COLOR, "s")):
            ax.plot([v, u], [-i + d_] * 2, color=c, lw=1.2, alpha=0.55)
            ax.scatter([u], [-i + d_], s=20, fc="white", ec=c, marker=m, lw=1, zorder=3)
            ax.scatter([v], [-i + d_], s=20, color=c, marker=m, lw=0, zorder=3)
        ax.fill_betweenx([-i - 0.36, -i + 0.36], n0, n1, color="#B9BEC8", lw=0, zorder=0)
        tk.append(-i)
        tl.append(l.replace(", ", ",\n"))
    ax.set(yticks=tk, yticklabels=tl, xlim=(0, 85), ylim=(-3.55, 0.5), xticks=[0, 20, 40, 60, 80])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Accuracy of guessing the site (%)", labelpad=2)
    P2 = plt.Line2D
    hs = [
        P2([], [], marker="o", ls="", mfc="#3B6FB6", mec="#3B6FB6", ms=4.5),
        P2([], [], marker="s", ls="", mfc=PATTERN_COLOR, mec=PATTERN_COLOR, ms=4.5),
        P2([], [], marker="o", ls="", mfc="white", mec="#555", ms=4.5),
        P2([], [], marker="o", ls="", mfc="#555", mec="#555", ms=4.5),
        plt.Rectangle((0, 0), 1, 1, color="#B9BEC8"),
    ]
    fig.legend(
        hs,
        ["Linear", "Random forest", "Raw", "Harmonized", "Chance range"],
        ncol=5,
        loc="center",
        bbox_to_anchor=(2.05 / FIG_WIDTH, 0.12 / H),
        fontsize=6.8,
        columnspacing=0.8,
        handletextpad=0.2,
        handlelength=1.1,
        frameon=False,
    )
    L("d", 4.05, 3.45)
    I = VALUES["fig4d_icc"]["rows"]
    ax = R(5.22, 1.92, 1.75, 1.25)
    for d_, o, c in ((0.16, 1, FW_COLOR), (-0.16, 4, FAT_COLOR)):
        y = 0
        tk = []
        for q_ in I:
            if q_ is None:
                y -= 0.5
                continue
            ax.plot(q_[o + 1 : o + 3], [y + d_] * 2, color=c, lw=1.2)
            ax.scatter([q_[o]], [y + d_], s=16, color=c, zorder=3, lw=0)
            tk.append(y)
            y -= 1
    ax.set(yticks=tk, yticklabels=[q_[0] for q_ in I if q_], xlim=(-0.25, 1.03), ylim=(y + 0.4, 0.55))
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Intraclass correlation", labelpad=1)
    ax.grid(axis="x", color="#E8E8E8", lw=0.5)
    ax.set_axisbelow(True)
    ax = R(5.22, 0.62, 1.75, 0.85)
    for i, (nm, a_, b_) in enumerate(VALUES["fig4d_change"]["rows"]):
        ax.barh(-i + 0.18, a_, 0.32, color=FW_COLOR)
        ax.barh(-i - 0.18, b_, 0.32, color=FAT_COLOR)
        for v, d_ in ((a_, 0.18), (b_, -0.18)):
            ax.text(v + 0.8, -i + d_, f"{v:.1f}", va="center", fontsize=6.8)
    ax.set(
        yticks=[0, -1, -2],
        yticklabels=[q_[0] for q_ in VALUES["fig4d_change"]["rows"]],
        xlim=(0, 54),
        ylim=(-2.45, 0.45),
    )
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Absolute units ($×10^{-3}$)", labelpad=1)
    fig.legend(
        [plt.Rectangle((0, 0), 1, 1, color=FW_COLOR), plt.Rectangle((0, 0), 1, 1, color=FAT_COLOR)],
        ["Free water", "Tissue anisotropy"],
        ncol=2,
        loc="center",
        bbox_to_anchor=(5.9 / FIG_WIDTH, 0.12 / H),
        fontsize=6.8,
        handlelength=1,
        handletextpad=0.4,
        columnspacing=1.2,
        frameon=False,
    )
    return fig


def fig5():
    """Clinical groups and external validation."""
    H = 7.1
    fig, R, L = new_figure(H)
    L("a", 0.05, 6.85)
    gs = [
        ("MCI", "Mild cognitive\nimpairment"),
        ("Dementia", "Dementia"),
        ("Epilepsy", "Focal epilepsy"),
        ("cSVD_extensive", "Small vessel disease"),
    ]
    for j, (g, nm) in enumerate(gs):
        for r_ in (0, 1):
            draw_tracts(
                R(0.68 + j * 1.58, 5.08 - r_ * 1.35, 1.6, 1.33),
                "left",
                GROUP_Z[g][:, r_],
                DIVERGING,
                -0.8,
                0.8,
                lw=0.38,
            )
        fig.text(
            (0.68 + j * 1.58 + 0.78) / FIG_WIDTH, 6.6 / H, nm, ha="center", va="center", fontsize=7, fontweight="bold"
        )
    for r_, (nm, c) in enumerate((("Free water", FW_COLOR), ("Tissue\nanisotropy", FAT_COLOR))):
        fig.text(
            0.36 / FIG_WIDTH,
            (5.72 - r_ * 1.35) / H,
            nm,
            ha="center",
            va="center",
            fontsize=7,
            fontweight="bold",
            color=c,
        )
    colour_bar(
        fig,
        [2.7 / FIG_WIDTH, 3.55 / H, 2.3 / FIG_WIDTH, 0.08 / H],
        DIVERGING,
        -0.8,
        0.8,
        "Mean z-score relative to healthy controls",
        [-0.8, -0.4, 0, 0.4, 0.8],
        fmt=["−0.8", "−0.4", "0", "+0.4", "+0.8"],
    )
    L("b", 0.05, 3.0)
    group_style = [
        ("#7A7F8A", "o"),
        ("#5B8FD6", "s"),
        ("#143D7A", "D"),
        ("#2BA59B", "^"),
        ("#8E5AA8", "v"),
        ("#C8102E", "P"),
        ("#E58B96", "X"),
    ]
    D = [(*q_, *s_) for q_, s_ in zip(VALUES["fig5b"]["rows"], group_style)]
    ax = R(0.55, 0.42, 2.25, 2.3)
    ax.axhline(50, color="#ccc", lw=0.7, zorder=0)
    ax.axvline(50, color="#ccc", lw=0.7, zorder=0)
    for l, x, x0, x1, y, y0, y1, c, m in D:
        ax.plot([x0, x1], [y, y], color=c, lw=1, alpha=0.45)
        ax.plot([x, x], [y0, y1], color=c, lw=1, alpha=0.45)
        ax.scatter([x], [y], s=38, color=c, marker=m, zorder=4, ec="white", lw=0.6)
    ax.set(xlim=(0, 100), ylim=(0, 100), xticks=[0, 25, 50, 75, 100], yticks=[0, 25, 50, 75, 100])
    ax.set_xlabel("Free water centile", labelpad=2)
    ax.set_ylabel("Tissue anisotropy centile", labelpad=2)
    L("c", 2.95, 3.0)
    Q_ = VALUES["fig5c"]["rows"]
    cs = ["#DADDE3", FW_COLOR, PATTERN_COLOR, FAT_COLOR]
    ax = R(4.02, 0.98, 1.12, 1.74)
    for i, q_ in enumerate(Q_):
        ax.barh([-i] * 4, q_, 0.68, left=np.cumsum([0] + q_[:3]), color=cs, ec="white", lw=0.5)
    ax.set(xlim=(0, 100), ylim=(-6.5, 0.5), yticks=[-i for i in range(7)], yticklabels=[])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Share of group (%)", labelpad=2)
    ax.set_xticks([0, 50, 100])
    for i, d_ in enumerate(D):
        fig.text(
            3.84 / FIG_WIDTH,
            (0.98 + 1.74 * (6.5 - i) / 7) / H,
            d_[0]
            .replace("Mild cognitive impairment", "Mild cognitive\nimpairment")
            .replace("Small vessel disease", "Small vessel\ndisease")
            .replace("Healthy reference", "Healthy\nreference")
            .replace("Alzheimer’s disease", "Alzheimer’s\ndisease"),
            ha="right",
            va="center",
            fontsize=6.8,
            linespacing=0.9,
        )
        fig.add_artist(
            plt.Line2D(
                [3.93 / FIG_WIDTH],
                [(0.98 + 1.74 * (6.5 - i) / 7) / H],
                marker=d_[8],
                ls="",
                color=d_[7],
                ms=5,
                mec="white",
                mew=0.4,
            )
        )
    fig.legend(
        [plt.Rectangle((0, 0), 1, 1, color=c) for c in cs],
        ["Typical", "High free water", "Both", "Low anisotropy"],
        ncol=2,
        loc="center",
        bbox_to_anchor=(4.13 / FIG_WIDTH, 0.4 / H),
        fontsize=6.8,
        handlelength=1,
        handletextpad=0.4,
        columnspacing=0.8,
        frameon=False,
    )
    L("d", 5.28, 3.0)
    ax = R(6.12, 0.42, 0.88, 2.3)
    U = [None if q_ is None else (*q_, "o" if i < 2 else "s", i < 2) for i, q_ in enumerate(VALUES["fig5d"]["rows"])]
    dot_rows(
        ax,
        U,
        {
            u[0]: (
                FW_COLOR if u and u[0] == "Free water" else FAT_COLOR if u and u[0].startswith("Tissue") else "#444A55"
            )
            for u in U
            if u
        },
        (0.5, 1),
        ms=22,
    )
    ax.set_xticks([0.5, 0.75, 1])
    ax.set_xticklabels(["0.5", "0.75", "1"])
    ax.set_xlabel("Area under curve", labelpad=2)
    return fig


def fig6():
    """Fluid or tissue: how the tract patterns of ageing, disease and vascular markers compare."""
    H = 7.75
    fig, R, L = new_figure(H)
    old, young = DECADE_PROFILES["80+"], DECADE_PROFILES["18-29"]
    change = 100 * (old - young) / young
    maps = PATTERN_MAPS
    tests = PATTERN_TESTS[PATTERN_TESTS["ageing_map"] == "80+ vs 18-29"]

    # a fluid against tissue
    L("a", 0.05, 7.5)
    ax = R(0.52, 5.48, 2.3, 1.95)
    x, y = maps["ageing_free_water"], maps["ageing_anisotropy"]
    ax.axhline(0, color="#999", lw=0.6)
    kinds = (
        ("Association", ("AF", "CG", "FX", "IFO", "ILF", "MLF", "SLF", "UF"), "D", "#F2B632", 15),
        ("Commissural", ("CA", "CC"), "^", "#8E5AA8", 21),
        ("Cerebellar", ("ICP", "MCP", "SCP"), "s", "#FFFFFF", 16),
        ("Projection", ("ATR", "CST", "FPT", "OR", "POPT", "ST", "STR", "T"), "o", "#39404E", 16),
    )
    for name, stems, marker, color, size in kinds:
        keep = [t for t in x.index if t.split("_")[0] in stems]
        ax.scatter(x[keep], y[keep], s=size, marker=marker, fc=color, ec=INK, lw=0.5, label=name, zorder=3)
    # named: the three highest and the three lowest tracts on each axis
    names = {
        "MCP": ("MCP", 0, 7, "center"),
        "SCP": ("SCP", 0, 7, "center"),
        "ICP": ("ICP", 0, -8, "center"),
        "FX": ("Fornix", 5, 0, "left"),
        "CC_1": ("Rostrum", 5, 0, "left"),
        "CC_2": ("Genu", 5, 0, "left"),
        "T_OCC": ("Thalamo-\noccipital", 2, 14, "center"),
        "OR": ("Optic radiation", 4, -4, "left"),
        "ST_OCC": ("Striato-\noccipital", 4, -10, "left"),
        "T_POSTC": ("Thalamo-postcentral", 0, 8, "center"),
        "T_PAR": ("Thalamo-parietal", 5, 1, "left"),
    }
    extreme = set().union(*(set(v.nlargest(3).index) | set(v.nsmallest(3).index) for v in (x, y)))
    assert extreme == set(names), extreme
    for t, (name, dx, dy, ha) in names.items():
        ax.annotate(
            name, (x[t], y[t]), (dx, dy), textcoords="offset points", fontsize=6.6, ha=ha, va="center", color="#333"
        )
    ax.legend(
        loc="lower left",
        fontsize=6.6,
        handletextpad=0.1,
        labelspacing=0.2,
        borderaxespad=0.1,
        borderpad=0.1,
        frameon=False,
    )
    row = tests[tests["comparison"].str.startswith("Free water against")].iloc[0]
    ax.text(
        0.98,
        0.03,
        f"ρ = {row.rho:.2f}, P = {row.p_spatial:.2f}".replace("-", "−"),
        transform=ax.transAxes,
        fontsize=7,
        ha="right",
        va="bottom",
    )
    ax.set(xlim=(-2, 49), ylim=(-19, 7.5), xticks=[0, 10, 20, 30, 40], yticks=[-15, -10, -5, 0, 5])
    ax.set_yticklabels(["−15", "−10", "−5", "0", "+5"])
    ax.set_xlabel("Free water, 80+ versus 18–29 (%)", labelpad=2)
    ax.set_ylabel("Tissue anisotropy (%)", labelpad=1)

    # b both changes on one brain
    L("b", 3.02, 7.5)
    corner = np.array([[to_rgb("#DDE0E6"), to_rgb("#F06A9B")], [to_rgb("#2F8FD8"), to_rgb("#2A1257")]])
    grid = np.array([[i / 2, j / 2] for i in range(3) for j in range(3)])
    colors = [
        (1 - f) * (1 - t) * corner[0, 0]
        + (1 - f) * t * corner[0, 1]
        + f * (1 - t) * corner[1, 0]
        + f * t * corner[1, 1]
        for f, t in grid
    ]
    inner = change[:, :, 5:95]
    f_cut = np.quantile(inner[:, 0], [1 / 3, 2 / 3])
    t_cut = np.quantile(-inner[:, 1], [1 / 3, 2 / 3])
    classes = 3.0 * np.digitize(change[:, 0], f_cut) + np.digitize(-change[:, 1], t_cut)
    for v, xx, w in (("left", 2.98, 2.1), ("top", 4.98, 1.32)):
        draw_tracts(R(xx, 5.62, w, 1.85), v, classes, ListedColormap(colors), -0.5, 8.5, lw=0.45, stepped=True)
    ax = R(6.4, 5.58, 0.64, 0.64)
    for (f, t), c in zip(grid, colors):
        ax.add_patch(Rectangle((2 * f, 2 * t), 0.94, 0.94, fc=c, lw=0))
    ax.set(xlim=(0, 3), ylim=(0, 3), xticks=[], yticks=[])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("More free water", fontsize=6.6, labelpad=2)
    ax.set_ylabel("Less anisotropy", fontsize=6.6, labelpad=2)

    # c anisotropy patterns
    L("c", 0.05, 5.0)
    svd = CONTRASTS["SHIVA_ext_vs_min"][:, 1]
    items = [
        ("Ageing", change[:, 1], 18, "%"),
        ("Dementia", CONTRASTS["Dementia_vs_CN"][:, 1], 0.2, "β"),
        ("Small vessel disease", svd, 0.45, "β"),
        ("WMH volume", TRACT_EFFECTS["wmh_anisotropy"], 0.3, "β"),
    ]
    for j, (name, value, lim, unit) in enumerate(items):
        x0 = 0.1 + j * 1.74
        fig.text(
            (x0 + 0.84) / FIG_WIDTH,
            4.97 / H,
            name,
            ha="center",
            va="center",
            fontsize=7.5,
            fontweight="bold",
            color=INK,
        )
        draw_tracts(R(x0, 3.66, 1.66, 1.24), "left", value, DIVERGING, -lim, lim, lw=0.4)
        colour_bar(
            fig,
            [(x0 + 0.42) / FIG_WIDTH, 3.58 / H, 0.84 / FIG_WIDTH, 0.06 / H],
            DIVERGING,
            -lim,
            lim,
            "Change (%)" if unit == "%" else "Standardized effect (β)",
            [-lim, 0, lim],
            fmt=[f"−{lim:g}", "0", f"+{lim:g}"],
        )

    # d ageing against disease
    L("d", 0.05, 2.95)
    for j, (column, name) in enumerate((("dementia", "Dementia"), ("small_vessel_disease", "Small vessel disease"))):
        ax = R(0.55 + j * 1.5, 0.52, 1.08, 2.1)
        x, y = maps["ageing_anisotropy"], maps[column + "_anisotropy"]
        ax.axhline(0, color="#999", lw=0.6)
        ax.axvline(0, color="#999", lw=0.6)
        ax.scatter(x, y, s=13, color=FAT_COLOR, lw=0.3, ec="white")
        row = tests[(tests["comparison"] == name) & (tests["measure"] == "tissue anisotropy")].iloc[0]
        ax.text(0.04, 0.985, f"ρ = {row.rho:.2f}", transform=ax.transAxes, fontsize=7, ha="left", va="top")
        ax.set_title(name, fontsize=7, loc="center", pad=3)
        lo, hi = (-0.25, 0.11) if j == 0 else (-0.33, 0.08)
        ticks = [-0.2, -0.1, 0] if j == 0 else [-0.3, -0.2, -0.1, 0]
        ax.set(xlim=(-19, 6), ylim=(lo, hi), xticks=[-15, -5, 5], yticks=ticks)
        ax.set_yticklabels([f"{t:g}".replace("-", "−") for t in ticks])
        ax.set_xticklabels(["−15", "−5", "+5"])
        ax.set_xlabel("Ageing change (%)", labelpad=2)
        if j == 0:
            ax.set_ylabel("Effect on anisotropy (β)", labelpad=1)

    # e all comparisons
    L("e", 3.28, 2.95)
    ax = R(4.1, 0.52, 1.25, 2.1)
    order = ["Dementia", "MCI", "Focal epilepsy", "WMH volume", "Small vessel disease", "PVS volume"]
    for i, name in enumerate(order):
        for k, (measure, c, mk) in enumerate((("free water", FW_COLOR, "o"), ("tissue anisotropy", FAT_COLOR, "s"))):
            row = tests[(tests["comparison"] == name) & (tests["measure"] == measure)].iloc[0]
            yy = -i + 0.17 - 0.34 * k
            ax.plot([row.ci_low, row.ci_high], [yy, yy], color=c, lw=1.2, zorder=2)
            ax.scatter([row.rho], [yy], s=17, marker=mk, fc=c if row.q_fdr < 0.05 else "white", ec=c, lw=1, zorder=3)
    ax.axvline(0, color="#777", lw=0.8, zorder=1)
    labels = ["Dementia", "MCI", "Epilepsy", "WMH", "Small vessel\ndisease", "PVS"]
    ax.set(yticks=range(0, -6, -1), yticklabels=labels, xlim=(-1, 1), ylim=(-5.6, 0.6), xticks=[-1, 0, 1])
    ax.set_xticklabels(["−1", "0", "1"])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#E8E8E8", lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel("Correlation with ageing (ρ)", labelpad=2)
    handles = [
        plt.Line2D([], [], color=FW_COLOR, marker="o", ms=4, lw=1.2),
        plt.Line2D([], [], color=FAT_COLOR, marker="s", ms=4, lw=1.2),
    ]
    fig.legend(
        handles,
        ["Free water", "Anisotropy"],
        ncol=2,
        loc="center",
        bbox_to_anchor=(4.55 / FIG_WIDTH, 2.76 / H),
        fontsize=6.8,
        handlelength=1.3,
        handletextpad=0.3,
        columnspacing=0.8,
        frameon=False,
    )

    # f speed of change
    L("f", 5.5, 2.95)
    panels = [
        (
            "fw",
            "Free water",
            (0, 10),
            [0, 5, 10],
            [("mni_wm", "All", FW_COLOR, "-"), ("pv", "Periventricular", "#5B9BE6", "--")],
        ),
        (
            "fat",
            "Anisotropy",
            (-6, 1),
            [-6, -3, 0],
            [
                ("mni_wm", "All", "#17675F", "-"),
                ("lobe_frontal", "Frontal", FAT_COLOR, "--"),
                ("lobe_occipital", "Occipital", "#8FD0C8", (0, (1, 1))),
            ],
        ),
    ]
    for r_, (metric, name, yl, ticks, lines) in enumerate(panels):
        ax = R(5.98, 1.66 - r_ * 1.14, 1.05, 0.96)
        ax.axvspan(35, 49, color="#EFEFF2", lw=0)
        for region, label, c, ls in lines:
            median = median_curve(metric, region)
            speed = 1000 * np.gradient(median, AGE_GRID) / median
            keep = (AGE_GRID >= 25) & (AGE_GRID <= 88)
            ax.plot(AGE_GRID[keep], speed[keep], color=c, ls=ls, lw=1.4, label=label)
        ax.axhline(0, color="#999", lw=0.6)
        ax.set(xlim=(25, 88), ylim=yl, xticks=[30, 50, 70], yticks=ticks)
        ax.set_yticklabels([f"{t}".replace("-", "−") for t in ticks])
        ax.set_ylabel(name, fontsize=7, labelpad=1)
        if r_:
            ax.set_xlabel("Age (years)", labelpad=2)
        else:
            ax.set_xticklabels([])
        ax.legend(
            loc="upper left" if r_ == 0 else "lower left",
            fontsize=6.6,
            handlelength=1.5,
            handletextpad=0.3,
            labelspacing=0.15,
            borderaxespad=0.1,
            frameon=False,
        )
    fig.text(6.5 / FIG_WIDTH, 2.76 / H, "Change per decade (%)", fontsize=7, ha="center", va="center")
    return fig


def fig7():
    """White matter hyperintensities and perivascular spaces."""
    H = 8.55
    fig, R, L = new_figure(H)
    # a maps
    L("a", 0.05, 8.33)
    zs = [-8, 6, 20, 34]
    for r_, (k, nm, c) in enumerate((("wmh", "WMH", WMH_COLOR), ("pvs", "PVS", PVS_COLOR))):
        for j, z in enumerate(zs):
            prevalence_slice(R(0.42 + j * 0.79, 7.18 - r_ * 1.03, 0.77, 1.0), PREVALENCE[k], z)
        fig.text(
            0.22 / FIG_WIDTH,
            (7.68 - r_ * 1.03) / H,
            nm,
            ha="center",
            va="center",
            fontsize=8,
            fontweight="bold",
            color=c,
        )
    colour_bar(
        fig,
        [1.05 / FIG_WIDTH, 6.03 / H, 1.9 / FIG_WIDTH, 0.07 / H],
        plt.cm.magma_r,
        0,
        50,
        "People with WMH or PVS at this place (%)",
        [0, 25, 50],
        fmt=["0", "25", "50+"],
    )
    # b age, c group
    L("b", 3.95, 8.33)
    L("c", 5.62, 8.33)
    ab = VOL_AGE
    gb = VOL_GROUP
    gs = [("CN", "Healthy"), ("MCI", "MCI"), ("AD", "AD"), ("SHIVA_Control", "Minimal"), ("SHIVA_cSVD", "Extensive")]
    for r_, (m, nm, c, yl) in enumerate(
        (("wmh", "WMH volume (mL)", WMH_COLOR, (0.3, 100)), ("pvs", "PVS volume (mL)", PVS_COLOR, (0.3, 100)))
    ):
        ax = R(4.5, 7.24 - r_ * 1.12, 1.02, 0.95)
        d = ab[ab.marker == m]
        x = np.array([55, 65, 75, 85])
        ax.fill_between(x, d.p25, d.p75, color=c, alpha=0.2, lw=0)
        ax.plot(x, d.p50, "-o", color=c, ms=3.5, lw=1.4)
        ax.set(yscale="log", ylim=yl, xlim=(52, 88), xticks=x, yticks=[1, 10, 100], yticklabels=["1", "10", "100"])
        ax.minorticks_off()
        ax.set_xticklabels(["50s", "60s", "70s", "80+"] if r_ else [])
        ax.set_ylabel(nm, fontsize=7, labelpad=2)
        if r_:
            ax.set_xlabel("Age", labelpad=1.5)
        ax = R(5.92, 7.24 - r_ * 1.12, 1.06, 0.95)
        d = gb[gb.marker == m].set_index("group")
        for i, (g, _) in enumerate(gs):
            q_ = d.loc[g]
            ax.plot([i, i], [q_.p10, q_.p90], color=c, lw=0.8)
            ax.add_patch(plt.Rectangle((i - 0.28, q_.p25), 0.56, q_.p75 - q_.p25, fc=c, alpha=0.35, lw=0))
            ax.plot([i - 0.28, i + 0.28], [q_.p50] * 2, color=c, lw=1.8)
        ax.axvline(2.5, color="#999", lw=0.6, ls=(0, (3, 2)))
        ax.set(
            yscale="log",
            ylim=(0.3, 100),
            xlim=(-0.6, 4.6),
            xticks=range(5),
            yticks=[1, 10, 100],
            yticklabels=["1", "10", "100"],
        )
        ax.minorticks_off()
        ax.set_xticklabels([n for _, n in gs] if r_ else [], rotation=45, ha="right", rotation_mode="anchor")
        if r_ == 0:
            ax.text(3.5, 115, "SHIVA", fontsize=6.8, ha="center", va="bottom", color="#444")
    # d tract brains
    L("d", 0.05, 5.42)
    cols = [
        ("wmh_free_water", "WMH and free water", WMH_COLOR),
        ("wmh_anisotropy", "WMH and anisotropy", WMH_COLOR),
        ("pvs_free_water", "PVS and free water", PVS_COLOR),
        ("pvs_anisotropy", "PVS and anisotropy", PVS_COLOR),
    ]
    for j, (m, nm, c) in enumerate(cols):
        draw_tracts(R(0.12 + j * 1.74, 3.98, 1.66, 1.24), "left", TRACT_EFFECTS[m], DIVERGING, -0.3, 0.3, lw=0.4)
        draw_tracts(R(0.32 + j * 1.74, 2.72, 1.24, 1.24), "top", TRACT_EFFECTS[m], DIVERGING, -0.3, 0.3, lw=0.4)
        fig.text(
            (0.95 + j * 1.74) / FIG_WIDTH, 5.3 / H, nm, ha="center", va="center", fontsize=7, fontweight="bold", color=c
        )
    colour_bar(
        fig,
        [2.55 / FIG_WIDTH, 2.58 / H, 2.0 / FIG_WIDTH, 0.07 / H],
        DIVERGING,
        -0.3,
        0.3,
        "Standardized effect (β)",
        [-0.3, 0, 0.3],
        fmt=["−0.3", "0", "+0.3"],
    )
    # e binned
    L("e", 0.05, 2.08)
    for j, (y_, nm) in enumerate((("fw", "Free water centile"), ("fat", "Anisotropy centile"))):
        ax = R(0.55 + j * 1.6, 0.42, 1.05, 1.4)
        for m, c, mk_ in (("wmh", WMH_COLOR, "o"), ("pvs", PVS_COLOR, "s")):
            d = BINS[(BINS.marker == m) & (BINS.outcome == y_)]
            sx = d.marker_mean
            ax.errorbar(sx, d.outcome_mean, yerr=d.outcome_se, fmt=mk_, color=c, ms=2.8, elinewidth=0.6, lw=0, mew=0)
            b_ = np.polyfit(sx, d.outcome_mean, 1)
            xx = np.array([sx.min(), sx.max()])
            (
                ax.plot(xx, np.polyval(b_, xx), color=c, lw=1.3)
                if m == "wmh"
                else ax.plot(sx, d.outcome_mean, color=c, lw=0.8, alpha=0.7)
            )
        ax.axhline(0, color="#999", lw=0.6)
        ax.set(ylim=(-30, 30), xlim=(-1.9, 2.2), xticks=[-1, 0, 1, 2], yticks=[-20, 0, 20])
        ax.set_xlabel("Log volume, adjusted", labelpad=1.5)
        ax.set_ylabel(nm + ", adjusted", fontsize=7, labelpad=1)
    fig.legend(
        [
            plt.Line2D([], [], color=WMH_COLOR, marker="o", ms=3.5, lw=1.3),
            plt.Line2D([], [], color=PVS_COLOR, marker="s", ms=3.5, lw=1.3),
        ],
        ["WMH", "PVS"],
        ncol=2,
        loc="center",
        bbox_to_anchor=(1.85 / FIG_WIDTH, 1.95 / H),
        fontsize=6.8,
        handlelength=1.6,
        columnspacing=1,
        frameon=False,
    )
    # f lesion removal
    L("f", 3.4, 2.08)
    C3 = ["#12284C", "#4C7DC0", "#A9C6EA"]
    sk = ["all_white_matter", "wmh_removed", "wmh_and_2mm_removed"]
    for r_, (grp, gn) in enumerate((("six_cohorts", "Six cohorts"), ("shiva", "SHIVA"))):
        ax = R(4.42 + r_ * 1.36, 0.42, 1.24, 1.4)
        y = 0
        tk = []
        tl = []
        for vv, vn in (("wmh", "WMH"), ("pvs", "PVS")):
            for m, mn in (("fw", "free water"), ("fat", "anisotropy")):
                for i, s_ in enumerate(sk):
                    z = NATIVE.loc[grp, vv, s_, m]
                    yy = y - (i - 1) * 0.25
                    ax.plot([z["ci_low"], z["ci_high"]], [yy, yy], color=C3[i], lw=1.2)
                    ax.scatter([z["r"]], [yy], s=13, color=C3[i], marker="osD"[i], zorder=3, lw=0.4, ec="#12284C")
                tk.append(y)
                tl.append(f"{vn}, {mn}")
                y -= 1
        ax.axvline(0, color="#777", lw=0.8, zorder=1)
        ax.set(
            yticks=tk,
            yticklabels=tl if r_ == 0 else [],
            xlim=(-0.65, 0.6),
            ylim=(y + 0.45, 0.55),
            xticks=[-0.5, 0, 0.5],
        )
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#E8E8E8", lw=0.5)
        ax.set_axisbelow(True)
        ax.set_title(gn, fontsize=7, loc="center", pad=3)
        ax.set_xlabel("Partial correlation", labelpad=1.5)
    fig.legend(
        [plt.Line2D([], [], color=C3[i], marker="osD"[i], ms=3.8, lw=1.3, mec="#12284C", mew=0.4) for i in range(3)],
        ["All white matter", "WMH removed", "WMH + 2 mm removed"],
        ncol=3,
        loc="center",
        bbox_to_anchor=(5.25 / FIG_WIDTH, 0.05 / H),
        fontsize=6.6,
        handlelength=1.3,
        handletextpad=0.3,
        columnspacing=0.7,
        frameon=False,
    )
    return fig


FIGURES = {1: fig1, 2: fig2, 3: fig3, 4: fig4, 5: fig5, 6: fig6, 7: fig7}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--figures", type=int, nargs="+", choices=sorted(FIGURES), default=sorted(FIGURES))
    parser.add_argument("--out", type=Path, default=Path(FIG_DIR), help="output folder")
    parser.add_argument("--format", choices=["png", "pdf", "svg"], default="png")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for number in args.figures:
        fig = FIGURES[number]()
        path = args.out / f"Figure_{number}.{args.format}"
        fig.savefig(path)
        plt.close(fig)
        print("saved", path)


if __name__ == "__main__":
    main()
