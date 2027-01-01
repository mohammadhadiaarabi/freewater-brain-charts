"""Shared data loading, style and brain renderers for the seven main figures.

Reads only group-level data:
  data/                      the four aggregate files of the web tool (repository root)
  code/04_figures/inputs/    group tables and values used only by the figures
"""

import base64
import gzip
import json
import sys
import zlib
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.font_manager as font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection, PolyCollection
from scipy import ndimage as ndi
from scipy import stats
from skimage import measure

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common_paths import APP_DIR

DATA = Path(APP_DIR) / "data"
INPUTS = HERE / "inputs"

# ---------------------------------------------------------------- style
FIG_WIDTH = 7.09  # inches (180 mm, full page width)
FW_COLOR, FAT_COLOR, PATTERN_COLOR, SINGLE_SHELL_COLOR = "#143D7A", "#2BA59B", "#8E5AA8", "#E2703A"
WMH_COLOR, PVS_COLOR = "#C8102E", "#5B3E9E"
INK, FRAME_GREY, RED = "#1A1A1A", "#8C8C8C", "#C8102E"
DIVERGING = plt.cm.RdBu_r  # red: higher, blue: lower

_installed = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in ("Arial", "Liberation Sans", "Helvetica") if f in _installed), "DejaVu Sans")
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": [FONT, "DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "axes.titlelocation": "left",
        "legend.fontsize": 7,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.frameon": False,
        "mathtext.fontset": "custom",
        "mathtext.rm": FONT,
        "mathtext.it": FONT + ":italic",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "patch.linewidth": 0.6,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "savefig.dpi": 450,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

# ---------------------------------------------------------------- data


def _read(name):
    """Read a JSON file of the web tool, compressed or not."""
    opener = gzip.open if name.endswith(".gz") else open
    with opener(DATA / name, "rt") as f:
        return json.load(f)


def _array(text, dtype):
    return np.frombuffer(base64.b64decode(text), dtype)


APP = _read("normative_app_data.json")  # fitted charts, offsets, single-shell comparison
VIEWER = _read("brain_viewer_slices.json")  # group maps in MNI152 2-mm space
_mesh = _read("atlas_3d_mesh_72.json.gz")  # atlas streamlines and brain outline
_tract = _read("normative_tractometry_v2.json.gz")  # group tract profiles

MODELS = APP["models"]
AGE_GRID = np.array(APP["age_grid"], float)
TRACT_NAMES = _tract["tract_names"]
DECADE_PROFILES = {k: np.array(v) for k, v in _tract["decade_combat_2"].items()}
GROUP_Z = {k: np.array(v) for k, v in _tract["group_mean_z_4"].items()}
CONTRASTS = {k: np.array(v["beta"]) for k, v in _tract["contrasts"].items()}

with open(INPUTS / "figure_values.json", encoding="utf-8") as _f:
    VALUES = json.load(_f)
SLOPES = pd.read_csv(INPUTS / "fig4a_within_cohort_slopes.csv")
VOL_AGE = pd.read_csv(INPUTS / "fig7b_volumes_by_age.csv")
VOL_GROUP = pd.read_csv(INPUTS / "fig7c_volumes_by_group.csv")
BINS = pd.read_csv(INPUTS / "fig7e_adjusted_bins.csv")
NATIVE = pd.read_csv(INPUTS / "fig7f_native_correlations.csv").set_index(["set", "marker", "mask", "outcome"])
PATTERN_TESTS = pd.read_csv(INPUTS / "pattern_tests.csv")
PATTERN_MAPS = pd.read_csv(INPUTS / "pattern_maps.csv").set_index("tract")
PREVALENCE = np.load(INPUTS / "fig7a_prevalence_maps.npz")
_effects = pd.read_csv(INPUTS / "fig7d_tract_effects.csv")
TRACT_EFFECTS = {}
for _column in _effects.columns[2:]:
    _a = np.full((72, 100), np.nan)
    _a[_effects["tract"].map(TRACT_NAMES.index), _effects["node"]] = _effects[_column]
    TRACT_EFFECTS[_column] = _a

COHORT_NAMES = {
    "mrishare": "MRi-Share",
    "wand": "WAND",
    "mcsa": "MCSA",
    "scan_dti": "SCAN",
    "adni4": "ADNI-4",
    "adni3": "ADNI-3",
    "clariti": "CLARiTI",
    "ds007522_pan": "Precision Aging",
}

MNI_SHAPE = (91, 109, 91)
STREAMLINES = (
    np.cumsum(_array(_mesh["sl_delta_b64"], np.int16).reshape(72, 200, 24, 3).astype(np.int32), axis=2) / _mesh["scale"]
).astype(float)
STREAMLINE_NODE = _array(_mesh["sl_node_b64"], np.uint8).reshape(72, 200, 24).astype(int)
BRAIN_VERTICES = _array(_mesh["brain_v_b64"], np.int16).reshape(-1, 3) / _mesh["scale"]
BRAIN_FACES = _array(_mesh["brain_f_b64"], np.uint16).reshape(-1, 3).astype(int)

# ---------------------------------------------------------------- functions


def decode_volume(b):
    """Decode one compressed 2-mm volume of the web tool."""
    return np.frombuffer(zlib.decompress(base64.b64decode(b)), np.uint8).reshape(MNI_SHAPE)


def group_map(m, k, rng):
    """Group map m, layer k, scaled to rng; NaN outside white matter."""
    u = decode_volume(VIEWER["maps"][m][k]).astype(float)
    x = rng[0] + (u - 1) / 254 * (rng[1] - rng[0])
    x[u == 0] = np.nan
    x[~WM_MASK] = np.nan
    return x


VIEWS = {
    "left": ((0, -1, 0), (0, 0, 1)),
    "right": ((0, 1, 0), (0, 0, 1)),
    "top": ((1, 0, 0), (0, 1, 0)),
    "front": ((-1, 0, 0), (0, 0, 1)),
    "back": ((1, 0, 0), (0, 0, 1)),
    "lq": ((0.42, -0.9, 0), (0.25, 0.12, 0.96)),
    "rq": ((0.42, 0.9, 0), (-0.25, 0.12, 0.96)),
}


def view_axes(v):
    """Right, up and depth axes of a named view."""
    r, u = [np.array(x, float) for x in VIEWS[v]]
    r /= np.linalg.norm(r)
    u = u - r * (u @ r)
    u /= np.linalg.norm(u)
    return (r, u, np.cross(r, u))


def draw_glass_brain(ax, v, col="#8A93A3", a=0.55, p=2.2):
    """Transparent brain outline."""
    r, u, d = view_axes(v)
    P = BRAIN_VERTICES[BRAIN_FACES]
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-09
    f = np.abs(n @ d)
    al = a * (1 - f) ** p
    c = np.zeros((len(P), 4))
    c[:, :3] = mpl.colors.to_rgb(col)
    c[:, 3] = al
    q = np.stack([P @ r, P @ u], -1)
    ax.add_collection(PolyCollection(q, facecolors=c, edgecolors="none", antialiased=False, rasterized=True, zorder=1))


def draw_tracts(
    ax,
    v,
    val,
    cmap,
    vmin,
    vmax,
    sel=None,
    lw=0.55,
    nsl=200,
    hemi=None,
    glassy=True,
    pad=3,
    alpha=1.0,
    grey=None,
    fade=0.35,
    stepped=False,
):
    """val: 72 x 100 array of node values; NaN is not drawn. stepped: no averaging between nodes (for classes)"""
    r, u, d = view_axes(v)
    sel = range(72) if sel is None else sel
    S = []
    V = []
    for t in sel:
        s = STREAMLINES[t, :nsl]
        vv = val[t][np.clip(STREAMLINE_NODE[t, :nsl], 0, 99)]
        S.append(np.stack([s[:, :-1], s[:, 1:]], 2).reshape(-1, 2, 3))
        V.append((vv[:, :-1] if stepped else (vv[:, :-1] + vv[:, 1:]) / 2).ravel())
    S = np.concatenate(S)
    V = np.concatenate(V)
    k = np.isfinite(V)
    if hemi:
        k &= S[:, :, 0].mean(1) * hemi > -6
    L = np.linalg.norm(S[:, 1] - S[:, 0], axis=1)
    k &= (L > 0) & (L < 25)
    S = S[k]
    V = V[k]
    T = (S[:, 1] - S[:, 0]) / L[k][:, None]
    dep = S.mean(1) @ d
    o = np.argsort(dep)
    S = S[o]
    V = V[o]
    T = T[o]
    dep = dep[o]
    c = cmap(np.clip((V - vmin) / (vmax - vmin), 0, 1))
    Ld = 0.35 * r + 0.55 * u + 0.75 * d
    Ld /= np.linalg.norm(Ld)
    tl = T @ Ld
    dif = np.sqrt(np.clip(1 - tl**2, 0, 1))
    h = Ld + d
    h /= np.linalg.norm(h)
    sp = np.sqrt(np.clip(1 - (T @ h) ** 2, 0, 1)) ** 40
    z = (dep - dep.min()) / (np.ptp(dep) + 1e-09)
    sh = (0.5 + 0.5 * dif) * (1 - fade + fade * z)
    c[:, :3] = np.clip(c[:, :3] * sh[:, None] + 0.16 * sp[:, None] * z[:, None], 0, 1)
    c[:, 3] = alpha
    if glassy:
        draw_glass_brain(ax, v)
    q = np.stack([S @ r, S @ u], -1)
    ax.add_collection(LineCollection(q, colors=c, linewidths=lw, capstyle="round", rasterized=True, zorder=2))
    P = np.stack([BRAIN_VERTICES @ r, BRAIN_VERTICES @ u], -1)
    ax.set_xlim(P[:, 0].min() - pad, P[:, 0].max() + pad)
    ax.set_ylim(P[:, 1].min() - pad, P[:, 1].max() + pad)
    ax.set_aspect("equal")
    ax.axis("off")


def _t1_axial_grid(z):
    """Exact 0.5 mm MNI axial grid (y=+90..-126 mm, x=-90..+90 mm) and 1 mm MNI152 T1 underlay."""
    key = f"t1_z{int(round(z))}"
    if key not in T1_SLICES:
        raise KeyError(f"MNI152 T1 slice z={z} mm not found in mni152_t1_slices.npz")
    raw = T1_SLICES[key].astype(float)
    mask = T1_SLICES[f"mask_z{int(round(z))}"] > 0
    # Nearest-neighbour fill outside brain mask before resampling to avoid a dark interpolation rim.
    _, idx = ndi.distance_transform_edt(~mask, return_indices=True)
    filled = raw[tuple(idx)]
    xs = np.linspace(-90.0, 90.0, 361)
    ys = np.linspace(90.0, -126.0, 433)
    X, Y = np.meshgrid(xs, ys)
    i1, j1 = (90.0 - X, 126.0 + Y)
    t1 = ndi.map_coordinates(filled, [i1, j1], order=1, mode="nearest")
    hh = ndi.map_coordinates(mask.astype(float), [i1, j1], order=1, mode="constant", cval=0.0) > 0.5
    # Radiological grayscale mapped to [0.20, 0.88] so dark ventricles and light WM stay crisp under overlays.
    norm = np.clip((t1 - 55.0) / (240.0 - 55.0), 0.0, 1.0)
    bg = 0.20 + 0.68 * norm
    return (X, Y, bg, hh)


def _t1_sagittal_grid(x):
    """Exact 0.5 mm MNI sagittal grid (z=+108..-72 mm, y=-126..+90 mm) and 1 mm MNI152 T1 underlay."""
    key = f"t1_x{int(round(x))}"
    if key not in T1_SLICES:
        raise KeyError(f"MNI152 T1 slice x={x} mm not found in mni152_t1_slices.npz")
    raw = T1_SLICES[key].astype(float)
    mask = T1_SLICES[f"mask_x{int(round(x))}"] > 0
    _, idx = ndi.distance_transform_edt(~mask, return_indices=True)
    filled = raw[tuple(idx)]
    ys = np.linspace(-126.0, 90.0, 433)
    zs = np.linspace(108.0, -72.0, 361)
    Y, Z = np.meshgrid(ys, zs)
    j1, k1 = (126.0 + Y, 72.0 + Z)
    t1 = ndi.map_coordinates(filled, [j1, k1], order=1, mode="nearest")
    hh = ndi.map_coordinates(mask.astype(float), [j1, k1], order=1, mode="constant", cval=0.0) > 0.5
    norm = np.clip((t1 - 55.0) / (240.0 - 55.0), 0.0, 1.0)
    bg = 0.20 + 0.68 * norm
    return (Y, Z, bg, hh)


def map_slice(ax, V, z=None, x=None, y=None, cmap=None, vmin=0, vmax=1, mm=True, bgmax=230, bg="fa"):
    """MNI mm slice, left hemisphere on the left"""
    if bg == "t1" and (z is not None or x is not None):
        if z is not None:
            k = 36 + int(round(z / 2))
            X, Y, G, hh = _t1_axial_grid(z)
            sl = V[:, :, k].astype(float)
            c0, c1 = ((90.0 - X) / 2.0, (126.0 + Y) / 2.0)
        else:
            k = 45 - int(round(x / 2))
            Y, Z, G, hh = _t1_sagittal_grid(x)
            sl = V[k, :, :].astype(float)
            c0, c1 = ((126.0 + Y) / 2.0, (72.0 + Z) / 2.0)
        ax.imshow(np.ma.masked_where(~hh, G), cmap="gray", vmin=0, vmax=1, interpolation="bilinear")
        w = np.isfinite(sl).astype(float)
        num = ndi.gaussian_filter(np.nan_to_num(sl), 0.45)
        den = ndi.gaussian_filter(w, 0.45)
        sm = np.where(den > 0.05, num / np.maximum(den, 1e-06), 0.0)
        mk = ndi.map_coordinates(w, [c0, c1], order=1, mode="constant", cval=0.0) > 0.5
        val = ndi.map_coordinates(sm, [c0, c1], order=1, mode="nearest")
        ax.imshow(np.ma.masked_where(~(mk & hh), val), cmap=cmap, vmin=vmin, vmax=vmax, interpolation="bilinear")
        yy, xx = np.where(hh)
        ax.set_xlim(xx.min() - 6, xx.max() + 6)
        ax.set_ylim(yy.max() + 6, yy.min() - 6)
        ax.axis("off")
        return
    if z is not None:
        k = 36 + int(round(z / 2))
        a, g = (V[:, :, k], TEMPLATE[:, :, k])
        f = lambda q: np.flipud(q[::-1].T)
    elif x is not None:
        k = 45 - int(round(x / 2))
        a, g = (V[k], TEMPLATE[k])
        f = lambda q: np.flipud(q.T)
    else:
        k = 63 + int(round(y / 2))
        a, g = (V[:, k], TEMPLATE[:, k])
        f = lambda q: np.flipud(q[::-1].T)
    a, g = (f(a), f(g).astype(float))
    h = ndi.binary_fill_holes(g > 12)
    h = ndi.binary_opening(h)
    m = np.ma.masked_invalid(a)
    G = np.where(h, 0.93 - 0.62 * np.clip(g / bgmax, 0, 1), np.nan)
    up = lambda q, o: ndi.zoom(q, 4, order=o)
    hh = up(h.astype(float), 1) > 0.5
    gg = up(np.nan_to_num(np.where(h, G, 0.93)), 1)
    ax.imshow(np.ma.masked_where(~hh, gg), cmap="gray", vmin=0, vmax=1, interpolation="bilinear")
    mk = ndi.zoom((~m.mask * np.ones(a.shape)).astype(float), 4, order=1) > 0.5
    fil = np.nan_to_num(a)
    w = np.isfinite(a).astype(float)
    num = ndi.gaussian_filter(fil, 0.45)
    den = ndi.gaussian_filter(w, 0.45)
    sm = np.where(den > 0.05, num / np.maximum(den, 1e-06), 0)
    ax.imshow(
        np.ma.masked_where(~mk, ndi.zoom(sm, 4, order=1)), cmap=cmap, vmin=vmin, vmax=vmax, interpolation="bilinear"
    )
    yy, xx = np.where(hh)
    ax.set_xlim(xx.min() - 6, xx.max() + 6)
    ax.set_ylim(yy.max() + 6, yy.min() - 6)
    ax.axis("off")


def sample_on_surface(V, s=1.0):
    """Smoothed values of volume V at the white matter surface vertices."""
    w = np.isfinite(V).astype(float)
    n = ndi.gaussian_filter(np.nan_to_num(V), s)
    d = ndi.gaussian_filter(w, s)
    x = np.where(d > 0.02, n / np.maximum(d, 1e-06), np.nan)
    return ndi.map_coordinates(np.nan_to_num(x, nan=np.nanmedian(V)), SURFACE_VERTICES.T, order=1)


def nearest_label(L):
    """Label of the nearest labelled voxel for each surface vertex."""
    i = ndi.distance_transform_edt(~((L > 0) & WM_MASK), return_distances=False, return_indices=True)
    return L[tuple(i)][tuple(SURFACE_VOXEL.T)]


def draw_surface(ax, v, col, glassy=True, hemi=None, pad=3, vn=None):
    """col: per-vertex RGB (n x 3)"""
    r, u, d = view_axes(v)
    F = SURFACE_FACES
    if hemi:
        F = F[SURFACE_MM[F][:, :, 0].mean(1) * hemi > -1]
    P = SURFACE_MM[F]
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-09
    Nv = np.zeros_like(SURFACE_MM)
    np.add.at(Nv, F.ravel(), np.repeat(n, 3, 0))
    Nv /= np.linalg.norm(Nv, axis=1, keepdims=True) + 1e-09
    ns = Nv[F].mean(1)
    ns /= np.linalg.norm(ns, axis=1, keepdims=True) + 1e-09
    sg = np.sign(ns @ d)
    ns = ns * sg[:, None]
    Ld = 0.35 * r + 0.6 * u + 0.75 * d
    Ld /= np.linalg.norm(Ld)
    h = Ld + d
    h /= np.linalg.norm(h)
    dif = np.clip(ns @ Ld, 0, 1)
    sp = np.clip(ns @ h, 0, 1) ** 25
    dep = P.mean(1) @ d
    o = np.argsort(dep)
    z = (dep - dep.min()) / np.ptp(dep)
    c = col[F].mean(1)
    c = np.clip(c * ((0.45 + 0.62 * dif) * (0.72 + 0.28 * z))[:, None] + 0.1 * sp[:, None], 0, 1)
    if glassy:
        draw_glass_brain(ax, v)
    q = np.stack([P @ r, P @ u], -1)[o]
    ax.add_collection(PolyCollection(q, facecolors=c[o], edgecolors=c[o], linewidths=0.15, rasterized=True, zorder=2))
    Q = np.stack([BRAIN_VERTICES @ r, BRAIN_VERTICES @ u], -1)
    ax.set_xlim(Q[:, 0].min() - pad, Q[:, 0].max() + pad)
    ax.set_ylim(Q[:, 1].min() - pad, Q[:, 1].max() + pad)
    ax.set_aspect("equal")
    ax.axis("off")


def sex_average(metric, region):
    """Fitted centile curves averaged over women and men."""
    grid = MODELS[metric][region]
    return (np.array(grid["grid_m"]) + np.array(grid["grid_f"])) / 2


def panel_letter(ax, s, dx=-0.0, dy=0, fig=None, xy=None):
    """Bold lower-case panel letter."""
    f = ax.figure if ax is not None else fig
    if xy is None:
        p = ax.get_position()
        xy = (p.x0 + dx, p.y1 + dy)
    f.text(*xy, s, fontsize=10, fontweight="bold", ha="left", va="bottom")


def colour_bar(fig, rect, cmap, lo, hi, lab, ticks=None, orient="horizontal", fmt=None):
    """Colour bar with a label."""
    c = fig.add_axes(rect)
    cb = fig.colorbar(mpl.cm.ScalarMappable(mpl.colors.Normalize(lo, hi), cmap), cax=c, orientation=orient, ticks=ticks)
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=6.8)
    if fmt:
        (cb.ax.set_xticklabels if orient == "horizontal" else cb.ax.set_yticklabels)(fmt)
    cb.set_label(lab, fontsize=7, labelpad=2)
    return cb


def new_figure(H):
    """New figure of height H in inches; returns figure, axes maker and letter maker (both in inches)."""
    fig = plt.figure(figsize=(FIG_WIDTH, H))
    return (
        fig,
        lambda x, y, w, h: fig.add_axes([x / FIG_WIDTH, y / H, w / FIG_WIDTH, h / H]),
        lambda l, x, y: panel_letter(None, l, fig=fig, xy=(x / FIG_WIDTH, y / H)),
    )


def dot_rows(ax, items, c, xl, gap=None, labels=True, ms=20):
    """items: (label, est, lo, hi, marker, filled) or None"""
    y = 0
    tk = []
    tl = []
    for it in items:
        if it is None:
            y -= 0.6
            continue
        l, e, lo, hi, m, f = it
        cc = c if isinstance(c, str) else c[l]
        if lo is not None:
            ax.plot([lo, hi], [y, y], color=cc, lw=1.3, solid_capstyle="butt", zorder=2)
        ax.scatter([e], [y], s=ms * (1.6 if m == "D" else 1), marker=m, fc=cc if f else "white", ec=cc, lw=1, zorder=3)
        tk.append(y)
        tl.append(l)
        y -= 1
    ax.set(yticks=tk, yticklabels=tl if labels else [], xlim=xl, ylim=(y + 0.35, 0.65))
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#E8E8E8", lw=0.5)
    ax.set_axisbelow(True)
    return tk


def prevalence_slice(ax, V, z, vmax=0.5, th=0.04, cmap=plt.cm.magma_r):
    """Axial slice of a prevalence map at height z in mm on the 1 mm MNI152 T1 template."""
    k = 36 + int(round(z / 2))
    X, Y, G, hh = _t1_axial_grid(z)
    ax.imshow(np.ma.masked_where(~hh, G), cmap="gray", vmin=0, vmax=1, interpolation="bilinear")
    i2, j2 = ((90.0 - X) / 2.0, (126.0 + Y) / 2.0)
    b_ = ndi.map_coordinates(V[:, :, k].astype(float), [i2, j2], order=1, mode="constant", cval=0.0)
    ax.imshow(np.ma.masked_where((b_ < th) | ~hh, b_), cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
    yy, xx = np.where(hh)
    ax.set_xlim(xx.min() - 6, xx.max() + 6)
    ax.set_ylim(yy.max() + 6, yy.min() - 6)
    ax.axis("off")


def random_effects(k):
    """Pool within-cohort slopes: DerSimonian-Laird weights with Hartung-Knapp 95% interval and 95% prediction interval."""
    T_ = SLOPES[SLOPES.metric == k].to_dict("records")
    y = np.array([t_["slope_per_decade"] for t_ in T_])
    ci = np.array([[t_["ci_low"], t_["ci_high"]] for t_ in T_])
    se = (ci[:, 1] - ci[:, 0]) / 3.92
    w = 1 / se**2
    m = (w * y).sum() / w.sum()
    Q = (w * (y - m) ** 2).sum()
    n = len(y)
    t2 = max(0, (Q - n + 1) / (w.sum() - (w**2).sum() / w.sum()))
    w = 1 / (se**2 + t2)
    m = (w * y).sum() / w.sum()
    s = np.sqrt((w * (y - m) ** 2).sum() / (n - 1) / w.sum())
    t = stats.t.ppf(0.975, n - 1)
    pi = stats.t.ppf(0.975, n - 2) * np.sqrt(t2 + 1 / w.sum())
    return (T_, y, ci, m, (m - t * s, m + t * s), 2 * stats.t.sf(abs(m / s), n - 1), (m - pi, m + pi))


def draw_direction_tracts(ax, v, lw=0.45, sel=None, nsl=200, pad=3):
    """Atlas streamlines coloured by direction."""
    r, u, d = view_axes(v)
    s = STREAMLINES[list(range(72)) if sel is None else sel][:, :nsl].reshape(-1, 24, 3)
    S = np.stack([s[:, :-1], s[:, 1:]], 2).reshape(-1, 2, 3)
    D_ = S[:, 1] - S[:, 0]
    L = np.linalg.norm(D_, axis=1)
    k = (L > 0) & (L < 25)
    S = S[k]
    Tn = D_[k] / L[k][:, None]
    dep = S.mean(1) @ d
    o = np.argsort(dep)
    S, Tn, dep = (S[o], Tn[o], dep[o])
    c = np.abs(Tn) * np.array([0.95, 0.8, 1.0]) + np.array([0, 0.04, 0.08])
    c = 0.86 * c + 0.05
    z = (dep - dep.min()) / np.ptp(dep)
    c = np.clip(c * (0.62 + 0.38 * z)[:, None] + 0.06, 0, 1)
    draw_glass_brain(ax, v)
    ax.add_collection(
        LineCollection(
            np.stack([S @ r, S @ u], -1), colors=c, linewidths=lw, capstyle="round", rasterized=True, zorder=2
        )
    )
    P = np.stack([BRAIN_VERTICES @ r, BRAIN_VERTICES @ u], -1)
    ax.set_xlim(P[:, 0].min() - pad, P[:, 0].max() + pad)
    ax.set_ylim(P[:, 1].min() - pad, P[:, 1].max() + pad)
    ax.set_aspect("equal")
    ax.axis("off")


# ---------------------------------------------------------------- white matter surface
WM_MASK = decode_volume(VIEWER["wm_mask_u8_b64"]) > 0
TEMPLATE = decode_volume(VIEWER["bg_fa_u8_b64"])
T1_SLICES = np.load(INPUTS / "mni152_t1_slices.npz")
LOBES = decode_volume(VIEWER["lobe_u8_b64"])
SURFACE_VERTICES, SURFACE_FACES, _, _ = measure.marching_cubes(
    ndi.gaussian_filter(np.pad(WM_MASK, 2).astype(float), 0.8), 0.42, step_size=1
)
SURFACE_VERTICES -= 2
SURFACE_MM = np.stack(
    [(45 - SURFACE_VERTICES[:, 0]) * 2, (SURFACE_VERTICES[:, 1] - 63) * 2, (SURFACE_VERTICES[:, 2] - 36) * 2], -1
)
SURFACE_VOXEL = np.clip(np.round(SURFACE_VERTICES).astype(int), 0, np.array(MNI_SHAPE) - 1)
