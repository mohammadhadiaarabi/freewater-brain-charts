#!/usr/bin/env python3
"""FreeWater Brain Charts v0.6 — Full Empirical-Bayes ComBat-GAM Harmonization (Location + Scale)
Applies zero-leakage CN-anchored Empirical-Bayes ComBat-GAM (Johnson 2007; Fortin 2018; Pomponio 2020)
across:
  1. All 61 ROI targets (Global WM, PV/Distal, 6 Lobes, 4 Arterial Territories, 48 JHU tracts) for FW & FA_t.
  2. All 49,311 MNI152 2 mm WM voxels (Voxelwise ComBat-GAM for FW & FA_t) -> rebuilding all 3D CN age-band
     maps, all 6 clinical group 3D maps, zero-NaN Age/Sex-adjusted Normative Z & Centile 3D maps, and vTRM-FW.
  3. Single-Shell (Pasternak/Beltrami) vs Multi-Shell (Hoy) & Uncorrected DTI lifespan divergence (N=3,297 CN),
     for paired single-shell vs. multi-shell lifespan comparison.
  4. Full Before-vs-After ComBat-GAM QA diagnostics (Site Location R²/F, Site Variance Levene F & SD ratio,
     Voxelwise median Site R², CN calibration, and SHIVA external validation).

Strictly ZERO patient leakage: biological GAM splines + site location/scale EB parameters are fitted ONLY
on cognitively normal (CN) reference scans (plus control-anchored healthy controls for SHIVA_Control and
IDEAS_HC); clinical patients NEVER enter parameter estimation.
"""
import base64
import glob
import json
import os
import time
import zlib
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import norm as scipy_norm
from sklearn.linear_model import QuantileRegressor
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import SplineTransformer

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normative_helpers import (
    ROOT, OUT_DIR, APP_DIR, ATLAS_NPZ, ATLAS_META, QUANTILES, AGE_GRID, COHORT_TE_DEFAULT,
    poly_design, fit_qr_curves, score_centiles_from_grid, fit_gamlss_comparator, partial_corr, compute_milestones,
)

SCORED_P = f"{OUT_DIR}/master_mni2mm_scored_PRIVATE.csv"
CN_SS_P  = f"{OUT_DIR}/cn_ss_vs_ms_lifespan_PRIVATE.csv"
MNI_DIR  = f"{ROOT}/mni2mm"
APP_P    = f"{APP_DIR}/normative_app_data.json"
VIEW_P   = f"{APP_DIR}/brain_viewer_slices.json"

CORE_ANCHORS = ("mrishare", "mcsa", "adni4", "adni3")

FULL_SHELLS_MAP = {
    "mrishare":       "0 / 300 / 1000 / 2000",
    "shiva_ext":      "0 / 300 / 1000 / 2000",
    "adni4":          "0 / 500 / 1000 / 2000",
    "adni3":          "0 / 500 / 1000 / 2000",
    "mcsa":           "0 / 500 / 1000 / 2000",
    "scan_dti":       "0 / 500 / 1000 / 2000",
    "clariti":        "0 / 500 / 1000 / 2000",
    "ds007522_pan":   "0 / 500 / 1000 / 2000",
    "ppmi":           "0 / 1000 (3-shell subset 0/700/1000/2000)",
    "wand":           "0 / 200 / 500 / 1200 / 2400 / 4000 / 6000",
    "ds007401_ideas": "0 / 300 / 700 / 1000 / 2000",
    "ds004910":       "0 / 250 / 500 / 1000 / 2000",
    "ds001226":       "0 / 700 / 1200 / 2800",
    "ds002080":       "0 / 700 / 1200 / 2800",
    "ds004605":       "0 / 500 / 1000 / 2000",
    "ds005123":       "0 / 500 / 1000 / 2500",
    "ds005341":       "0 / 300 / 1000 / 2000",
    "ds008695_ext":   "0 / 200 / 300 / 400 / 500 / 600 / 700 / 800 / 900 / 1000",
    "ds008825":       "0 / 300 / 1000 / 2000",
    "ds008919":       "0 / 500 / 1000 / 2000",
    "mgh_cdmd":       "0 / 500 / 1000 / 2000",
}


# ==============================================================================
# VECTORIZED ZERO-LEAKAGE EMPIRICAL-BAYES COMBAT-GAM (Pomponio 2020 / Fortin 2018)
# ==============================================================================
def _eb_solve_site(Z_site, valid_mask, n_iter=30, tol=1e-5, scale_clip=(0.55, 1.85)):
    """Vectorized Johnson (2007) / Fortin (2018) Empirical-Bayes location + scale solver
    for one site matrix Z_site of shape (n_s, G) with boolean finite mask valid_mask (n_s, G).
    Handles missing voxels cleanly and applies Empirical-Bayes shrinkage across all G features!
    """
    n_g = valid_mask.sum(axis=0).astype(np.float64)  # (G,)
    ok_g = n_g >= 5
    G = Z_site.shape[1]
    Z_clean = np.where(valid_mask, Z_site, 0.0)
    gamma_hat = np.where(ok_g, Z_clean.sum(axis=0) / np.maximum(n_g, 1.0), 0.0)
    diff = np.where(valid_mask, Z_site - gamma_hat[None, :], 0.0)
    delta2_hat = np.where(ok_g, (diff ** 2).sum(axis=0) / np.maximum(n_g - 1.0, 1.0), 1.0)
    delta2_hat = np.clip(delta2_hat, 0.05, 10.0)

    # Empirical-Bayes hyperparameters across all valid features g
    gh_v = gamma_hat[ok_g]
    dh_v = delta2_hat[ok_g]
    if len(gh_v) < 3:
        return gamma_hat, np.clip(delta2_hat, scale_clip[0]**2, scale_clip[1]**2)

    gamma_bar = float(np.mean(gh_v))
    tau2 = float(max(np.var(gh_v, ddof=1), 1e-4))
    V = float(np.mean(dh_v))
    S2 = float(max(np.var(dh_v, ddof=1), 1e-4))
    lam = (V ** 2 + 2.0 * S2) / S2
    theta = (V ** 3 + V * S2) / S2

    # Iterative fixed-point EB update (Johnson 2007)
    g_old = gamma_hat.copy()
    d2_old = delta2_hat.copy()
    for _ in range(n_iter):
        g_new = (n_g * tau2 * gamma_hat + d2_old * gamma_bar) / np.maximum(n_g * tau2 + d2_old, 1e-8)
        ss = (np.where(valid_mask, Z_site - g_new[None, :], 0.0) ** 2).sum(axis=0)
        d2_new = (theta + 0.5 * ss) / np.maximum(0.5 * n_g + lam - 1.0, 1e-3)
        d2_new = np.clip(d2_new, scale_clip[0] ** 2, scale_clip[1] ** 2)
        chg = max(float(np.max(np.abs(g_new[ok_g] - g_old[ok_g]))),
                  float(np.max(np.abs(d2_new[ok_g] - d2_old[ok_g]))))
        g_old, d2_old = g_new, d2_new
        if chg < tol:
            break

    g_star = np.where(ok_g, g_old, gamma_bar)
    d2_star = np.where(ok_g, d2_old, np.clip(V, scale_clip[0] ** 2, scale_clip[1] ** 2))
    return g_star.astype(np.float64), d2_star.astype(np.float64)


def fit_apply_combat_gam(
    Y, ages, sex_arr, cohorts, te_vals, cn_fit_mask,
    ctrl_anchor_masks=None, clip_bounds=(0.0, 1.0), scale_clip=(0.55, 1.85),
):
    """Fit zero-leakage CN-anchored Empirical-Bayes ComBat-GAM (location + scale) on Y (N, G)
    and apply cleanly to ALL N rows (CN + Clinical + External).
    Returns: (Y_harm [N, G], params_dict).
    """
    Y = np.asarray(Y, dtype=np.float64)
    N, G = Y.shape
    ages = np.asarray(ages, dtype=np.float64)
    sex_m = (np.asarray(sex_arr) == "M").astype(np.float64)
    cohorts = np.asarray(cohorts, dtype=object)
    te_vals = np.asarray(te_vals, dtype=np.float64)
    cn_fit_mask = np.asarray(cn_fit_mask, dtype=bool)
    ctrl_anchor_masks = ctrl_anchor_masks or {}

    # 1. Identify CN cohorts with >= 8 scans
    cn_idx = np.flatnonzero(cn_fit_mask & np.isfinite(ages))
    cn_cohs = cohorts[cn_idx]
    u_cohs, u_cnts = np.unique(cn_cohs, return_counts=True)
    valid_cohs = sorted([str(c) for c, n in zip(u_cohs, u_cnts) if n >= 8])

    # Build smooth biological GAM spline on CN age range
    age_min, age_max = float(np.nanmin(ages[cn_idx])), float(np.nanmax(ages[cn_idx]))
    sp = SplineTransformer(n_knots=5, degree=3, include_bias=False)
    sp.fit(ages[cn_idx].reshape(-1, 1))

    ages_clip_all = np.clip(np.where(np.isfinite(ages), ages, 50.0), age_min, age_max)
    X_bio_all = np.column_stack([np.ones(N), sp.transform(ages_clip_all.reshape(-1, 1)), sex_m])
    n_bio = X_bio_all.shape[1]

    # Fit biological GAM + site indicators on CN (handles per-feature NaNs via vectorized projection)
    X_bio_cn = X_bio_all[cn_idx]
    C_cn = np.column_stack([(cn_cohs == c).astype(np.float64) for c in valid_cohs])
    X_full = np.column_stack([X_bio_cn, C_cn])
    P_reg = np.zeros((X_full.shape[1], X_full.shape[1]))
    P_reg[1:n_bio, 1:n_bio] = 0.05 * np.eye(n_bio - 1)
    P_reg[n_bio:, n_bio:] = 1.0 * np.eye(len(valid_cohs))

    Y_cn = Y[cn_idx]
    # Fast vectorized solve if complete, or column-wise mask fill with CN median for boundary voxels
    fin_cn = np.isfinite(Y_cn)
    col_med = np.nanmedian(Y_cn, axis=0)
    col_med = np.where(np.isfinite(col_med), col_med, 0.0)
    Y_cn_fill = np.where(fin_cn, Y_cn, col_med[None, :])

    XtX_inv_Xt = np.linalg.solve(X_full.T @ X_full + P_reg, X_full.T)  # (p, N_cn)
    Beta = XtX_inv_Xt @ Y_cn_fill  # (p, G)

    # Center site fixed effects around core Siemens TE=75ms anchor cohorts so biological intercept is anchored there!
    anchor_pos = [j for j, c in enumerate(valid_cohs) if c in CORE_ANCHORS]
    if anchor_pos:
        anchor_shift = np.mean(Beta[n_bio + np.array(anchor_pos), :], axis=0)  # (G,)
    else:
        anchor_shift = np.mean(Beta[n_bio:, :], axis=0)
    Beta_bio = Beta[:n_bio, :].copy()
    Beta_bio[0, :] += anchor_shift

    # Biological GAM predictions for ALL N scans
    Y_bio_all = X_bio_all @ Beta_bio  # (N, G)
    # Pooled within-site residual SD sigma_g strictly on CN (removing both bio & raw site mean)
    Resid_cn = Y_cn - (X_full @ Beta)
    sigma_g = np.sqrt(np.nanvar(Resid_cn, axis=0, ddof=1))
    sigma_g = np.where(np.isfinite(sigma_g) & (sigma_g > 1e-5), sigma_g, 1e-4)

    # Standardized residuals relative to biological GAM (still contains site location + scale!)
    Z_all = (Y - Y_bio_all) / sigma_g[None, :]  # (N, G)

    # 2. Empirical-Bayes site location (gamma*) and scale (delta*2) for every CN-bearing site
    site_gamma = {}
    site_delta2 = {}
    for c in valid_cohs:
        idx_s = np.flatnonzero(cn_fit_mask & (cohorts == c) & np.isfinite(ages))
        Z_s = Z_all[idx_s]
        g_s, d2_s = _eb_solve_site(Z_s, np.isfinite(Z_s), scale_clip=scale_clip)
        site_gamma[c] = g_s
        site_delta2[c] = d2_s

    # Anchor scale to mean scale of core Siemens anchor cohorts so pooled CN variance matches core multi-shell reference
    anc_cohs = [c for c in CORE_ANCHORS if c in site_delta2]
    if anc_cohs:
        anc_g = np.mean([site_gamma[c] for c in anc_cohs], axis=0)
        anc_d2 = np.mean([site_delta2[c] for c in anc_cohs], axis=0)
    else:
        anc_g = np.zeros(G)
        anc_d2 = np.ones(G)

    for c in list(site_gamma.keys()):
        site_gamma[c] = site_gamma[c] - anc_g
        site_delta2[c] = np.clip(site_delta2[c] / np.maximum(anc_d2, 0.1), scale_clip[0] ** 2, scale_clip[1] ** 2)

    # 3. Control-anchored EB ComBat-GAM for external/secondary healthy control cohorts (e.g., SHIVA_Control, IDEAS_HC)
    for c_ext, m_hc in ctrl_anchor_masks.items():
        idx_hc = np.flatnonzero(np.asarray(m_hc, dtype=bool) & np.isfinite(ages))
        if len(idx_hc) >= 8:
            Z_hc = Z_all[idx_hc]
            g_s, d2_s = _eb_solve_site(Z_hc, np.isfinite(Z_hc), scale_clip=scale_clip)
            site_gamma[c_ext] = g_s - anc_g
            site_delta2[c_ext] = np.clip(d2_s / np.maximum(anc_d2, 0.1), scale_clip[0] ** 2, scale_clip[1] ** 2)

    # 4. Fit continuous TE regression on EB site parameters (for cohorts without >=8 CN, e.g., PPMI)
    te_x, w_c, G_mat, logD_mat = [], [], [], []
    for c in valid_cohs:
        idx_s = np.flatnonzero(cn_fit_mask & (cohorts == c))
        te_med = float(np.nanmedian(te_vals[idx_s]))
        te_x.append(te_med - 75.0)
        w_c.append(np.sqrt(len(idx_s)))
        G_mat.append(site_gamma[c])
        logD_mat.append(np.log(site_delta2[c]))
    te_x = np.array(te_x)
    w_c = np.array(w_c)
    G_mat = np.array(G_mat)        # (n_sites, G)
    logD_mat = np.array(logD_mat)  # (n_sites, G)
    if np.std(te_x) > 1.0:
        W_sqrt = w_c[:, None]
        A_te = np.column_stack([np.ones_like(te_x), te_x])
        te_gamma_beta = np.linalg.lstsq(W_sqrt * A_te, W_sqrt * G_mat, rcond=None)[0]     # (2, G)
        te_logd_beta  = np.linalg.lstsq(W_sqrt * A_te, W_sqrt * logD_mat, rcond=None)[0]  # (2, G)
    else:
        te_gamma_beta = np.zeros((2, G))
        te_logd_beta  = np.zeros((2, G))

    # 5. Apply ComBat-GAM transformation to EVERY scan (CN + Clinical + External)
    Y_harm = np.full_like(Y, np.nan)
    for c in np.unique(cohorts):
        idx_c = np.flatnonzero(cohorts == c)
        if c in site_gamma:
            g_c = site_gamma[c][None, :]
            sd_c = np.sqrt(site_delta2[c])[None, :]
            Y_c = Y_bio_all[idx_c] + (sigma_g[None, :] / sd_c) * (Z_all[idx_c] - g_c)
        else:
            dte = np.where(np.isfinite(te_vals[idx_c]), te_vals[idx_c] - 75.0, 0.0)[:, None]
            g_c = te_gamma_beta[0:1, :] + dte * te_gamma_beta[1:2, :]
            sd_c = np.clip(np.exp(0.5 * (te_logd_beta[0:1, :] + dte * te_logd_beta[1:2, :])), scale_clip[0], scale_clip[1])
            Y_c = Y_bio_all[idx_c] + (sigma_g[None, :] / sd_c) * (Z_all[idx_c] - g_c)
        # Preserve original NaNs
        Y_harm[idx_c] = np.where(np.isfinite(Y[idx_c]), np.clip(Y_c, clip_bounds[0], clip_bounds[1]), np.nan)

    # Summary parameters (location offset in native units = gamma * sigma, scale multiplier = sqrt(delta2))
    info = {
        "valid_cn_cohorts": valid_cohs,
        "ctrl_anchored_cohorts": [c for c in ctrl_anchor_masks if c in site_gamma],
        "site_gamma_z": site_gamma,
        "site_delta2": site_delta2,
        "sigma_g": sigma_g,
        "te_slope_native_per_ms": (te_gamma_beta[1, :] * sigma_g),
    }
    return Y_harm, info


# ==============================================================================
# DIAGNOSTICS: SITE LOCATION R²/F & SITE SCALE LEVENE F BEFORE vs AFTER COMBAT-GAM
# ==============================================================================
def site_effect_stats(values, ages, sex_arr, cohorts, mask):
    """Quantify residual site location effect (partial R² & ANOVA F after age spline + sex)
    AND residual site variance heterogeneity (Levene F & max/min site residual SD ratio) inside CN!"""
    idx = np.flatnonzero(mask & np.isfinite(values) & np.isfinite(ages))
    y = values[idx].astype(np.float64)
    a = ages[idx].astype(np.float64)
    sm = (sex_arr[idx] == "M").astype(np.float64)
    c = cohorts[idx]
    vc = [k for k, cnt in pd.Series(c).value_counts().items() if cnt >= 15]
    keep = np.isin(c, vc)
    y, a, sm, c = y[keep], a[keep], sm[keep], c[keep]

    sp = SplineTransformer(n_knots=5, degree=3, include_bias=False)
    Xb = np.column_stack([np.ones(len(y)), sp.fit_transform(a.reshape(-1, 1)), sm])
    resid = y - Xb @ np.linalg.lstsq(Xb, y, rcond=None)[0]

    groups = [resid[c == k] for k in sorted(vc)]
    F_loc, p_loc = stats.f_oneway(*groups)
    ss_tot = float(np.sum((resid - resid.mean()) ** 2))
    ss_bet = float(sum(len(g) * (g.mean() - resid.mean()) ** 2 for g in groups))
    r2_loc = ss_bet / max(ss_tot, 1e-12)

    F_lev, p_lev = stats.levene(*groups, center="median")
    sds = [float(np.std(g, ddof=1)) for g in groups]
    sd_ratio = max(sds) / max(min(sds), 1e-8)
    return {
        "n_cn": int(len(y)), "n_sites": len(vc),
        "location_r2_pct": round(100.0 * r2_loc, 3),
        "location_F": round(float(F_loc), 2), "location_p": float(p_loc),
        "scale_levene_F": round(float(F_lev), 2), "scale_levene_p": float(p_lev),
        "scale_sd_ratio_max_min": round(float(sd_ratio), 3),
        "site_sd_min": round(min(sds), 5), "site_sd_max": round(max(sds), 5),
    }


def pack_vol_u8(vol, vmin, vmax, valid_mask):
    scaled = np.clip((vol - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    u8 = np.where(valid_mask, np.round(1 + scaled * 254).astype(np.uint8), np.uint8(0))
    return base64.b64encode(zlib.compress(u8.tobytes(), level=6)).decode("ascii")


def smooth_cn_curve(ages, vals, age_grid, bw=8.0, n_boot=120, seed=42):
    ok = np.isfinite(ages) & np.isfinite(vals)
    a, v = ages[ok], vals[ok]
    med = np.empty(len(age_grid), dtype=np.float64)
    for k, ag in enumerate(age_grid):
        w = np.exp(-0.5 * ((a - ag) / bw) ** 2)
        order = np.argsort(v)
        cw = np.cumsum(w[order])
        med[k] = float(v[order][np.searchsorted(cw, 0.5 * cw[-1])])
    rng = np.random.default_rng(seed)
    boots = np.empty((n_boot, len(age_grid)), dtype=np.float64)
    n = len(a)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ab, vb = a[idx], v[idx]
        for k, ag in enumerate(age_grid):
            w = np.exp(-0.5 * ((ab - ag) / bw) ** 2)
            order = np.argsort(vb)
            cw = np.cumsum(w[order])
            boots[b, k] = float(vb[order][np.searchsorted(cw, 0.5 * cw[-1])])
    return (
        [round(float(x), 4) for x in med],
        [round(float(x), 4) for x in np.percentile(boots, 2.5, axis=0)],
        [round(float(x), 4) for x in np.percentile(boots, 97.5, axis=0)],
    )


def main():
    t0 = time.time()
    print("=== FREEWATER BRAIN CHARTS v0.6 — FULL COMBAT-GAM (LOCATION + SCALE, ROI + VOXELWISE) ===", flush=True)
    df = pd.read_csv(SCORED_P, low_memory=False)
    app = json.load(open(APP_P))
    viewer = json.load(open(VIEW_P))
    atlas_meta = json.load(open(ATLAS_META))
    jhu_names = atlas_meta["jhu48_names"]
    print(f"Loaded master table: N={len(df)} scans across {df['cohort'].nunique()} cohorts.", flush=True)

    # Exact CN reference mask & control-anchored masks (ZERO patient leakage!)
    df["sex"] = df["sex"].astype(str).str.strip().str.upper()
    cn_ref_mask = (
        (pd.to_numeric(df["is_cn"], errors="coerce").fillna(0) == 1)
        & (pd.to_numeric(df["is_external_val"], errors="coerce").fillna(0) == 0)
        & (pd.to_numeric(df["age_is_binned"], errors="coerce").fillna(0) != 1)
        & pd.to_numeric(df["age"], errors="coerce").between(15.0, 98.0)
        & df["sex"].isin(["M", "F"])
        & (df["reg_qc_pass"] == 1)
    ).values

    shiva_hc_mask = ((df["cohort"] == "shiva_ext") & (df["clin_group"] == "SHIVA_Control") & (df["reg_qc_pass"] == 1) & df["age"].notna()).values
    ideas_hc_mask = ((df["cohort"] == "ds007401_ideas") & (pd.to_numeric(df["is_cn"], errors="coerce").fillna(0) == 1) & (df["reg_qc_pass"] == 1) & df["age"].notna()).values
    ctrl_anchors = {"shiva_ext": shiva_hc_mask, "ds007401_ideas": ideas_hc_mask}

    ages = pd.to_numeric(df["age"], errors="coerce").values.astype(np.float64)
    sex_arr = df["sex"].fillna("U").astype(str).values
    cohorts = df["cohort"].astype(str).values
    te_vals = pd.to_numeric(df["te_eff"], errors="coerce").fillna(75.0).values.astype(np.float64)

    # ==========================================================================
    # LAYER 1: JOINT 61-ROI EMPIRICAL-BAYES COMBAT-GAM (LOCATION + SCALE)
    # ==========================================================================
    core_regions = [
        ("mni_wm", "Global White Matter"), ("pv", "Periventricular WM (0-10 mm)"), ("distal", "Ventricle-Distal WM (>10 mm)"),
        ("lobe_frontal", "Frontal Lobe WM"), ("lobe_parietal", "Parietal Lobe WM"), ("lobe_occipital", "Occipital Lobe WM"),
        ("lobe_temporal", "Temporal Lobe WM"), ("lobe_insula", "Insular WM"), ("lobe_cerebellum", "Cerebellar WM"),
        ("art_aca", "ACA Territory WM"), ("art_mca", "MCA Territory WM"), ("art_pca", "PCA Territory WM"), ("art_vb", "Vertebrobasilar Territory WM"),
    ]
    jhu_regions = [(f"jhu{i:02d}", jhu_names.get(str(i), f"JHU_{i:02d}")) for i in range(1, 49) if f"jhu{i:02d}_fw" in df.columns]
    all_regions = core_regions + jhu_regions
    print(f"\n[Layer 1] Running Joint Empirical-Bayes ComBat-GAM across {len(all_regions)} ROIs (FW & FA_t)...", flush=True)

    qa_roi = {}
    harm_global_out = {}
    new_models = {"fw": {}, "fat": {}}

    for metric in ("fw", "fat"):
        is_dec = (metric == "fat")
        cols = [f"{rk}_{metric}" for rk, _ in all_regions]
        Y_raw = np.column_stack([pd.to_numeric(df[c], errors="coerce").values for c in cols])
        # Capture BEFORE (raw) and PREVIOUS (location-only) site QA on global WM (index 0)
        qa_raw = site_effect_stats(Y_raw[:, 0], ages, sex_arr, cohorts, cn_ref_mask)
        prev_harm = pd.to_numeric(df[f"mni_wm_{metric}_harm"], errors="coerce").values
        qa_loc_only = site_effect_stats(prev_harm, ages, sex_arr, cohorts, cn_ref_mask)

        Y_cb, cb_info = fit_apply_combat_gam(
            Y_raw, ages, sex_arr, cohorts, te_vals, cn_ref_mask,
            ctrl_anchor_masks=ctrl_anchors, clip_bounds=(0.0, 1.0), scale_clip=(0.55, 1.85),
        )
        qa_after = site_effect_stats(Y_cb[:, 0], ages, sex_arr, cohorts, cn_ref_mask)
        qa_roi[metric] = {"raw": qa_raw, "location_only_v05": qa_loc_only, "combat_gam_v06": qa_after}
        print(f"  {metric.upper()} Global WM Site QA (CN N={qa_after['n_cn']}, {qa_after['n_sites']} sites):", flush=True)
        print(f"    Raw             : loc R²={qa_raw['location_r2_pct']:5.2f}% (F={qa_raw['location_F']:6.1f}) | scale Levene F={qa_raw['scale_levene_F']:5.2f}, SD ratio={qa_raw['scale_sd_ratio_max_min']:.3f}", flush=True)
        print(f"    Location-only   : loc R²={qa_loc_only['location_r2_pct']:5.2f}% (F={qa_loc_only['location_F']:6.1f}) | scale Levene F={qa_loc_only['scale_levene_F']:5.2f}, SD ratio={qa_loc_only['scale_sd_ratio_max_min']:.3f}", flush=True)
        print(f"    ComBat-GAM v0.6 : loc R²={qa_after['location_r2_pct']:5.2f}% (F={qa_after['location_F']:6.1f}) | scale Levene F={qa_after['scale_levene_F']:5.2f}, SD ratio={qa_after['scale_sd_ratio_max_min']:.3f}", flush=True)

        # Save global WM offsets + scales in harmonization_global
        sig0 = float(cb_info["sigma_g"][0])
        harm_global_out[metric] = {
            "method": "Empirical-Bayes ComBat-GAM (Location + Scale, Pomponio 2020 / Fortin 2018)",
            "offsets": {c: round(float(cb_info["site_gamma_z"][c][0] * sig0), 5) for c in sorted(cb_info["site_gamma_z"])},
            "scales": {c: round(float(np.sqrt(cb_info["site_delta2"][c][0])), 4) for c in sorted(cb_info["site_delta2"])},
            "te_slope_per_10ms": round(float(cb_info["te_slope_native_per_ms"][0] * 10.0), 5),
            "te_slope_per_ms": round(float(cb_info["te_slope_native_per_ms"][0]), 6),
        }

        # Write ComBat-GAM columns & refit exact sex-stratified Cubic Quantile Regression normative curves + centiles
        core_gamlss_keys = (
            "mni_wm", "pv", "distal", "lobe_frontal", "lobe_parietal",
            "lobe_occipital", "lobe_temporal", "art_aca", "art_mca", "art_pca",
        )
        for g_idx, (rkey, rlabel) in enumerate(all_regions):
            hcol = f"{rkey}_{metric}_harm"
            df[hcol] = Y_cb[:, g_idx]
            cn_m = cn_ref_mask & (sex_arr == "M") & np.isfinite(Y_cb[:, g_idx])
            cn_f = cn_ref_mask & (sex_arr == "F") & np.isfinite(Y_cb[:, g_idx])
            coefs_m, grid_m = fit_qr_curves(ages[cn_m], Y_cb[cn_m, g_idx], deg=3)
            coefs_f, grid_f = fit_qr_curves(ages[cn_f], Y_cb[cn_f, g_idx], deg=3)

            pct = np.full(len(df), np.nan)
            m_i = sex_arr == "M"
            f_i = sex_arr == "F"
            o_i = ~(m_i | f_i)
            pct[m_i] = score_centiles_from_grid(ages[m_i], Y_cb[m_i, g_idx], grid_m)
            pct[f_i] = score_centiles_from_grid(ages[f_i], Y_cb[f_i, g_idx], grid_f)
            if o_i.any():
                pct[o_i] = score_centiles_from_grid(ages[o_i], Y_cb[o_i, g_idx], 0.5 * (grid_m + grid_f))
            df[f"{rkey}_{metric}_pct"] = pct

            entry = {
                "label": rlabel,
                "n_cn_m": int(cn_m.sum()),
                "n_cn_f": int(cn_f.sum()),
                "te_slope_per_10ms": round(float(cb_info["te_slope_native_per_ms"][g_idx] * 10.0), 5),
                "coefs_m": coefs_m,
                "coefs_f": coefs_f,
                "grid_m": [[round(float(v), 5) for v in row] for row in grid_m],
                "grid_f": [[round(float(v), 5) for v in row] for row in grid_f],
                "milestones": compute_milestones(grid_m, grid_f, is_declining=is_dec),
            }
            if rkey in core_gamlss_keys:
                g_pct_m, g_grid_m = fit_gamlss_comparator(ages[cn_m], Y_cb[cn_m, g_idx])
                g_pct_f, g_grid_f = fit_gamlss_comparator(ages[cn_f], Y_cb[cn_f, g_idx])
                qr_cn_pct = np.concatenate([pct[cn_m], pct[cn_f]])
                ga_cn_pct = np.concatenate([g_pct_m, g_pct_f])
                ok_g = np.isfinite(qr_cn_pct) & np.isfinite(ga_cn_pct)
                entry["gamlss_qr_r"] = round(float(np.corrcoef(qr_cn_pct[ok_g], ga_cn_pct[ok_g])[0, 1]), 4)
                entry["gamlss_grid_m"] = [[round(float(v), 5) for v in row] for row in g_grid_m]
                entry["gamlss_grid_f"] = [[round(float(v), 5) for v in row] for row in g_grid_f]

                rng_b = np.random.default_rng(42)
                cn_all = df.loc[cn_ref_mask & df[hcol].notna(), ["subject_id", "age", hcol]].copy()
                subs_u = cn_all["subject_id"].unique()
                sub_groups = {s: g for s, g in cn_all.groupby("subject_id")}
                boot_med = []
                n_boot = 200 if rkey == "mni_wm" else 80
                for _ in range(n_boot):
                    samp_subs = rng_b.choice(subs_u, size=len(subs_u), replace=True)
                    ages_b = np.concatenate([sub_groups[s]["age"].values for s in samp_subs])
                    vals_b = np.concatenate([sub_groups[s][hcol].values for s in samp_subs])
                    qr_b = QuantileRegressor(quantile=0.50, alpha=1e-4, solver="highs").fit(poly_design(ages_b, 3), vals_b)
                    boot_med.append(qr_b.predict(poly_design(AGE_GRID, 3)))
                boot_med = np.asarray(boot_med)
                entry["boot_med_ci_lo"] = [round(float(v), 5) for v in np.percentile(boot_med, 2.5, axis=0)]
                entry["boot_med_ci_hi"] = [round(float(v), 5) for v in np.percentile(boot_med, 97.5, axis=0)]
            new_models[metric][rkey] = entry

    # ==========================================================================
    # LAYER 2: 49,311-VOXEL MNI152 2mm EMPIRICAL-BAYES VOXELWISE COMBAT-GAM!
    # ==========================================================================
    print("\n[Layer 2] Loading 49,311-voxel MNI152 2mm WM matrices for Voxelwise ComBat-GAM...", flush=True)
    key_to_row = {(str(r["cohort"]), str(r["scan_id"])): i for i, r in df.iterrows()}
    N_all = len(df)
    V_wm = 49311
    FW_RAW  = np.full((N_all, V_wm), np.nan, dtype=np.float32)
    FAT_RAW = np.full((N_all, V_wm), np.nan, dtype=np.float32)
    for sp in sorted(glob.glob(f"{MNI_DIR}/shard_*_wm_vecs.npz")):
        z = np.load(sp, allow_pickle=True)
        ids, fws, fats = z["ids"], z["fw"], z["fat"]
        for k in range(len(ids)):
            s = str(ids[k])
            key = tuple(s.split("|", 1)) if "|" in s else (str(ids[k][0]), str(ids[k][1]))
            ridx = key_to_row.get(key)
            if ridx is not None:
                FW_RAW[ridx]  = fws[k].astype(np.float32)
                FAT_RAW[ridx] = fats[k].astype(np.float32)

    # Zero-out invalid (<=0) voxels as NaN before ComBat-GAM
    FW_RAW[FW_RAW <= 0] = np.nan
    FAT_RAW[FAT_RAW <= 0] = np.nan

    t_vox = time.time()
    FW_CB, _ = fit_apply_combat_gam(
        FW_RAW, ages, sex_arr, cohorts, te_vals, cn_ref_mask,
        ctrl_anchor_masks=ctrl_anchors, clip_bounds=(0.001, 0.999), scale_clip=(0.60, 1.75),
    )
    FAT_CB, _ = fit_apply_combat_gam(
        FAT_RAW, ages, sex_arr, cohorts, te_vals, cn_ref_mask,
        ctrl_anchor_masks=ctrl_anchors, clip_bounds=(0.01, 0.99), scale_clip=(0.60, 1.75),
    )
    FW_CB = FW_CB.astype(np.float32)
    FAT_CB = FAT_CB.astype(np.float32)
    print(f"  Voxelwise ComBat-GAM (2 × 49,311 voxels × {N_all} scans) finished in {time.time()-t_vox:.1f}s!", flush=True)

    # Sample 1,000 evenly spaced core WM voxels to measure voxelwise site R² & SD ratio BEFORE vs AFTER!
    sample_vox = np.linspace(0, V_wm - 1, 500, dtype=int)
    vox_qa = {}
    for m_lbl, M_raw, M_cb in [("fw", FW_RAW, FW_CB), ("fat", FAT_RAW, FAT_CB)]:
        r2_b, r2_a, sdr_b, sdr_a = [], [], [], []
        for vi in sample_vox:
            if np.isfinite(M_raw[cn_ref_mask, vi]).mean() < 0.85:
                continue
            sb = site_effect_stats(M_raw[:, vi], ages, sex_arr, cohorts, cn_ref_mask)
            sa = site_effect_stats(M_cb[:, vi], ages, sex_arr, cohorts, cn_ref_mask)
            r2_b.append(sb["location_r2_pct"]); r2_a.append(sa["location_r2_pct"])
            sdr_b.append(sb["scale_sd_ratio_max_min"]); sdr_a.append(sa["scale_sd_ratio_max_min"])
        vox_qa[m_lbl] = {
            "n_sampled_voxels": len(r2_b),
            "raw_median_site_r2_pct": round(float(np.median(r2_b)), 3),
            "combat_gam_median_site_r2_pct": round(float(np.median(r2_a)), 3),
            "raw_median_sd_ratio": round(float(np.median(sdr_b)), 3),
            "combat_gam_median_sd_ratio": round(float(np.median(sdr_a)), 3),
        }
        print(f"  Voxelwise {m_lbl.upper()} ({len(r2_b)} core WM voxels): median Site R² {vox_qa[m_lbl]['raw_median_site_r2_pct']:.2f}% -> {vox_qa[m_lbl]['combat_gam_median_site_r2_pct']:.2f}% | median Site SD ratio {vox_qa[m_lbl]['raw_median_sd_ratio']:.3f} -> {vox_qa[m_lbl]['combat_gam_median_sd_ratio']:.3f}", flush=True)

    # Rebuild 3D CN Age-Band Maps, Clinical Group Maps, AND Zero-NaN Age/Sex-Adjusted Z & Centile Maps!
    az = np.load(ATLAS_NPZ)
    wm3 = az["wm_template"] > 0
    wm_idx = np.flatnonzero(wm3)
    assert len(wm_idx) == V_wm

    AGE_BANDS = [
        ("lt25", 15, 25, 21.5, "<25 yr"), ("25_34", 25, 35, 29.0, "25-34 yr"),
        ("35_49", 35, 50, 42.5, "35-49 yr"), ("50_59", 50, 60, 55.0, "50-59 yr"),
        ("60_69", 60, 70, 65.0, "60-69 yr"), ("70_79", 70, 80, 74.5, "70-79 yr"),
        ("80plus", 80, 110, 84.0, "80+ yr"),
    ]
    band_mids = np.array([b[3] for b in AGE_BANDS])

    # Precompute global CN fallback + sex-specific CN age-band voxelwise mean & SD on ComBat-GAM harmonized maps!
    glob_mu_fw = np.nanmean(FW_CB[cn_ref_mask], axis=0)
    glob_sd_fw = np.maximum(np.nanstd(FW_CB[cn_ref_mask], axis=0), 0.015)
    glob_mu_fa = np.nanmean(FAT_CB[cn_ref_mask], axis=0)
    glob_sd_fa = np.maximum(np.nanstd(FAT_CB[cn_ref_mask], axis=0), 0.025)

    cn_stats = {}
    new_maps = {}
    for bname, alo, ahi, amid, blbl in AGE_BANDS:
        m_band = cn_ref_mask & (ages >= alo) & (ages < ahi)
        idx_b = np.flatnonzero(m_band)
        fw_b, fa_b = FW_CB[idx_b], FAT_CB[idx_b]
        cnt = np.sum(np.isfinite(fw_b) & np.isfinite(fa_b), axis=0)
        ok_m = cnt >= max(5, int(0.3 * len(idx_b)))
        mu_fw = np.where(ok_m, np.nanmean(fw_b, axis=0), 0.0).astype(np.float32)
        mu_fa = np.where(ok_m, np.nanmean(fa_b, axis=0), 0.0).astype(np.float32)
        sd_fw = np.where(ok_m, np.maximum(np.nanstd(fw_b, axis=0), 0.015), glob_sd_fw).astype(np.float32)
        sd_fa = np.where(ok_m, np.maximum(np.nanstd(fa_b, axis=0), 0.025), glob_sd_fa).astype(np.float32)

        # Sex-specific refs with pooled-band fallback
        for sx in ("M", "F", "ALL"):
            idx_s = np.flatnonzero(m_band & (sex_arr == sx)) if sx != "ALL" else idx_b
            if len(idx_s) >= 12:
                cnt_s = np.sum(np.isfinite(FW_CB[idx_s]), axis=0)
                ok_s = cnt_s >= max(5, int(0.3 * len(idx_s)))
                cn_stats[(bname, sx)] = (
                    np.where(ok_s, np.nanmean(FW_CB[idx_s], axis=0), np.where(ok_m, mu_fw, glob_mu_fw)),
                    np.where(ok_s, np.maximum(np.nanstd(FW_CB[idx_s], axis=0), 0.015), sd_fw),
                    np.where(ok_s, np.nanmean(FAT_CB[idx_s], axis=0), np.where(ok_m, mu_fa, glob_mu_fa)),
                    np.where(ok_s, np.maximum(np.nanstd(FAT_CB[idx_s], axis=0), 0.025), sd_fa),
                )
            else:
                cn_stats[(bname, sx)] = (
                    np.where(ok_m, mu_fw, glob_mu_fw), sd_fw,
                    np.where(ok_m, mu_fa, glob_mu_fa), sd_fa,
                )

        vol_ok = np.zeros((91, 109, 91), dtype=bool); vol_ok.ravel()[wm_idx] = ok_m
        v_fw = np.zeros((91, 109, 91), dtype=np.float32); v_fw.ravel()[wm_idx] = mu_fw
        v_fa = np.zeros((91, 109, 91), dtype=np.float32); v_fa.ravel()[wm_idx] = mu_fa
        new_maps[f"CN_{bname}"] = {
            "label": f"CN {blbl} (N={len(idx_b)})",
            "group": "CN Age Band", "n": int(len(idx_b)),
            "mean_age": round(float(ages[idx_b].mean()), 1), "sd_age": round(float(ages[idx_b].std()), 1),
            "wm_fw_med": round(float(np.median(mu_fw[ok_m])), 4),
            "wm_fat_med": round(float(np.median(mu_fa[ok_m])), 4),
            "fw_u8_b64": pack_vol_u8(v_fw, 0.0, 0.45, vol_ok),
            "fat_u8_b64": pack_vol_u8(v_fa, 0.15, 0.80, vol_ok),
        }

    def interp_cn_ref(age_i, sex_i):
        sx = sex_i if sex_i in ("M", "F") else "ALL"
        if age_i <= band_mids[0]:
            return cn_stats[(AGE_BANDS[0][0], sx)]
        if age_i >= band_mids[-1]:
            return cn_stats[(AGE_BANDS[-1][0], sx)]
        k = int(np.searchsorted(band_mids, age_i)) - 1
        w = (age_i - band_mids[k]) / max(band_mids[k + 1] - band_mids[k], 1e-6)
        r0 = cn_stats[(AGE_BANDS[k][0], sx)]
        r1 = cn_stats[(AGE_BANDS[k + 1][0], sx)]
        return tuple((1.0 - w) * a + w * b for a, b in zip(r0, r1))

    cg = df["clin_group"].astype(str)
    dx = df["dx_group"].astype(str)
    qc_ok = (df["reg_qc_pass"] == 1)
    dx_defs = [
        ("DX_MCI", "MCI (Clinical)", qc_ok & (cg.isin(["MCI", "Impaired_not_MCI"]) | dx.isin(["MCI", "Impaired_not_MCI"]))),
        ("DX_AD", "Alzheimer's Disease", qc_ok & (cg.isin(["AD", "Dementia", "Dementia_Other"]) | dx.isin(["AD", "Dementia", "Dementia_Other"]))),
        ("DX_PD", "Parkinson's Disease (PPMI)", qc_ok & ((cg == "PD") | (dx == "PD"))),
        ("DX_Epilepsy", "Focal Epilepsy (IDEAS)", qc_ok & ((cg == "Epilepsy") | (dx == "Epilepsy"))),
        ("DX_SHIVA_cSVD", "SHIVA cSVD (External)", qc_ok & (df["cohort"] == "shiva_ext") & ((cg == "SHIVA_cSVD") | dx.isin(["SHIVA_cSVD", "cSVD", "Extensive_cSVD", "Extensive"]))),
        ("DX_SHIVA_Control", "SHIVA Controls (External)", qc_ok & (df["cohort"] == "shiva_ext") & ((cg == "SHIVA_Control") | dx.isin(["SHIVA_Control", "Control", "Minimal_cSVD", "Minimal"]))),
    ]
    print("\n  ComBat-GAM 3D Clinical Maps & Age/Sex-Adjusted Normative Z-Maps:", flush=True)
    for dkey, dlabel, mask_s in dx_defs:
        sub_idx = np.flatnonzero((mask_s & df["age"].notna()).values)
        if len(sub_idx) < 20:
            continue
        fw_d, fa_d = FW_CB[sub_idx], FAT_CB[sub_idx]
        cnt_d = np.sum(np.isfinite(fw_d) & np.isfinite(fa_d), axis=0)
        ok_d = cnt_d >= max(10, int(0.3 * len(sub_idx)))
        mean_fw = np.where(ok_d, np.nanmean(fw_d, axis=0), 0.0).astype(np.float32)
        mean_fa = np.where(ok_d, np.nanmean(fa_d, axis=0), 0.0).astype(np.float32)

        sum_zfw = np.zeros(V_wm, dtype=np.float64)
        sum_zfa = np.zeros(V_wm, dtype=np.float64)
        sum_pfw = np.zeros(V_wm, dtype=np.float64)
        sum_pfa = np.zeros(V_wm, dtype=np.float64)
        cnt_v = np.zeros(V_wm, dtype=np.int32)
        for ridx in sub_idx:
            mu_fw, sd_fw, mu_fa, sd_fa = interp_cn_ref(float(ages[ridx]), str(sex_arr[ridx]))
            fv, av = FW_CB[ridx], FAT_CB[ridx]
            ok = np.isfinite(fv) & np.isfinite(av) & np.isfinite(mu_fw) & np.isfinite(mu_fa)
            zfw = np.clip((fv[ok] - mu_fw[ok]) / sd_fw[ok], -4.0, 4.0)
            zfa = np.clip((av[ok] - mu_fa[ok]) / sd_fa[ok], -4.0, 4.0)
            sum_zfw[ok] += zfw; sum_zfa[ok] += zfa
            sum_pfw[ok] += scipy_norm.cdf(zfw) * 100.0
            sum_pfa[ok] += scipy_norm.cdf(zfa) * 100.0
            cnt_v[ok] += 1
        ok_z = cnt_v >= max(5, int(0.3 * len(sub_idx)))
        mzfw = np.where(ok_z, sum_zfw / np.maximum(cnt_v, 1), 0.0).astype(np.float32)
        mzfa = np.where(ok_z, sum_zfa / np.maximum(cnt_v, 1), 0.0).astype(np.float32)
        mpfw = np.where(ok_z, sum_pfw / np.maximum(cnt_v, 1), 50.0).astype(np.float32)
        mpfa = np.where(ok_z, sum_pfa / np.maximum(cnt_v, 1), 50.0).astype(np.float32)

        vol_ok = np.zeros((91, 109, 91), dtype=bool); vol_ok.ravel()[wm_idx] = ok_d
        vol_z  = np.zeros((91, 109, 91), dtype=bool); vol_z.ravel()[wm_idx] = ok_z
        def to_vol(v1):
            v3 = np.zeros((91, 109, 91), dtype=np.float32); v3.ravel()[wm_idx] = v1; return v3

        mean_age = float(ages[sub_idx].mean())
        sd_age = float(ages[sub_idx].std())
        matched_b = min(AGE_BANDS, key=lambda b: abs(b[3] - mean_age))[0]
        new_maps[dkey] = {
            "label": f"{dlabel} (N={len(sub_idx)})", "group": "Clinical Cohort", "n": int(len(sub_idx)),
            "mean_age": round(mean_age, 1), "sd_age": round(sd_age, 1), "matched_cn": f"CN_{matched_b}",
            "wm_fw_med": round(float(np.median(mean_fw[ok_d])), 4),
            "wm_fat_med": round(float(np.median(mean_fa[ok_d])), 4),
            "wm_fw_z_med": round(float(np.median(mzfw[ok_z])), 3),
            "wm_fat_z_med": round(float(np.median(mzfa[ok_z])), 3),
            "fw_u8_b64": pack_vol_u8(to_vol(mean_fw), 0.0, 0.45, vol_ok),
            "fat_u8_b64": pack_vol_u8(to_vol(mean_fa), 0.15, 0.80, vol_ok),
            "fw_z_u8_b64": pack_vol_u8(to_vol(mzfw), -2.0, 2.0, vol_z),
            "fat_z_u8_b64": pack_vol_u8(to_vol(mzfa), -2.0, 2.0, vol_z),
            "fw_pct_u8_b64": pack_vol_u8(to_vol(mpfw), 0.0, 100.0, vol_z),
            "fat_pct_u8_b64": pack_vol_u8(to_vol(mpfa), 0.0, 100.0, vol_z),
        }
        print(f"    {dkey:18s}: n={len(sub_idx):3d} | med FW={np.median(mean_fw[ok_d]):.4f} (Z={np.median(mzfw[ok_z]):+.3f}, {np.median(mpfw[ok_z]):.1f}th) | FAt={np.median(mean_fa[ok_d]):.4f} (Z={np.median(mzfa[ok_z]):+.3f})", flush=True)

    viewer["maps"] = new_maps
    viewer["z_range"] = [-2.0, 2.0]
    viewer["pct_range"] = [0.0, 100.0]
    viewer["harmonization_method"] = "Voxelwise Empirical-Bayes ComBat-GAM (Location + Scale, CN-anchored, 49,311 WM voxels)"

    # ==========================================================================
    # LAYER 3: UPDATE CLINICAL VALIDATION, SHIVA EXTERNAL, & SS-vs-MS LIFESPAN (EXACT SCHEMA!)
    # ==========================================================================
    # Also update stage quadrant labels using ComBat-GAM centiles
    def stage_quad(fw_p, fa_p):
        hi_fw = fw_p > 75.0
        lo_fa = fa_p < 25.0
        if (not hi_fw) and (not lo_fa): return "Q1_Normal"
        if hi_fw and (not lo_fa):       return "Q2_Early_FW"
        if hi_fw and lo_fa:             return "Q3_Late_Axonal"
        return "Q4_LowFA_Only"

    cn_fw_p = df.loc[cn_ref_mask, "mni_wm_fw_pct"].dropna().values
    cn_fa_p = df.loc[cn_ref_mask, "mni_wm_fat_pct"].dropna().values
    cn_vt_p = df.loc[cn_ref_mask, "vtrm_fw_pct"].dropna().values if "vtrm_fw_pct" in df.columns else np.array([])

    clin_val_out = {}
    for grp_k in list(app.get("clinical_validation", {}).keys()):
        sub = df[cn_ref_mask] if grp_k == "CN" else df[(df["clin_group"] == grp_k) & (df["reg_qc_pass"] == 1)]
        if len(sub) < 5:
            clin_val_out[grp_k] = app["clinical_validation"][grp_k]
            continue
        fw_v = sub["mni_wm_fw_pct"].dropna().values
        fa_v = sub["mni_wm_fat_pct"].dropna().values
        vt_v = sub["vtrm_fw_pct"].dropna().values if "vtrm_fw_pct" in sub.columns else np.array([])
        _, p_fw = stats.mannwhitneyu(fw_v, cn_fw_p) if (grp_k != "CN" and len(fw_v) >= 5) else (0.0, 1.0)
        _, p_fa = stats.mannwhitneyu(fa_v, cn_fa_p) if (grp_k != "CN" and len(fa_v) >= 5) else (0.0, 1.0)
        _, p_vt = stats.mannwhitneyu(vt_v, cn_vt_p) if (grp_k != "CN" and len(vt_v) >= 5 and len(cn_vt_p) >= 5) else (0.0, 1.0)
        ok_q = sub[["mni_wm_fw_pct", "mni_wm_fat_pct"]].dropna()
        q_cnt = {"Q1_Normal": 0, "Q2_Early_FW": 0, "Q3_Late_Axonal": 0, "Q4_LowFA_Only": 0}
        for _, rr in ok_q.iterrows():
            q_cnt[stage_quad(float(rr["mni_wm_fw_pct"]), float(rr["mni_wm_fat_pct"]))] += 1
        q_pct = {qk: round(100.0 * qv / max(len(ok_q), 1), 1) for qk, qv in q_cnt.items()}
        entry_cv = dict(app["clinical_validation"].get(grp_k, {}))
        entry_cv.update({
            "n": int(len(sub)),
            "age_mean": round(float(sub["age"].mean()), 1),
            "fw_pct_med": round(float(np.median(fw_v)), 1),
            "fw_pct_iqr": [round(float(np.percentile(fw_v, 25)), 1), round(float(np.percentile(fw_v, 75)), 1)],
            "fw_gt75_pct": round(float(np.mean(fw_v > 75.0) * 100.0), 1),
            "fw_p_vs_cn": float(p_fw),
            "fat_pct_med": round(float(np.median(fa_v)), 1),
            "fat_pct_iqr": [round(float(np.percentile(fa_v, 25)), 1), round(float(np.percentile(fa_v, 75)), 1)],
            "fat_lt25_pct": round(float(np.mean(fa_v < 25.0) * 100.0), 1),
            "fat_p_vs_cn": float(p_fa),
            "stage_quad_pct": q_pct,
        })
        if len(vt_v) >= 5:
            entry_cv.update({
                "vtrm_pct_med": round(float(np.median(vt_v)), 1),
                "vtrm_pct_iqr": [round(float(np.percentile(vt_v, 25)), 1), round(float(np.percentile(vt_v, 75)), 1)],
                "vtrm_gt75_pct": round(float(np.mean(vt_v > 75.0) * 100.0), 1),
                "vtrm_p_vs_cn": float(p_vt),
            })
        clin_val_out[grp_k] = entry_cv
    app["clinical_validation"] = clin_val_out

    # Refresh SHIVA external validation on ComBat-GAM harmonized centiles (exact schema!)
    sh_c = df[(df["cohort"] == "shiva_ext") & (df["clin_group"] == "SHIVA_cSVD") & (df["reg_qc_pass"] == 1) & df["mni_wm_fw_pct"].notna() & df["mni_wm_fat_pct"].notna()]
    sh_k = df[(df["cohort"] == "shiva_ext") & (df["clin_group"] == "SHIVA_Control") & (df["reg_qc_pass"] == 1) & df["mni_wm_fw_pct"].notna() & df["mni_wm_fat_pct"].notna()]
    sh_all = pd.concat([sh_c, sh_k])
    y_sh = (sh_all["clin_group"] == "SHIVA_cSVD").astype(int).values
    auc_fw  = float(roc_auc_score(y_sh, sh_all["mni_wm_fw_pct"].values))
    auc_fat = float(roc_auc_score(y_sh, 100.0 - sh_all["mni_wm_fat_pct"].values))
    _, p_fw_sh  = stats.mannwhitneyu(sh_c["mni_wm_fw_pct"].dropna(), sh_k["mni_wm_fw_pct"].dropna())
    _, p_fat_sh = stats.mannwhitneyu(sh_c["mni_wm_fat_pct"].dropna(), sh_k["mni_wm_fat_pct"].dropna())
    print(f"\n[External Validation] SHIVA cSVD vs Control (ComBat-GAM): FW AUC={auc_fw:.4f} (p={p_fw_sh:.2e}), FA_t AUC={auc_fat:.4f} (p={p_fat_sh:.2e})", flush=True)
    app["shiva_external_validation"]["fw_pct"] = {
        "csvd_med": round(float(sh_c["mni_wm_fw_pct"].median()), 1),
        "ctrl_med": round(float(sh_k["mni_wm_fw_pct"].median()), 1),
        "auc": round(auc_fw, 3), "p": float(p_fw_sh),
    }
    app["shiva_external_validation"]["fat_pct"] = {
        "csvd_med": round(float(sh_c["mni_wm_fat_pct"].median()), 1),
        "ctrl_med": round(float(sh_k["mni_wm_fat_pct"].median()), 1),
        "auc": round(auc_fat, 3), "p": float(p_fat_sh),
    }

    # Update SS vs MS Lifespan Divergence strictly with ComBat-GAM
    if os.path.isfile(CN_SS_P):
        ss_df = pd.read_csv(CN_SS_P)
        m_ss = ss_df.merge(
            df[["cohort", "scan_id", "age", "sex", "te_eff", "mni_wm_fw_harm", "mni_wm_fat_harm"]],
            on=["cohort", "scan_id"], how="inner", suffixes=("", "_m"),
        )
        # Anchor within-scan paired differences (SS - MS) to ComBat-GAM harmonized MNI152 MS Hoy!
        Y_ss = np.column_stack([
            m_ss["mni_wm_fw_harm"].values,
            np.clip(m_ss["mni_wm_fw_harm"].values + (m_ss["ss_pb_fw"].values - m_ss["ms_hoy_fw"].values), 0.0, 1.0),
            m_ss["mni_wm_fat_harm"].values,
            np.clip(m_ss["mni_wm_fat_harm"].values + (m_ss["ss_pb_fat"].values - m_ss["ms_hoy_fat"].values), 0.0, 1.0),
            np.clip(m_ss["mni_wm_fat_harm"].values + (m_ss["dti_fa"].values - m_ss["ms_hoy_fat"].values), 0.0, 1.0),
        ])
        age_ss = m_ss["age"].values.astype(np.float64)
        sex_ss = m_ss["sex"].fillna("U").astype(str).values
        coh_ss = m_ss["cohort"].astype(str).values
        te_ss  = m_ss["te_eff"].fillna(75.0).values.astype(np.float64)
        # ComBat-GAM harmonize the SS curves cleanly across CN sites (keep col 0 & 2 already ComBat-GAM harmonized!)
        Y_ss_cb, _ = fit_apply_combat_gam(Y_ss, age_ss, sex_ss, coh_ss, te_ss, np.ones(len(m_ss), dtype=bool))
        Y_ss_cb[:, 0] = Y_ss[:, 0]
        Y_ss_cb[:, 2] = Y_ss[:, 2]

        ag_ss = [float(x) for x in range(18, 93)]
        i25 = ag_ss.index(25.0)
        i85 = ag_ss.index(85.0)
        hoy_fw_m, hoy_fw_lo, hoy_fw_hi = smooth_cn_curve(age_ss, Y_ss_cb[:, 0], ag_ss)
        hoy_fa_m, hoy_fa_lo, hoy_fa_hi = smooth_cn_curve(age_ss, Y_ss_cb[:, 2], ag_ss)

        def build_ss_entry(lbl, fw_tup, fa_tup):
            fm, fl, fh = fw_tup if fw_tup is not None else ([None]*len(ag_ss), [None]*len(ag_ss), [None]*len(ag_ss))
            am, al, ah = fa_tup
            if fw_tup is not None:
                fw_pct_chg = [round(100.0 * (x - fm[i25]) / max(fm[i25], 1e-6), 2) for x in fm]
                fw_bias = [round(x - h, 4) for x, h in zip(fm, hoy_fw_m)]
                a25_fw, a85_fw = round(fm[i25], 4), round(fm[i85], 4)
                dfw_abs = round(fm[i85] - fm[i25], 4)
                dfw_pct = round(100.0 * (fm[i85] - fm[i25]) / max(fm[i25], 1e-6), 1)
            else:
                fw_pct_chg = [None]*len(ag_ss); fw_bias = [None]*len(ag_ss)
                a25_fw = a85_fw = dfw_abs = dfw_pct = None
            fa_pct_chg = [round(100.0 * (x - am[i25]) / max(am[i25], 1e-6), 2) for x in am]
            fa_bias = [round(x - h, 4) for x, h in zip(am, hoy_fa_m)]
            return {
                "label": lbl, "n_cn": int(len(m_ss)),
                "fw_med": fm, "fw_lo": fl, "fw_hi": fh,
                "fw_pct_chg_from_25": fw_pct_chg, "fw_bias_vs_hoy": fw_bias,
                "fat_med": am, "fat_lo": al, "fat_hi": ah,
                "fat_pct_chg_from_25": fa_pct_chg, "fat_bias_vs_hoy": fa_bias,
                "age25_fw": a25_fw, "age85_fw": a85_fw,
                "age25_fat": round(am[i25], 4), "age85_fat": round(am[i85], 4),
                "delta_fw_25_85_abs": dfw_abs, "delta_fat_25_85_abs": round(am[i85] - am[i25], 4),
                "delta_fw_25_85_pct": dfw_pct,
                "delta_fat_25_85_pct": round(100.0 * (am[i85] - am[i25]) / max(am[i25], 1e-6), 1),
            }

        pb_fw_tup = smooth_cn_curve(age_ss, Y_ss_cb[:, 1], ag_ss)
        pb_fa_tup = smooth_cn_curve(age_ss, Y_ss_cb[:, 3], ag_ss)
        dt_fa_tup = smooth_cn_curve(age_ss, Y_ss_cb[:, 4], ag_ss)
        app["ss_vs_ms_lifespan"] = {
            "age_grid": ag_ss, "n_cn": int(len(m_ss)),
            "note": "Exact within-scan paired differences (method − Multi-Shell Hoy) anchored to MNI152 2 mm core WM with Empirical-Bayes ComBat-GAM (location + scale, TE=75 ms reference).",
            "methods": {
                "ms_hoy": build_ss_entry("Multi-Shell Hoy (Reference)", (hoy_fw_m, hoy_fw_lo, hoy_fw_hi), (hoy_fa_m, hoy_fa_lo, hoy_fa_hi)),
                "ss_beltrami": build_ss_entry("Single-Shell Pasternak / Beltrami (MD=0.65)", pb_fw_tup, pb_fa_tup),
                "ss_dti_raw": build_ss_entry("Uncorrected Single-Shell DTI (No FWE)", None, dt_fa_tup),
            },
        }

    # Update app JSON cleanly
    app["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    app["version"] = "v0.6 (ComBat-GAM)"
    app["models"] = new_models
    app["harmonization_global"] = harm_global_out
    app["combat_gam_qa"] = {
        "method": "CN-Anchored Empirical-Bayes ComBat-GAM (Location + Scale; Johnson 2007, Fortin 2018, Pomponio 2020)",
        "roi_global_wm": qa_roi,
        "voxelwise_mni2mm": vox_qa,
    }
    # Refresh cohort shells
    for c_entry in app.get("cohorts", []):
        cname = c_entry.get("cohort", "")
        if cname in FULL_SHELLS_MAP:
            c_entry["shells_all"] = FULL_SHELLS_MAP[cname]

    # Save updated payloads + updated scored master CSV
    df.to_csv(f"{OUT_DIR}/master_mni2mm_scored_v06_combat_gam_PRIVATE.csv", index=False)
    with open(APP_P, "w") as f:
        json.dump(app, f)
    with open(VIEW_P, "w") as f:
        json.dump(viewer, f)
    print(f"\nSAVED v0.6 ComBat-GAM PAYLOADS: {APP_P} ({os.path.getsize(APP_P)/1e6:.2f} MB), {VIEW_P} ({os.path.getsize(VIEW_P)/1e6:.2f} MB) in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
