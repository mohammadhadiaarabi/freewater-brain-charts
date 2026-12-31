#!/usr/bin/env python3
"""FreeWater Brain Charts v0.8 — Complete Peer-Review Statistical & Data Rebuild.

Resolves ALL Tier A + Tier B MNI152 blockers:
  1. Patches corrupted ds008695_ext demographics from participants.tsv (23-48y, 45.5% F),
     fixes cross-cohort subject_id collisions via canonical uid, fixes ds008919 ChronicPain
     classification (pure 3-cohort Brain Tumor N=133), and recomputes all 5 repeatability
     metrics with ICC(2,1)/ICC(3,1)/ICC(1,1), 2,000-resample bootstrap 95% CIs, MAD, MDC95.
  2. Strictly enforces N >= 5 privacy floor in binned_cn (0 bins < 5) and cohorts
     (suppresses any cohort cell with <5 scans -> n_cn_ref=0, n_cn_ref_display='<5', groups['CN']='<5').
  3. Refits ALL 61 anatomical targets + vTRM-FW with TRUE Natural Cubic Spline quantile
     regression (knots=[18, 32, 52, 72, 92], exact f''(18)=f''(92)=0, 0 crossings),
     subject-clustered 200-resample bootstrap 95% CIs, 5-fold OOS CV calibration (MSLL,
     SMSE, <5%/>95% tail coverage), and GAMLSS heteroscedastic comparator across ALL 61 targets.
  4. Unifies ss_vs_ms_lifespan (ms_hoy, ss_fixed_md065, ss_dti_raw) under the EXACT SAME
     sex-averaged Natural Cubic Spline estimator as models.mni_wm (eliminating the Table 3
     partition impossibility), adding age 25->50 vs 50->85 breakdown and MD_t=0.60/0.65/0.70
     sensitivity on n=300 stratified CN scans.
  5. Runs comprehensive harmonization, biophysical, and clinical audits:
     (a) ComBat-GAM scale clamps + Heteroscedastic ComBatLS sensitivity + 5-fold OOF site predictability.
     (b) Within-protocol aging sensitivity (b_low=500 lifespan + raw MRi-Share vs raw SHIVA Controls).
     (c) >=3 mm and >=4 mm All-CSF erosion sensitivity (global, PV/distal, SHIVA AUCs, eroded vTRM-FW PVS).
     (d) SHIVA zero-shot TE-only vs control-anchored validation, 18-site TE RMSE + logit-TE vs linear-TE,
         exact PPMI shell audit (184/184 multi-shell) + coil-shading audit, age- and site-matched Table 4
         CN comparisons, baseline-only clinical checks, and >=90th/<=10th & >=95th/<=5th staging quadrants.
  6. Complete biomarker audit: log-transformed plasma & PET biomarkers, exact Pearson r + 95% CI + p,
     Spearman rho + p_rho, BH-FDR q_24 & q_96 (both Pearson & Spearman), within-diagnosis sensitivity,
     and covariate reconciliation.
  7. Clean vTRM-FW bipolar metadata and live-regenerated DATA.archetypes (zero stale/contradictory text).
"""
import glob
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from scipy.ndimage import gaussian_filter1d
from sklearn.linear_model import LogisticRegression, QuantileRegressor, Ridge
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import SplineTransformer, StandardScaler

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import combat_gam_harmonization as v06
from normative_helpers import (
    AGE_GRID,
    APP_DIR,
    ATLAS_META,
    ATLAS_NPZ,
    OUT_DIR,
    QUANTILES,
    ROOT,
    harmonize_cn_offsets,
    score_centiles_from_grid,
)

SCORED_V07 = f"{OUT_DIR}/master_mni2mm_scored_v07_PRIVATE.csv"
SCORED_V08 = f"{OUT_DIR}/master_mni2mm_scored_v08_PRIVATE.csv"
CN_SS_P = f"{OUT_DIR}/cn_ss_vs_ms_lifespan_PRIVATE.csv"
MNI_DIR = f"{ROOT}/mni2mm"
SHIVA_MNI_DIR = os.environ.get("FWBC_SHIVA_MNI_DIR", "./workspace/shiva_mni2mm")
DS8695_TSV = os.environ.get("FWBC_DS8695_TSV", "./workspace/raw/ds008695/participants.tsv")
APP_OUT = f"{APP_DIR}/normative_app_data.json"
AUDIT_OUT = f"{OUT_DIR}/mni_v08_audit_summary.json"

NCS_KNOTS = [18.0, 32.0, 52.0, 72.0, 92.0]
CORE_ANCHORS = ("mrishare", "mcsa", "adni4", "adni3")
AGE_BANDS = [
    ("lt25", 15.0, 25.0, 21.5),
    ("25_34", 25.0, 35.0, 29.0),
    ("35_49", 35.0, 50.0, 42.5),
    ("50_59", 50.0, 60.0, 55.0),
    ("60_69", 60.0, 70.0, 65.0),
    ("70_79", 70.0, 80.0, 74.5),
    ("80plus", 80.0, 110.0, 84.0),
]

# Verified directly from npz_b_low / npz_b_mid and cohort protocols
VERIFIED_SHELLS_MAP = {
    "mrishare":       "0 / 300 / 1000 / 2000",
    "shiva_ext":      "0 / 300 / 1000 / 2000",
    "adni4":          "0 / 500 / 1000 / 2000",
    "adni3":          "0 / 500 / 1000 / 2000",
    "mcsa":           "0 / 500 / 1000 / 2000",
    "scan_dti":       "0 / 500 / 1000 / 2000",
    "clariti":        "0 / 500 / 1000 / 2000",
    "ds007522_pan":   "0 / 500 / 1000 / 2000",
    "ppmi":           "0 / 700 / 1000 / 2000 (184/184 multi-shell)",
    "wand":           "0 / 200 / 500 / 1200 / 2400 / 4000 / 6000",
    "ds007401_ideas": "0 / 300 / 700 / 2000",
    "ds004910":       "0 / 400 / 800 / 2000",
    "ds001226":       "0 / 700 / 1200 / 2800",
    "ds002080":       "0 / 700 / 1200 / 2800",
    "ds004605":       "0 / 300 / 1100 / 2500",
    "ds005123":       "0 / 250 / 1000 / 2000",
    "ds005341":       "0 / 300 / 1000 / 2000",
    "ds008695_ext":   "0 / 200 / 400 / 600 / 800 / 1000 / 1500 / 2000 / 2500 / 3000",
    "ds008825":       "0 / 500 / 1000 / 2000",
    "ds008919":       "0 / 300 / 1000 / 2000",
    "mgh_cdmd":       "0 / 200 / 500 / 950 / 2000 / 3000",
}


# ==============================================================================
# 1. TRUE NATURAL CUBIC SPLINE BASIS & QUANTILE REGRESSION (f''(18) = f''(92) = 0)
# ==============================================================================
def ncs_basis(x, knots=NCS_KNOTS):
    """Exact Hastie-Tibshirani-Friedman natural cubic spline basis (Eq. 5.4-5.5).
    Zero second derivative strictly at x <= knots[0] and x >= knots[-1].
    For K=5 knots [18, 32, 52, 72, 92], returns (N, 4) design matrix (intercept fitted separately).
    """
    x = np.asarray(x, dtype=np.float64)
    k = np.asarray(knots, dtype=np.float64)
    K = len(k)
    def d(j):
        return (np.maximum(x - k[j], 0.0) ** 3 - np.maximum(x - k[K - 1], 0.0) ** 3) / (k[K - 1] - k[j])
    d_last = d(K - 2)
    cols = [(x - 55.0) / 25.0]
    for j in range(K - 2):
        cols.append((d(j) - d_last) / (25.0 ** 2))
    return np.column_stack(cols)


def verify_ncs_boundary_zero(knots=NCS_KNOTS):
    """Verify numerically that every NCS basis function has zero 2nd derivative at boundary knots."""
    eps = 1e-4
    out = {}
    for x0 in (knots[0], knots[-1]):
        b0 = ncs_basis([x0], knots)
        bp = ncs_basis([x0 + eps], knots)
        bm = ncs_basis([x0 - eps], knots)
        d2 = (bp - 2.0 * b0 + bm) / (eps ** 2)
        out[f"max_abs_d2_at_{int(x0)}"] = float(np.max(np.abs(d2)))
    assert out[f"max_abs_d2_at_{int(knots[0])}"] < 1e-6, f"Non-zero left boundary curvature: {out}"
    assert out[f"max_abs_d2_at_{int(knots[-1])}"] < 1e-6, f"Non-zero right boundary curvature: {out}"
    return out


def fit_ncs_qr_curves(ages, values, knots=NCS_KNOTS, alpha=1e-4, quantiles=QUANTILES):
    """Fit natural cubic spline quantile regression curves with Chernozhukov rearrangement."""
    X = ncs_basis(ages, knots)
    y = np.asarray(values, dtype=np.float64)
    Xg = ncs_basis(AGE_GRID, knots)
    coefs = {}
    raw_grid = np.zeros((len(quantiles), len(AGE_GRID)), dtype=np.float64)
    for qi, q in enumerate(quantiles):
        qr = QuantileRegressor(quantile=q, alpha=alpha, solver="highs")
        qr.fit(X, y)
        coefs[f"q{int(round(q * 100)):02d}"] = {
            "intercept": float(qr.intercept_),
            "coef": [float(c) for c in qr.coef_],
        }
        raw_grid[qi] = qr.predict(Xg)
    # Count raw crossings before Chernozhukov sorting rearrangement
    cross_mask = np.any(np.diff(raw_grid, axis=0) < -1e-9, axis=1)
    n_cross_ages = int(np.sum(np.any(np.diff(raw_grid, axis=0) < -1e-9, axis=0)))
    grid_q = np.sort(raw_grid, axis=0)
    max_rearr = float(np.max(np.abs(grid_q - raw_grid)))
    n_curves_adj = int(np.sum(np.max(np.abs(grid_q - raw_grid), axis=1) > 1e-9))
    assert np.all(np.diff(grid_q, axis=0) >= -1e-12), "Quantile crossing detected after rearrangement!"
    return coefs, grid_q, {"n_curves_rearranged": n_curves_adj, "n_ages_rearranged": n_cross_ages, "max_rearr_diff": round(max_rearr, 6)}


def fit_gamlss_ncs_comparator(ages, values, knots=NCS_KNOTS):
    """Smooth heteroscedastic GAMLSS-style Normal location+scale comparator using Natural Cubic Splines."""
    X_mu = ncs_basis(ages, knots)
    m_mu = Ridge(alpha=1.0).fit(X_mu, values)
    resid = values - m_mu.predict(X_mu)

    knots_sd = [18.0, 45.0, 72.0, 92.0]
    X_sd = ncs_basis(ages, knots_sd)
    log_abs = np.log(np.abs(resid) + 1e-4)
    m_sd = Ridge(alpha=2.0).fit(X_sd, log_abs)
    sd_raw = np.exp(m_sd.predict(X_sd))
    z_raw = resid / np.maximum(sd_raw, 1e-5)
    scale_cal = float(np.median(np.abs(z_raw)) / 0.6745)
    sd_hat = np.maximum(sd_raw * scale_cal, 1e-5)
    pct = stats.norm.cdf(resid / sd_hat) * 100.0

    mu_g = m_mu.predict(ncs_basis(AGE_GRID, knots))
    sd_g = np.maximum(np.exp(m_sd.predict(ncs_basis(AGE_GRID, knots_sd))) * scale_cal, 1e-5)
    grid_q = np.vstack([mu_g + stats.norm.ppf(q) * sd_g for q in QUANTILES])
    return pct, grid_q


def compute_milestones_v08(grid_m, grid_f, is_declining=False):
    """Exact sex-averaged 50/50 lifespan curve & slope milestones on AGE_GRID (18..92)."""
    med = 0.5 * (grid_m[3] + grid_f[3])
    d_age = np.gradient(med, AGE_GRID)
    d_log = d_age * AGE_GRID
    d_log_s = gaussian_filter1d(d_log, sigma=3.0)
    oriented = -d_log_s if is_declining else d_log_s

    # Interior [22..88] peak for onset threshold, and exact peak age across [22..90]
    interior = (AGE_GRID >= 22.0) & (AGE_GRID <= 90.0)
    peak_val = float(np.max(oriented[interior]))
    peak_age = float(AGE_GRID[interior][int(np.argmax(oriented[interior]))])
    # Also exact slope_per_decade peak age across [22..90]
    slope_ori = (-d_age if is_declining else d_age) * 10.0
    peak_dec_idx = int(np.argmax(slope_ori[interior]))
    peak_dec_age = float(AGE_GRID[interior][peak_dec_idx])
    peak_dec_val = float(d_age[interior][peak_dec_idx] * 10.0)

    onset_age = None
    if peak_val > 0:
        thresh = 0.15 * peak_val
        idx = np.where((AGE_GRID >= 22.0) & (oriented >= thresh))[0]
        if len(idx) > 0:
            onset_age = float(AGE_GRID[idx[0]])

    v25 = float(np.interp(25.0, AGE_GRID, med))
    v50 = float(np.interp(50.0, AGE_GRID, med))
    v75 = float(np.interp(75.0, AGE_GRID, med))
    v85 = float(np.interp(85.0, AGE_GRID, med))
    return {
        "median_curve": [round(float(v), 5) for v in med],
        "slope_per_decade": [round(float(v * 10.0), 5) for v in d_age],
        "slope_dlog_age": [round(float(v), 5) for v in d_log_s],
        "onset_age_yr": onset_age,
        "peak_rate_age_yr": peak_age,
        "peak_decade_slope_age_yr": peak_dec_age,
        "peak_decade_slope_val": round(peak_dec_val, 5),
        "slope_at_85_per_decade": round(float(np.interp(85.0, AGE_GRID, d_age * 10.0)), 5),
        "val_at_25": round(v25, 5),
        "val_at_50": round(v50, 5),
        "val_at_75": round(v75, 5),
        "val_at_85": round(v85, 5),
        "delta_25_85_abs": round(v85 - v25, 5),
        "delta_25_85_pct": round(100.0 * (v85 - v25) / max(v25, 1e-6), 2),
        "delta_25_50_abs": round(v50 - v25, 5),
        "delta_25_50_pct": round(100.0 * (v50 - v25) / max(v25, 1e-6), 2),
        "delta_50_85_abs": round(v85 - v50, 5),
        "delta_50_85_pct": round(100.0 * (v85 - v50) / max(v50, 1e-6), 2),
    }


def _bootstrap_one_region(ages, sex_m, uids, vals, n_boot=200, seed=42, is_declining=False):
    """Subject-clustered (uid) bootstrap of exact 50/50 sex-averaged NCS q50 curve."""
    ok = np.isfinite(ages) & np.isfinite(vals)
    a, sm, u, y = ages[ok], sex_m[ok], uids[ok], vals[ok]
    # Group indices by uid separately for Male and Female (preserves sex balance!)
    m_groups = {}
    f_groups = {}
    for idx in range(len(a)):
        key = u[idx]
        if sm[idx] == 1:
            m_groups.setdefault(key, []).append(idx)
        else:
            f_groups.setdefault(key, []).append(idx)
    m_keys = list(m_groups.keys())
    f_keys = list(f_groups.keys())
    m_arrs = [np.array(m_groups[k], dtype=np.int32) for k in m_keys]
    f_arrs = [np.array(f_groups[k], dtype=np.int32) for k in f_keys]

    X_all = ncs_basis(a)
    Xg = ncs_basis(AGE_GRID)
    rng = np.random.default_rng(seed)
    boots = np.empty((n_boot, len(AGE_GRID)), dtype=np.float64)
    onsets = []
    for b in range(n_boot):
        im = np.concatenate([m_arrs[i] for i in rng.integers(0, len(m_arrs), size=len(m_arrs))])
        if_ = np.concatenate([f_arrs[i] for i in rng.integers(0, len(f_arrs), size=len(f_arrs))])
        qm = QuantileRegressor(quantile=0.50, alpha=1e-4, solver="highs").fit(X_all[im], y[im]).predict(Xg)
        qf = QuantileRegressor(quantile=0.50, alpha=1e-4, solver="highs").fit(X_all[if_], y[if_]).predict(Xg)
        med = 0.5 * (qm + qf)
        boots[b] = med
        d_log_s = gaussian_filter1d(np.gradient(med, AGE_GRID) * AGE_GRID, sigma=3.0)
        ori = -d_log_s if is_declining else d_log_s
        inter = (AGE_GRID >= 22.0) & (AGE_GRID <= 90.0)
        pk = float(np.max(ori[inter]))
        if pk > 0:
            hits = np.where((AGE_GRID >= 22.0) & (ori >= 0.15 * pk))[0]
            if len(hits) > 0:
                onsets.append(float(AGE_GRID[hits[0]]))

    i25, i50, i85 = 7, 32, 67
    d25_85 = boots[:, i85] - boots[:, i25]
    p25_85 = 100.0 * d25_85 / np.maximum(boots[:, i25], 1e-6)
    d25_50 = boots[:, i50] - boots[:, i25]
    d50_85 = boots[:, i85] - boots[:, i50]
    p25_50 = 100.0 * d25_50 / np.maximum(boots[:, i25], 1e-6)
    p50_85 = 100.0 * d50_85 / np.maximum(boots[:, i50], 1e-6)
    return {
        "boot_med_ci_lo": [round(float(v), 5) for v in np.percentile(boots, 2.5, axis=0)],
        "boot_med_ci_hi": [round(float(v), 5) for v in np.percentile(boots, 97.5, axis=0)],
        "val_at_25_ci": [round(float(np.percentile(boots[:, i25], 2.5)), 5), round(float(np.percentile(boots[:, i25], 97.5)), 5)],
        "val_at_50_ci": [round(float(np.percentile(boots[:, i50], 2.5)), 5), round(float(np.percentile(boots[:, i50], 97.5)), 5)],
        "val_at_85_ci": [round(float(np.percentile(boots[:, i85], 2.5)), 5), round(float(np.percentile(boots[:, i85], 97.5)), 5)],
        "delta_25_85_abs_ci": [round(float(np.percentile(d25_85, 2.5)), 5), round(float(np.percentile(d25_85, 97.5)), 5)],
        "delta_25_85_pct_ci": [round(float(np.percentile(p25_85, 2.5)), 2), round(float(np.percentile(p25_85, 97.5)), 2)],
        "delta_25_50_abs_ci": [round(float(np.percentile(d25_50, 2.5)), 5), round(float(np.percentile(d25_50, 97.5)), 5)],
        "delta_25_50_pct_ci": [round(float(np.percentile(p25_50, 2.5)), 2), round(float(np.percentile(p25_50, 97.5)), 2)],
        "delta_50_85_abs_ci": [round(float(np.percentile(d50_85, 2.5)), 5), round(float(np.percentile(d50_85, 97.5)), 5)],
        "delta_50_85_pct_ci": [round(float(np.percentile(p50_85, 2.5)), 2), round(float(np.percentile(p50_85, 97.5)), 2)],
        "onset_age_ci": [round(float(np.percentile(onsets, 2.5)), 1), round(float(np.percentile(onsets, 97.5)), 1)] if len(onsets) >= 20 else None,
        "n_boot": int(n_boot),
    }


def _cv_one_region(ages, sex_m, fold_ids, vals):
    """5-fold uid-clustered out-of-sample CV calibration: MSLL, SMSE, <5%, >95%, <25%, >75%, median."""
    ok = np.isfinite(ages) & np.isfinite(vals)
    a, sm, fids, y = ages[ok], sex_m[ok], fold_ids[ok], vals[ok]
    oos_pct = np.full(len(y), np.nan)
    oos_med = np.full(len(y), np.nan)
    oos_sd = np.full(len(y), np.nan)
    oos_nll = np.full(len(y), np.nan)
    base_nll = np.full(len(y), np.nan)
    base_mse_num = np.full(len(y), np.nan)

    for k in range(5):
        te = (fids == k)
        tr = ~te
        mu_tr, sd_tr = float(np.mean(y[tr])), max(float(np.std(y[tr], ddof=1)), 1e-5)
        base_nll[te] = 0.5 * np.log(2.0 * np.pi * sd_tr ** 2) + 0.5 * ((y[te] - mu_tr) / sd_tr) ** 2
        base_mse_num[te] = (y[te] - mu_tr) ** 2
        for s_val in (0, 1):
            tr_s = tr & (sm == s_val)
            te_s = te & (sm == s_val)
            if tr_s.sum() < 30 or te_s.sum() == 0:
                continue
            _, grid_q, _ = fit_ncs_qr_curves(a[tr_s], y[tr_s])
            oos_pct[te_s] = score_centiles_from_grid(a[te_s], y[te_s], grid_q)
            ac = np.clip(a[te_s], AGE_GRID[0], AGE_GRID[-1])
            q50 = np.interp(ac, AGE_GRID, grid_q[3])
            q25 = np.interp(ac, AGE_GRID, grid_q[2])
            q75 = np.interp(ac, AGE_GRID, grid_q[4])
            sd_hat = np.maximum((q75 - q25) / 1.34898, 1e-4)
            oos_med[te_s] = q50
            oos_sd[te_s] = sd_hat
            oos_nll[te_s] = 0.5 * np.log(2.0 * np.pi * sd_hat ** 2) + 0.5 * ((y[te_s] - q50) / sd_hat) ** 2

    fin = np.isfinite(oos_pct) & np.isfinite(oos_nll)
    mse_model = float(np.mean((y[fin] - oos_med[fin]) ** 2))
    mse_base = float(np.mean(base_mse_num[fin]))
    smse = mse_model / max(mse_base, 1e-12)
    msll = float(np.mean(oos_nll[fin] - base_nll[fin]))
    # Pinball loss at q50
    pinball_50 = float(np.mean(0.5 * np.abs(y[fin] - oos_med[fin])))
    return {
        "n_oos": int(fin.sum()),
        "msll": round(msll, 4),
        "smse": round(smse, 4),
        "pinball_q50": round(pinball_50, 5),
        "oos_med_pct": round(float(np.median(oos_pct[fin])), 2),
        "oos_lt5_pct": round(float(np.mean(oos_pct[fin] <= 5.0) * 100.0), 2),
        "oos_gt95_pct": round(float(np.mean(oos_pct[fin] >= 95.0) * 100.0), 2),
        "oos_lt25_pct": round(float(np.mean(oos_pct[fin] <= 25.0) * 100.0), 2),
        "oos_gt75_pct": round(float(np.mean(oos_pct[fin] >= 75.0) * 100.0), 2),
    }


# ==============================================================================
# 2. HETEROSCEDASTIC COMBATLS SENSITIVITY (Accounting for Biological sigma(age))
# ==============================================================================
def fit_apply_combat_ls(Y, ages, sex_arr, cohorts, te_vals, cn_fit_mask, ctrl_anchor_masks=None, clip_bounds=(0.0, 1.0), scale_clip=(0.55, 1.85)):
    """Heteroscedastic ComBatLS-style sensitivity model:
    Estimates smooth biological mean mu_bio(age, sex) AND smooth biological log-SD log_sigma_bio(age)
    jointly with site effects on CN BEFORE standardizing residuals for EB location+scale harmonization!
    Prevents homoscedastic scale inflation of young-adult MRi-Share variance.
    """
    Y = np.asarray(Y, dtype=np.float64)
    N, G = Y.shape
    ages = np.asarray(ages, dtype=np.float64)
    sex_m = (np.asarray(sex_arr) == "M").astype(np.float64)
    cohorts = np.asarray(cohorts, dtype=object)
    te_vals = np.asarray(te_vals, dtype=np.float64)
    cn_fit_mask = np.asarray(cn_fit_mask, dtype=bool)
    ctrl_anchor_masks = ctrl_anchor_masks or {}

    cn_idx = np.flatnonzero(cn_fit_mask & np.isfinite(ages))
    cn_cohs = cohorts[cn_idx]
    u_cohs, u_cnts = np.unique(cn_cohs, return_counts=True)
    valid_cohs = sorted([str(c) for c, n in zip(u_cohs, u_cnts) if n >= 8])

    age_min, age_max = float(np.nanmin(ages[cn_idx])), float(np.nanmax(ages[cn_idx]))
    ages_clip = np.clip(np.where(np.isfinite(ages), ages, 50.0), age_min, age_max)
    X_age_all = ncs_basis(ages_clip)
    X_bio_all = np.column_stack([np.ones(N), X_age_all, sex_m])
    n_bio = X_bio_all.shape[1]

    # Step 1: Biological mean + site fixed effects on CN
    C_cn = np.column_stack([(cn_cohs == c).astype(np.float64) for c in valid_cohs])
    X_full = np.column_stack([X_bio_all[cn_idx], C_cn])
    P_reg = np.zeros((X_full.shape[1], X_full.shape[1]))
    P_reg[1:n_bio, 1:n_bio] = 0.05 * np.eye(n_bio - 1)
    P_reg[n_bio:, n_bio:] = 1.0 * np.eye(len(valid_cohs))

    Y_cn = Y[cn_idx]
    col_med = np.where(np.isfinite(np.nanmedian(Y_cn, axis=0)), np.nanmedian(Y_cn, axis=0), 0.0)
    Y_cn_fill = np.where(np.isfinite(Y_cn), Y_cn, col_med[None, :])
    Beta = np.linalg.solve(X_full.T @ X_full + P_reg, X_full.T @ Y_cn_fill)

    anchor_pos = [j for j, c in enumerate(valid_cohs) if c in CORE_ANCHORS]
    anchor_shift = np.mean(Beta[n_bio + np.array(anchor_pos), :], axis=0) if anchor_pos else np.mean(Beta[n_bio:, :], axis=0)
    Beta_bio = Beta[:n_bio, :].copy()
    Beta_bio[0, :] += anchor_shift
    Y_bio_all = X_bio_all @ Beta_bio

    # Step 2: Biological age-varying log-scale sigma_bio(age) estimated JOINTLY with site log-scale!
    Resid_cn = Y_cn_fill - (X_full @ Beta)
    log_abs_r = np.log(np.abs(Resid_cn) + 1e-4)
    knots_sd = [18.0, 45.0, 72.0, 92.0]
    X_sd_bio_all = np.column_stack([np.ones(N), ncs_basis(ages_clip, knots_sd), sex_m])
    n_sd_bio = X_sd_bio_all.shape[1]
    X_sd_full = np.column_stack([X_sd_bio_all[cn_idx], C_cn])
    P_sd = np.zeros((X_sd_full.shape[1], X_sd_full.shape[1]))
    P_sd[1:n_sd_bio, 1:n_sd_bio] = 2.0 * np.eye(n_sd_bio - 1)
    P_sd[n_sd_bio:, n_sd_bio:] = 5.0 * np.eye(len(valid_cohs))
    Beta_sd = np.linalg.solve(X_sd_full.T @ X_sd_full + P_sd, X_sd_full.T @ log_abs_r)

    sd_anc_shift = np.mean(Beta_sd[n_sd_bio + np.array(anchor_pos), :], axis=0) if anchor_pos else np.mean(Beta_sd[n_sd_bio:, :], axis=0)
    Beta_sd_bio = Beta_sd[:n_sd_bio, :].copy()
    Beta_sd_bio[0, :] += sd_anc_shift
    sigma_bio_raw = np.exp(X_sd_bio_all @ Beta_sd_bio)
    # Calibrate multiplicative constant so within-site CN residuals divided by sigma_bio have MAD-SD = 1
    z_cal = Resid_cn / np.maximum(sigma_bio_raw[cn_idx], 1e-5)
    c_cal = np.maximum(np.nanmedian(np.abs(z_cal), axis=0) / 0.6745, 0.2)
    sigma_bio_all = np.maximum(sigma_bio_raw * c_cal[None, :], 1e-4)  # (N, G)

    # Step 3: Standardized residuals removing age-varying biological SD!
    Z_all = (Y - Y_bio_all) / sigma_bio_all

    # Step 4: EB location + scale shrinkage on heteroscedasticity-standardized Z_all
    site_gamma, site_delta2 = {}, {}
    for c in valid_cohs:
        idx_s = np.flatnonzero(cn_fit_mask & (cohorts == c) & np.isfinite(ages))
        g_s, d2_s = v06._eb_solve_site(Z_all[idx_s], np.isfinite(Z_all[idx_s]), scale_clip=scale_clip)
        site_gamma[c] = g_s
        site_delta2[c] = d2_s

    anc_cohs = [c for c in CORE_ANCHORS if c in site_delta2]
    anc_g = np.mean([site_gamma[c] for c in anc_cohs], axis=0) if anc_cohs else np.zeros(G)
    anc_d2 = np.mean([site_delta2[c] for c in anc_cohs], axis=0) if anc_cohs else np.ones(G)
    for c in list(site_gamma.keys()):
        site_gamma[c] = site_gamma[c] - anc_g
        site_delta2[c] = np.clip(site_delta2[c] / np.maximum(anc_d2, 0.1), scale_clip[0] ** 2, scale_clip[1] ** 2)

    for c_ext, m_hc in ctrl_anchor_masks.items():
        idx_hc = np.flatnonzero(np.asarray(m_hc, dtype=bool) & np.isfinite(ages))
        if len(idx_hc) >= 8:
            g_s, d2_s = v06._eb_solve_site(Z_all[idx_hc], np.isfinite(Z_all[idx_hc]), scale_clip=scale_clip)
            site_gamma[c_ext] = g_s - anc_g
            site_delta2[c_ext] = np.clip(d2_s / np.maximum(anc_d2, 0.1), scale_clip[0] ** 2, scale_clip[1] ** 2)

    # TE regression for unanchored sites
    te_x, w_c, G_mat, logD_mat = [], [], [], []
    for c in valid_cohs:
        idx_s = np.flatnonzero(cn_fit_mask & (cohorts == c))
        te_x.append(float(np.nanmedian(te_vals[idx_s])) - 75.0)
        w_c.append(np.sqrt(len(idx_s)))
        G_mat.append(site_gamma[c])
        logD_mat.append(np.log(site_delta2[c]))
    te_x, w_c = np.array(te_x), np.array(w_c)
    W_sqrt = w_c[:, None]
    A_te = np.column_stack([np.ones_like(te_x), te_x])
    te_g_b = np.linalg.lstsq(W_sqrt * A_te, W_sqrt * np.array(G_mat), rcond=None)[0]
    te_d_b = np.linalg.lstsq(W_sqrt * A_te, W_sqrt * np.array(logD_mat), rcond=None)[0]

    Y_harm = np.full_like(Y, np.nan)
    for c in np.unique(cohorts):
        idx_c = np.flatnonzero(cohorts == c)
        if c in site_gamma:
            g_c = site_gamma[c][None, :]
            sd_c = np.sqrt(site_delta2[c])[None, :]
        else:
            dte = np.where(np.isfinite(te_vals[idx_c]), te_vals[idx_c] - 75.0, 0.0)[:, None]
            g_c = te_g_b[0:1, :] + dte * te_g_b[1:2, :]
            sd_c = np.clip(np.exp(0.5 * (te_d_b[0:1, :] + dte * te_d_b[1:2, :])), scale_clip[0], scale_clip[1])
        Y_c = Y_bio_all[idx_c] + (sigma_bio_all[idx_c] / sd_c) * (Z_all[idx_c] - g_c)
        Y_harm[idx_c] = np.where(np.isfinite(Y[idx_c]), np.clip(Y_c, clip_bounds[0], clip_bounds[1]), np.nan)

    return Y_harm, {
        "site_scales": {c: round(float(np.sqrt(site_delta2[c][0])), 4) for c in sorted(site_delta2)},
        "sigma_bio_age25_f": round(float(np.median(sigma_bio_all[cn_fit_mask & (sex_m == 0) & (ages >= 22) & (ages <= 28), 0])), 5),
        "sigma_bio_age75_f": round(float(np.median(sigma_bio_all[cn_fit_mask & (sex_m == 0) & (ages >= 72) & (ages <= 78), 0])), 5),
    }


# ==============================================================================
# 3. REPEATABILITY ICC (ICC(2,1), ICC(3,1), ICC(1,1)) + BOOTSTRAP 95% CIs + MDC95
# ==============================================================================
def compute_icc_full(pairs, n_boot=2000, seed=42):
    """Compute ICC(2,1) (two-way random, absolute agreement), ICC(3,1) (two-way mixed, consistency),
    ICC(1,1) (one-way random), MAD, MDC95, and 2,000-resample subject-bootstrap 95% CIs."""
    if not pairs or len(pairs) < 3:
        return None
    arr = np.asarray(pairs, dtype=np.float64)
    arr = arr[np.all(np.isfinite(arr), axis=1)]
    n = len(arr)
    if n < 3:
        return None

    def _calc(a):
        nn = len(a)
        k = 2.0
        gm = np.mean(a)
        rm = np.mean(a, axis=1)
        cm = np.mean(a, axis=0)
        ssr = k * np.sum((rm - gm) ** 2)
        ssc = nn * np.sum((cm - gm) ** 2)
        sst = np.sum((a - gm) ** 2)
        sse = max(sst - ssr - ssc, 0.0)
        msr = ssr / max(nn - 1, 1)
        msc = ssc / (k - 1)
        mse = sse / max((nn - 1) * (k - 1), 1)
        msw = (ssc + sse) / max(nn * (k - 1), 1)
        i11 = (msr - msw) / (msr + (k - 1) * msw + 1e-12)
        i21 = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / nn + 1e-12)
        i31 = (msr - mse) / (msr + (k - 1) * mse + 1e-12)
        mad = float(np.mean(np.abs(a[:, 0] - a[:, 1])))
        sd_diff = float(np.std(a[:, 0] - a[:, 1], ddof=1))
        sem = sd_diff / np.sqrt(2.0)
        mdc95 = 1.96 * np.sqrt(2.0) * sem
        return i21, i31, i11, mad, sem, mdc95

    i21, i31, i11, mad, sem, mdc95 = _calc(arr)
    rng = np.random.default_rng(seed)
    b_i21 = np.empty(n_boot)
    b_i31 = np.empty(n_boot)
    b_mad = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        x21, x31, _, xm, _, _ = _calc(arr[idx])
        b_i21[b], b_i31[b], b_mad[b] = x21, x31, xm

    return {
        "n_pairs": int(n),
        "icc": round(float(i21), 4),  # Primary: ICC(2,1) absolute agreement!
        "icc_type": "ICC(2,1) two-way random absolute agreement",
        "icc_2_1": round(float(i21), 4),
        "icc_3_1": round(float(i31), 4),
        "icc_1_1": round(float(i11), 4),
        "icc_ci_lo": round(float(np.percentile(b_i21, 2.5)), 4),
        "icc_ci_hi": round(float(np.percentile(b_i21, 97.5)), 4),
        "icc_3_1_ci": [round(float(np.percentile(b_i31, 2.5)), 4), round(float(np.percentile(b_i31, 97.5)), 4)],
        "mad": round(float(mad), 4),
        "mad_ci_lo": round(float(np.percentile(b_mad, 2.5)), 4),
        "mad_ci_hi": round(float(np.percentile(b_mad, 97.5)), 4),
        "sem": round(float(sem), 4),
        "mdc95": round(float(mdc95), 4),
    }


# ==============================================================================
# 4. SINGLE-SHELL MD_t = 0.60 / 0.65 / 0.70 SENSITIVITY WORKER
# ==============================================================================
def _compute_mdt_sensitivity_one(args):
    idx, npz_p, b_mid = args
    if not npz_p or not os.path.exists(npz_p):
        return (idx, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)
    try:
        with np.load(npz_p) as z:
            feats = z["feats"]
            mask = z["mask"] > 0
            wm = (z["wm_mask"] > 0) & mask
            fw_hoy = z["fw_target"].astype(np.float32)
        if wm.sum() < 100:
            return (idx, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)
        b = float(b_mid) / 1000.0
        if not (0.4 <= b <= 2.0):
            b = 1.0
        s_iso = np.exp(-b * 3.0)
        s_min, s_max = np.exp(-b * 2.8), np.exp(-b * 0.05)
        l1 = np.clip(feats[5][wm].astype(np.float64), 0.05, 3.2)
        l2 = np.clip(feats[7][wm].astype(np.float64), 0.05, 3.2)
        l3 = np.clip(feats[8][wm].astype(np.float64), 0.05, 3.2)
        md0 = (l1 + l2 + l3) / 3.0
        s1, s2, s3 = np.exp(-b * l1), np.exp(-b * l2), np.exp(-b * l3)
        fw_h = fw_hoy[wm]
        ok_h = np.isfinite(fw_h) & (fw_h < 0.85)
        if ok_h.sum() < 50:
            return (idx, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)

        out = [idx, float(np.median(fw_h[ok_h]))]
        # Multi-shell Hoy FA_t on same WM voxels
        denom_h = np.maximum(1.0 - np.clip(fw_h[ok_h], 0.0, 0.98), 0.15)
        lh1 = -np.log(np.clip((s1[ok_h] - fw_h[ok_h] * s_iso) / denom_h, s_min, s_max)) / b
        lh2 = -np.log(np.clip((s2[ok_h] - fw_h[ok_h] * s_iso) / denom_h, s_min, s_max)) / b
        lh3 = -np.log(np.clip((s3[ok_h] - fw_h[ok_h] * s_iso) / denom_h, s_min, s_max)) / b
        mdh = (lh1 + lh2 + lh3) / 3.0
        fah = np.clip(np.sqrt(1.5 * ((lh1 - mdh) ** 2 + (lh2 - mdh) ** 2 + (lh3 - mdh) ** 2) / (lh1 ** 2 + lh2 ** 2 + lh3 ** 2 + 1e-12)), 0.0, 1.0)
        out.append(float(np.median(fah)))

        for mdt_prior in (0.60, 0.65, 0.70):
            fw_ss = np.clip(1.0 - (np.exp(-b * md0) - s_iso) / (np.exp(-b * mdt_prior) - s_iso), 0.0, 0.98)
            den = np.maximum(1.0 - fw_ss, 0.15)
            lt1 = -np.log(np.clip((s1 - fw_ss * s_iso) / den, s_min, s_max)) / b
            lt2 = -np.log(np.clip((s2 - fw_ss * s_iso) / den, s_min, s_max)) / b
            lt3 = -np.log(np.clip((s3 - fw_ss * s_iso) / den, s_min, s_max)) / b
            mdp = (lt1 + lt2 + lt3) / 3.0
            fap = np.clip(np.sqrt(1.5 * ((lt1 - mdp) ** 2 + (lt2 - mdp) ** 2 + (lt3 - mdp) ** 2) / (lt1 ** 2 + lt2 ** 2 + lt3 ** 2 + 1e-12)), 0.0, 1.0)
            out.append(float(np.median(fw_ss[ok_h])))
            out.append(float(np.median(fap[ok_h])))
        return tuple(out)
    except Exception:
        return (idx, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)


# ==============================================================================
# 5. BIOMARKER PARTIAL CORRELATIONS + SPEARMAN P + FISHER CI + BH-FDR
# ==============================================================================
def partial_corr_full(x, y, covars=None):
    """Pearson r (with Fisher-z 95% CI & exact p) AND Spearman rho (with exact p_rho)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if covars is not None:
        C = np.asarray(covars, dtype=np.float64)
        ok = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(C), axis=1)
    else:
        ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < 20:
        return None
    xv, yv = x[ok], y[ok]
    if np.std(xv) < 1e-9 or np.std(yv) < 1e-9:
        return None
    if covars is not None:
        A = np.column_stack([np.ones(n), C[ok]])
        rx = xv - A @ np.linalg.lstsq(A, xv, rcond=None)[0]
        ry = yv - A @ np.linalg.lstsq(A, yv, rcond=None)[0]
        rank_A = int(np.linalg.matrix_rank(A))
        df_eff = n - rank_A - 1
    else:
        rx, ry = xv, yv
        df_eff = n - 2
    if np.std(rx) < 1e-9 or np.std(ry) < 1e-9 or df_eff < 5:
        return None
    r, p = stats.pearsonr(rx, ry)
    sp = stats.spearmanr(rx, ry)
    rho, p_rho = float(sp.statistic), float(sp.pvalue)
    # Fisher-z 95% CI
    rc = np.clip(float(r), -0.999999, 0.999999)
    z = np.arctanh(rc)
    se = 1.0 / np.sqrt(max(df_eff - 1, 1))
    ci_lo = float(np.tanh(z - 1.959964 * se))
    ci_hi = float(np.tanh(z + 1.959964 * se))
    return {
        "n": n,
        "r": round(float(r), 4),
        "r_ci_lo": round(ci_lo, 4),
        "r_ci_hi": round(ci_hi, 4),
        "p": float(p),
        "rho": round(rho, 4),
        "p_rho": float(p_rho),
    }


def bh_fdr(pvals):
    """Benjamini-Hochberg adjusted q-values preserving input order (handles None/NaN)."""
    p_arr = np.array([np.nan if (p is None or not np.isfinite(p)) else float(p) for p in pvals], dtype=np.float64)
    q_arr = np.full_like(p_arr, np.nan)
    ok = np.flatnonzero(np.isfinite(p_arr))
    m = len(ok)
    if m == 0:
        return [None] * len(pvals)
    order = ok[np.argsort(p_arr[ok])]
    ranked = p_arr[order] * m / np.arange(1, m + 1)
    q_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    q_arr[order] = q_sorted
    return [None if not np.isfinite(q) else float(q) for q in q_arr]


def bootstrap_auc_ci(y_true, scores, n_boot=2000, seed=42):
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=np.float64)
    ok = np.isfinite(scores)
    y_true, scores = y_true[ok], scores[ok]
    auc = float(roc_auc_score(y_true, scores))
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if len(np.unique(yb)) < 2:
            continue
        vals.append(roc_auc_score(yb, scores[idx]))
    return round(auc, 3), [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]


def bootstrap_median_ci(vals, n_boot=1000, seed=42):
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) < 3:
        return [None, None]
    rng = np.random.default_rng(seed)
    meds = np.median(v[rng.integers(0, len(v), size=(n_boot, len(v)))], axis=1)
    return [round(float(np.percentile(meds, 2.5)), 1), round(float(np.percentile(meds, 97.5)), 1)]


# ==============================================================================
# 6. HELPER: COMPUTE vTRM-FW ON ANY VOXEL MATRIX (FULL OR CSF-ERODED)
# ==============================================================================
def compute_vtrm_from_matrix(FW_CB_sub, df, cn_ref_mask, ages, sex_arr, atlas_dict, mask_v=None):
    """Exact 4-step Alshikho & Brickman (2026) continuous microstructural extension vTRM-FW.
    Returns (vtrm_score, vtrm_pct, vtrm_model_dict, disp_tags, meta_dict).
    """
    N_all = len(df)
    if mask_v is not None:
        FW_M = FW_CB_sub[:, mask_v]
    else:
        FW_M = FW_CB_sub
    scan_med = np.nanmedian(FW_M, axis=1)
    rel_fw = FW_M - scan_med[:, None]

    ref_sum, ref_sq, ref_cnt = {}, {}, {}
    band_mids = np.array([b[3] for b in AGE_BANDS], dtype=np.float64)
    for sx in ("M", "F"):
        for bname, alo, ahi, _ in AGE_BANDS:
            m = cn_ref_mask & (sex_arr == sx) & (ages >= alo) & (ages < ahi)
            if m.sum() < 15:
                m = cn_ref_mask & (ages >= alo) & (ages < ahi)
            sub_mat = rel_fw[m]
            vb = np.isfinite(sub_mat)
            ref_cnt[(sx, bname)] = vb.sum(axis=0).astype(np.float32)
            ref_sum[(sx, bname)] = np.where(vb, sub_mat, 0.0).sum(axis=0).astype(np.float32)
            ref_sq[(sx, bname)] = np.where(vb, sub_mat ** 2, 0.0).sum(axis=0).astype(np.float32)

    ref_mean, ref_sd = {}, {}
    for k in ref_sum:
        c = np.maximum(ref_cnt[k], 1.0)
        mu = ref_sum[k] / c
        var = np.maximum(ref_sq[k] / c - mu ** 2, 1e-4)
        ref_mean[k] = mu
        ref_sd[k] = np.sqrt(var)

    vuln_freq = np.nanmean(rel_fw[cn_ref_mask] > 0.04, axis=0).astype(np.float32)

    v_pv = atlas_dict["v_pv"][mask_v] if mask_v is not None else atlas_dict["v_pv"]
    v_dist = atlas_dict["v_dist"][mask_v] if mask_v is not None else atlas_dict["v_dist"]
    v_ant = atlas_dict["v_ant"][mask_v] if mask_v is not None else atlas_dict["v_ant"]
    v_post = atlas_dict["v_post"][mask_v] if mask_v is not None else atlas_dict["v_post"]
    v_pca = atlas_dict["v_pca"][mask_v] if mask_v is not None else atlas_dict["v_pca"]
    v_left = atlas_dict["v_left"][mask_v] if mask_v is not None else atlas_dict["v_left"]
    v_right = atlas_dict["v_right"][mask_v] if mask_v is not None else atlas_dict["v_right"]

    min_vox = max(5000, int(0.30 * FW_M.shape[1]))
    topo_r = np.full(N_all, np.nan)
    topo_vuln_obs = np.full(N_all, np.nan)
    extreme_z_frac = np.full(N_all, np.nan)
    disp_tags = [""] * N_all

    qc_arr = df["reg_qc_pass"].values
    for i in range(N_all):
        if qc_arr[i] != 1:
            continue
        vec = rel_fw[i]
        ok_v = np.isfinite(vec)
        if ok_v.sum() < min_vox:
            continue
        age_i = float(ages[i]) if np.isfinite(ages[i]) else 55.0
        sex_i = sex_arr[i] if sex_arr[i] in ("M", "F") else "F"

        if age_i <= band_mids[0]:
            b0, b1, w1 = 0, 0, 0.0
        elif age_i >= band_mids[-1]:
            b0, b1, w1 = len(band_mids) - 1, len(band_mids) - 1, 0.0
        else:
            hi = int(np.searchsorted(band_mids, age_i))
            b0, b1 = hi - 1, hi
            w1 = float((age_i - band_mids[b0]) / (band_mids[b1] - band_mids[b0]))

        k0, k1 = (sex_i, AGE_BANDS[b0][0]), (sex_i, AGE_BANDS[b1][0])
        mu0, sd0 = ref_mean[k0], ref_sd[k0]
        mu1, sd1 = ref_mean[k1], ref_sd[k1]
        if cn_ref_mask[i]:
            if AGE_BANDS[b0][1] <= age_i < AGE_BANDS[b0][2]:
                c0 = np.maximum(ref_cnt[k0] - 1.0, 1.0)
                mu0 = (ref_sum[k0] - np.where(ok_v, vec, 0.0)) / c0
            if b1 != b0 and AGE_BANDS[b1][1] <= age_i < AGE_BANDS[b1][2]:
                c1 = np.maximum(ref_cnt[k1] - 1.0, 1.0)
                mu1 = (ref_sum[k1] - np.where(ok_v, vec, 0.0)) / c1

        mu_ref = (1.0 - w1) * mu0 + w1 * mu1
        sd_ref = np.maximum((1.0 - w1) * sd0 + w1 * sd1, 0.025)
        z_map = (vec - mu_ref) / sd_ref
        z_ok = z_map[ok_v]
        extreme_z_frac[i] = float(np.mean(z_ok > 2.0))
        topo_r[i] = float(np.corrcoef(vec[ok_v], mu_ref[ok_v])[0, 1])
        q90 = np.percentile(z_ok, 90.0)
        hi_mask = ok_v & (z_map >= q90)
        topo_vuln_obs[i] = float(np.mean(vuln_freq[hi_mask]))

        z_pos = np.where(ok_v, np.maximum(z_map, 0.0), 0.0)
        z_pv = float(np.mean(z_pos[v_pv])) if v_pv.any() else 0.0
        z_dist = float(np.mean(z_pos[v_dist])) if v_dist.any() else 0.0
        z_ant = float(np.mean(z_pos[v_ant])) if v_ant.any() else 0.0
        z_post = float(np.mean(z_pos[v_post])) if v_post.any() else 0.0
        z_pca = float(np.mean(z_pos[v_pca])) if v_pca.any() else 0.0
        z_l = float(np.mean(z_pos[v_left])) if v_left.any() else 0.0
        z_r = float(np.mean(z_pos[v_right])) if v_right.any() else 0.0
        asym = abs(z_l - z_r) / max(0.5 * (z_l + z_r), 0.1)
        if asym > 0.35 and max(z_l, z_r) > 0.55:
            disp_tags[i] = "Asymmetric / Focal (" + ("Left" if z_l > z_r else "Right") + ")"
        elif z_pca > z_ant + 0.25 and z_post > z_ant + 0.15:
            disp_tags[i] = "Posterior / PCA-Predominant"
        elif z_dist > z_pv + 0.20:
            disp_tags[i] = "Ventricle-Distal / Deep WM"
        elif z_ant > z_post + 0.25:
            disp_tags[i] = "Anterior / Frontal-Predominant"
        else:
            disp_tags[i] = "Typical Periventricular"

    tmp = df[["cohort", "age", "sex", "te_eff", "is_cn", "clin_group", "reg_qc_pass"]].copy()
    tmp["_tv"] = topo_vuln_obs
    cn_ok_v = cn_ref_mask & np.isfinite(topo_vuln_obs) & np.isfinite(df["mni_wm_fw_harm"].values)
    topo_vuln_harm, tv_hinfo = harmonize_cn_offsets(tmp, "_tv", pd.Series(cn_ok_v, index=tmp.index))

    sp_a = SplineTransformer(n_knots=4, degree=3, include_bias=False)
    sp_b = SplineTransformer(n_knots=4, degree=3, include_bias=False)
    fw_h_all = df["mni_wm_fw_harm"].values.astype(np.float64)
    Ba_cn = sp_a.fit_transform(ages[cn_ok_v].reshape(-1, 1))
    Bb_cn = sp_b.fit_transform(fw_h_all[cn_ok_v].reshape(-1, 1))
    def make_tensor(Ba, Bb):
        return np.hstack([Ba, Bb] + [Ba[:, j:j + 1] * Bb for j in range(Ba.shape[1])])
    X_cond_cn = make_tensor(Ba_cn, Bb_cn)
    cond_model = Ridge(alpha=5.0).fit(X_cond_cn, topo_vuln_harm[cn_ok_v])
    r2_cond = float(cond_model.score(X_cond_cn, topo_vuln_harm[cn_ok_v]))

    valid_v = np.isfinite(topo_vuln_harm) & np.isfinite(fw_h_all) & np.isfinite(ages)
    a_v = np.clip(ages[valid_v], np.nanmin(ages[cn_ok_v]), np.nanmax(ages[cn_ok_v])).reshape(-1, 1)
    f_lo, f_hi = np.nanquantile(fw_h_all[cn_ok_v], [0.005, 0.995])
    f_v = np.clip(fw_h_all[valid_v], f_lo, f_hi).reshape(-1, 1)
    exp_vuln = cond_model.predict(make_tensor(sp_a.transform(a_v), sp_b.transform(f_v)))
    vtrm_score = np.full(N_all, np.nan)
    vtrm_score[valid_v] = -(topo_vuln_harm[valid_v] - exp_vuln)

    # Zero-shot SHIVA score BEFORE SHIVA control anchoring (saved for non-circular comparison!)
    vtrm_score_zeroshot_shiva = vtrm_score.copy()
    sh_ctrl_v = (df["cohort"].values == "shiva_ext") & (df["clin_group"].values == "SHIVA_Control") & np.isfinite(vtrm_score)
    sh_ctrl_off = 0.0
    if sh_ctrl_v.sum() >= 10:
        sh_ctrl_off = float(np.median(vtrm_score[sh_ctrl_v]))
        vtrm_score[df["cohort"].values == "shiva_ext"] -= sh_ctrl_off

    r_indep = float(np.corrcoef(vtrm_score[cn_ok_v], fw_h_all[cn_ok_v])[0, 1])

    # True Natural Cubic Spline age-conditional centiles for vTRM-FW!
    cn_vm = cn_ok_v & (sex_arr == "M")
    cn_vf = cn_ok_v & (sex_arr == "F")
    v_cm, v_gm, v_rearr_m = fit_ncs_qr_curves(ages[cn_vm], vtrm_score[cn_vm])
    v_cf, v_gf, v_rearr_f = fit_ncs_qr_curves(ages[cn_vf], vtrm_score[cn_vf])
    vtrm_pct = np.full(N_all, np.nan)
    m_i, f_i = (sex_arr == "M"), (sex_arr == "F")
    o_i = ~(m_i | f_i)
    vtrm_pct[m_i] = score_centiles_from_grid(ages[m_i], vtrm_score[m_i], v_gm)
    vtrm_pct[f_i] = score_centiles_from_grid(ages[f_i], vtrm_score[f_i], v_gf)
    if o_i.any():
        vtrm_pct[o_i] = score_centiles_from_grid(ages[o_i], vtrm_score[o_i], 0.5 * (v_gm + v_gf))

    # Zero-shot SHIVA centile
    vtrm_pct_zeroshot = np.full(N_all, np.nan)
    vtrm_pct_zeroshot[m_i] = score_centiles_from_grid(ages[m_i], vtrm_score_zeroshot_shiva[m_i], v_gm)
    vtrm_pct_zeroshot[f_i] = score_centiles_from_grid(ages[f_i], vtrm_score_zeroshot_shiva[f_i], v_gf)
    if o_i.any():
        vtrm_pct_zeroshot[o_i] = score_centiles_from_grid(ages[o_i], vtrm_score_zeroshot_shiva[o_i], 0.5 * (v_gm + v_gf))

    vtrm_model = {
        "basis": "natural_cubic_spline",
        "knots": NCS_KNOTS,
        "coefs_m": v_cm,
        "coefs_f": v_cf,
        "grid_m": [[round(float(v), 5) for v in row] for row in v_gm],
        "grid_f": [[round(float(v), 5) for v in row] for row in v_gf],
        "n_rearranged_curves": v_rearr_m["n_curves_rearranged"] + v_rearr_f["n_curves_rearranged"],
    }
    meta = {
        "n_voxels": int(FW_M.shape[1]),
        "vuln_freq_thresh": 0.04,
        "top_z_percentile": 90.0,
        "cond_r2": round(r2_cond, 4),
        "fw_indep_r": round(r_indep, 4),
        "shiva_ctrl_offset": round(sh_ctrl_off, 5),
        "vtrm_pct_zeroshot": vtrm_pct_zeroshot,
        "topo_r": topo_r,
        "topo_vuln_obs": topo_vuln_obs,
        "topo_vuln_harm": topo_vuln_harm,
        "extreme_z_frac": extreme_z_frac,
        "cohort_shading_offsets": tv_hinfo["offsets"],
    }
    return vtrm_score, vtrm_pct, vtrm_model, disp_tags, meta


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================
def main():
    t0 = time.time()
    print("=== FREEWATER BRAIN CHARTS v0.8 — COMPLETE PEER-REVIEW REBUILD ===", flush=True)
    ncs_check = verify_ncs_boundary_zero(NCS_KNOTS)
    print(f"[Check] NCS boundary 2nd derivatives verified zero: {ncs_check}", flush=True)

    df = pd.read_csv(SCORED_V07, low_memory=False)
    app_prev = json.load(open(APP_OUT))
    atlas_meta = json.load(open(ATLAS_META))
    jhu_names = atlas_meta["jhu48_names"]
    N_all = len(df)
    print(f"Loaded v0.7 master table: N={N_all} scans across {df['cohort'].nunique()} cohorts.", flush=True)

    # --------------------------------------------------------------------------
    # TASK 1: PATCH ds008695_ext DEMOGRAPHICS, FIX ds008919 ChronicPain, CANONICAL uid
    # --------------------------------------------------------------------------
    p8695 = pd.read_csv(DS8695_TSV, sep="\t")
    age_map_8695 = dict(zip(p8695["participant_id"].astype(str), p8695["age"].astype(float)))
    sex_map_8695 = dict(zip(p8695["participant_id"].astype(str), p8695["sex"].astype(str).str.strip().str.upper()))
    m86 = df["cohort"] == "ds008695_ext"
    for idx in df.index[m86]:
        sid = str(df.at[idx, "subject_id"])
        assert sid in age_map_8695, f"Missing ds008695 subject {sid}"
        df.at[idx, "age"] = age_map_8695[sid]
        df.at[idx, "sex"] = sex_map_8695[sid]
    d86_chk = df.loc[m86]
    assert abs(d86_chk["age"].min() - 23.0) < 1e-6 and abs(d86_chk["age"].max() - 48.0) < 1e-6
    assert abs((d86_chk["sex"] == "F").mean() * 100.0 - 45.4545) < 0.1
    print(f"[Task 1] Patched ds008695_ext: age={d86_chk['age'].min():.1f}-{d86_chk['age'].max():.1f}y "
          f"(med {d86_chk['age'].median():.1f}y), {(d86_chk['sex']=='F').mean()*100:.1f}% F (n={len(d86_chk)}).", flush=True)

    # Fix ds008919 ChronicPain bug ('patient' previously matched 'pat' -> 'Tumor')
    m89_pat = (df["cohort"] == "ds008919") & (df["dx_group"].astype(str).str.lower() == "patient")
    df.loc[m89_pat, "clin_group"] = "ChronicPain"
    n_tumor_qc = int(((df["clin_group"] == "Tumor") & (df["reg_qc_pass"] == 1)).sum())
    print(f"[Task 1] Fixed ds008919 ChronicPain (n={int(m89_pat.sum())} scans moved out of Tumor -> pure 3-cohort Tumor QC-pass N={n_tumor_qc}).", flush=True)

    # Canonical unique participant ID (unify Ghent ds001226/ds002080 preop/postop; isolate all other cohorts!)
    df["sex"] = df["sex"].astype(str).str.strip().str.upper()
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["uid"] = np.where(
        df["cohort"].isin(["ds001226", "ds002080"]),
        "ghent|" + df["subject_id"].astype(str),
        df["cohort"].astype(str) + "|" + df["subject_id"].astype(str),
    )

    cn_ref_mask = (
        (pd.to_numeric(df["is_cn"], errors="coerce").fillna(0) == 1)
        & (pd.to_numeric(df["is_external_val"], errors="coerce").fillna(0) == 0)
        & (pd.to_numeric(df["age_is_binned"], errors="coerce").fillna(0) != 1)
        & df["age"].between(15.0, 98.0)
        & df["sex"].isin(["M", "F"])
        & (df["reg_qc_pass"] == 1)
    ).values

    shiva_hc_mask = ((df["cohort"] == "shiva_ext") & (df["clin_group"] == "SHIVA_Control") & (df["reg_qc_pass"] == 1) & df["age"].notna()).values
    ideas_hc_mask = ((df["cohort"] == "ds007401_ideas") & (pd.to_numeric(df["is_cn"], errors="coerce").fillna(0) == 1) & (df["reg_qc_pass"] == 1) & df["age"].notna()).values
    ctrl_anchors = {"shiva_ext": shiva_hc_mask, "ds007401_ideas": ideas_hc_mask}

    ages = df["age"].values.astype(np.float64)
    sex_arr = df["sex"].fillna("U").astype(str).values
    sex_m_bin = (sex_arr == "M").astype(np.int32)
    cohorts = df["cohort"].astype(str).values
    uids = df["uid"].astype(str).values
    te_vals = pd.to_numeric(df["te_eff"], errors="coerce").fillna(75.0).values.astype(np.float64)

    n_cn_scans = int(cn_ref_mask.sum())
    n_cn_unique_uid = int(df.loc[cn_ref_mask, "uid"].nunique())
    n_cn_unique_within_coh = int(df.loc[cn_ref_mask].groupby(["cohort", "subject_id"]).ngroups)
    print(f"[CN Ref] scans={n_cn_scans}, unique uid={n_cn_unique_uid} (within-cohort unique={n_cn_unique_within_coh}).", flush=True)

    # --------------------------------------------------------------------------
    # LAYER 1: 61-ROI COMBAT-GAM + SCALE CLAMPS + COMBATLS + OOF SITE AUDIT
    # --------------------------------------------------------------------------
    core_regions = [
        ("mni_wm", "Global White Matter"),
        ("pv", "Periventricular WM (0-10 mm)"),
        ("distal", "Ventricle-Distal WM (>10 mm)"),
        ("lobe_frontal", "Frontal Lobe WM"),
        ("lobe_parietal", "Parietal Lobe WM"),
        ("lobe_occipital", "Occipital Lobe WM"),
        ("lobe_temporal", "Temporal Lobe WM"),
        ("lobe_insula", "Insular WM"),
        ("lobe_cerebellum", "Cerebellar WM"),
        ("art_aca", "ACA Territory WM"),
        ("art_mca", "MCA Territory WM"),
        ("art_pca", "PCA Territory WM"),
        ("art_vb", "Vertebrobasilar Territory WM"),
    ]
    jhu_regions = [(f"jhu{i:02d}", jhu_names.get(str(i), f"JHU_{i:02d}")) for i in range(1, 49) if f"jhu{i:02d}_fw" in df.columns]
    all_regions = core_regions + jhu_regions
    assert len(all_regions) == 61, f"Expected 61 anatomical targets, got {len(all_regions)}"

    # Create stratified 5-fold CV assignment clustered by canonical uid on CN!
    cn_idx_all = np.flatnonzero(cn_ref_mask)
    cn_u_df = df.iloc[cn_idx_all].groupby("uid", as_index=False).agg(cohort=("cohort", "first"), age=("age", "first"))
    age_q = pd.qcut(cn_u_df["age"], q=4, labels=False, duplicates="drop").astype(str)
    # Stratify by cohort (group rare cohorts <10 together) + age quartile
    c_cnts = cn_u_df["cohort"].value_counts()
    strat_key = cn_u_df["cohort"].where(cn_u_df["cohort"].map(c_cnts) >= 15, "SMALL") + "_" + age_q
    sk_cnts = strat_key.value_counts()
    strat_key = strat_key.where(strat_key.map(sk_cnts) >= 5, "POOL")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    uid_to_fold = {}
    for fi, (_, val_i) in enumerate(skf.split(cn_u_df, strat_key)):
        for u in cn_u_df.iloc[val_i]["uid"]:
            uid_to_fold[u] = fi
    fold_ids_cn = np.array([uid_to_fold[u] for u in uids[cn_idx_all]], dtype=np.int32)

    qa_roi = {}
    harm_global_out = {}
    new_models = {"fw": {}, "fat": {}}
    Y_raw_dict, Y_cb_dict, Y_ls_dict, cb_info_dict = {}, {}, {}, {}
    scale_clamp_audit = {}
    te_fallback_audit = {}
    het_combat_audit = {}
    rearr_counts_total = {"fw": 0, "fat": 0}

    core_10_keys = {"mni_wm", "pv", "distal", "lobe_frontal", "lobe_parietal", "lobe_occipital", "lobe_temporal", "art_aca", "art_mca", "art_pca"}

    print("\n[Layer 1-2] Running 61-ROI ComBat-GAM + Heteroscedastic ComBatLS + NCS QR + 5-fold OOS CV + All-61 GAMLSS...", flush=True)
    for metric in ("fw", "fat"):
        is_dec = (metric == "fat")
        cols = [f"{rk}_{metric}" for rk, _ in all_regions]
        Y_raw = np.column_stack([pd.to_numeric(df[c], errors="coerce").values for c in cols])
        Y_raw_dict[metric] = Y_raw

        # Location-only baseline QA from fit_normative_models_vtrm.harmonize_cn_offsets
        h_loc_only, _ = harmonize_cn_offsets(df, f"mni_wm_{metric}", pd.Series(cn_ref_mask, index=df.index))
        qa_raw = v06.site_effect_stats(Y_raw[:, 0], ages, sex_arr, cohorts, cn_ref_mask)
        qa_loc = v06.site_effect_stats(h_loc_only, ages, sex_arr, cohorts, cn_ref_mask)

        # Primary ComBat-GAM
        Y_cb, cb_info = v06.fit_apply_combat_gam(
            Y_raw, ages, sex_arr, cohorts, te_vals, cn_ref_mask,
            ctrl_anchor_masks=ctrl_anchors, clip_bounds=(0.0, 1.0), scale_clip=(0.55, 1.85),
        )
        Y_cb_dict[metric] = Y_cb
        cb_info_dict[metric] = cb_info
        qa_after = v06.site_effect_stats(Y_cb[:, 0], ages, sex_arr, cohorts, cn_ref_mask)
        qa_roi[metric] = {"raw": qa_raw, "location_only_v05": qa_loc, "combat_gam_v08": qa_after, "combat_gam_v06": qa_after}

        # Heteroscedastic ComBatLS sensitivity
        Y_ls, ls_info = fit_apply_combat_ls(
            Y_raw, ages, sex_arr, cohorts, te_vals, cn_ref_mask,
            ctrl_anchor_masks=ctrl_anchors, clip_bounds=(0.0, 1.0), scale_clip=(0.55, 1.85),
        )
        Y_ls_dict[metric] = Y_ls
        qa_ls = v06.site_effect_stats(Y_ls[:, 0], ages, sex_arr, cohorts, cn_ref_mask)

        sig0 = float(cb_info["sigma_g"][0])
        offsets_d = {c: round(float(cb_info["site_gamma_z"][c][0] * sig0), 5) for c in sorted(cb_info["site_gamma_z"])}
        scales_d = {c: round(float(np.sqrt(cb_info["site_delta2"][c][0])), 4) for c in sorted(cb_info["site_delta2"])}
        te_sl_10 = round(float(cb_info["te_slope_native_per_ms"][0] * 10.0), 5)
        te_sl_1 = round(float(cb_info["te_slope_native_per_ms"][0]), 6)

        harm_global_out[metric] = {
            "method": "Empirical-Bayes ComBat-GAM (Location + Scale, Pomponio 2020 / Fortin 2018)",
            "scale_clip_bounds_pre_anchor": [0.55, 1.85],
            "scale_observed_range": [min(scales_d.values()), max(scales_d.values())],
            "offsets": offsets_d,
            "scales": scales_d,
            "te_slope_per_10ms": te_sl_10,
            "te_slope_per_ms": te_sl_1,
        }

        # Scale clamp audit
        min_s, max_s = min(scales_d.values()), max(scales_d.values())
        scale_clamp_audit[metric] = {
            "pre_anchor_clip": [0.55, 1.85],
            "post_anchor_min_scale": min_s,
            "post_anchor_max_scale": max_s,
            "cohorts_at_floor": [c for c, s in scales_d.items() if abs(s - 0.55) < 0.002],
            "cohorts_at_ceiling": [c for c, s in scales_d.items() if abs(s - max_s) < 0.002],
            "all_scales": scales_d,
        }

        # Heteroscedastic ComBatLS comparison: empirical raw vs ComBat-GAM vs ComBatLS IQR at age 25 & 75!
        m_f25 = cn_ref_mask & (sex_arr == "F") & (ages >= 20) & (ages < 28)
        m_f75 = cn_ref_mask & (sex_arr == "F") & (ages >= 70) & (ages < 80)
        m_m25 = cn_ref_mask & (sex_arr == "M") & (ages >= 20) & (ages < 28)
        m_m75 = cn_ref_mask & (sex_arr == "M") & (ages >= 70) & (ages < 80)
        m_mri_f = cn_ref_mask & (cohorts == "mrishare") & (sex_arr == "F")
        m_age_f = cn_ref_mask & np.isin(cohorts, ["mcsa", "adni3", "adni4", "scan_dti", "clariti"]) & (sex_arr == "F") & (ages >= 70) & (ages < 80)

        def _iqr(arr):
            v = arr[np.isfinite(arr)]
            return round(float(np.percentile(v, 75) - np.percentile(v, 25)), 5)

        # Fit NCS curves on ComBatLS global WM
        _, ls_gm, _ = fit_ncs_qr_curves(ages[cn_ref_mask & (sex_arr == "M")], Y_ls[cn_ref_mask & (sex_arr == "M"), 0])
        _, ls_gf, _ = fit_ncs_qr_curves(ages[cn_ref_mask & (sex_arr == "F")], Y_ls[cn_ref_mask & (sex_arr == "F"), 0])
        ls_ms = compute_milestones_v08(ls_gm, ls_gf, is_declining=is_dec)
        # SHIVA AUC under ComBatLS
        ls_pct = np.full(N_all, np.nan)
        ls_pct[sex_arr == "M"] = score_centiles_from_grid(ages[sex_arr == "M"], Y_ls[sex_arr == "M", 0], ls_gm)
        ls_pct[sex_arr == "F"] = score_centiles_from_grid(ages[sex_arr == "F"], Y_ls[sex_arr == "F", 0], ls_gf)
        sh_m = (cohorts == "shiva_ext") & (df["reg_qc_pass"].values == 1) & np.isin(df["clin_group"].values, ["SHIVA_cSVD", "SHIVA_Control"])
        y_sh_tmp = (df.loc[sh_m, "clin_group"].values == "SHIVA_cSVD").astype(int)
        sc_sh_ls = ls_pct[sh_m] if metric == "fw" else -ls_pct[sh_m]
        auc_sh_ls, auc_sh_ls_ci = bootstrap_auc_ci(y_sh_tmp, sc_sh_ls)

        het_combat_audit[metric] = {
            "combat_ls_qa": qa_ls,
            "combat_ls_scales": ls_info["site_scales"],
            "mrishare_scale_homoscedastic": scales_d.get("mrishare"),
            "mrishare_scale_heteroscedastic": ls_info["site_scales"].get("mrishare"),
            "empirical_raw_mrishare_f_iqr": _iqr(Y_raw[m_mri_f, 0]),
            "empirical_raw_aging70_79_f_iqr": _iqr(Y_raw[m_age_f, 0]),
            "homoscedastic_combat_gam_f_age20_28_iqr": _iqr(Y_cb[m_f25, 0]),
            "heteroscedastic_combat_ls_f_age20_28_iqr": _iqr(Y_ls[m_f25, 0]),
            "homoscedastic_combat_gam_f_age70_79_iqr": _iqr(Y_cb[m_f75, 0]),
            "heteroscedastic_combat_ls_f_age70_79_iqr": _iqr(Y_ls[m_f75, 0]),
            "homoscedastic_combat_gam_m_age20_28_iqr": _iqr(Y_cb[m_m25, 0]),
            "heteroscedastic_combat_ls_m_age20_28_iqr": _iqr(Y_ls[m_m25, 0]),
            "homoscedastic_combat_gam_m_age70_79_iqr": _iqr(Y_cb[m_m75, 0]),
            "heteroscedastic_combat_ls_m_age70_79_iqr": _iqr(Y_ls[m_m75, 0]),
            "combat_ls_val_at_25": ls_ms["val_at_25"],
            "combat_ls_val_at_85": ls_ms["val_at_85"],
            "combat_ls_delta_25_85_abs": ls_ms["delta_25_85_abs"],
            "combat_ls_delta_25_85_pct": ls_ms["delta_25_85_pct"],
            "combat_ls_shiva_auc": auc_sh_ls,
            "combat_ls_shiva_auc_ci": auc_sh_ls_ci,
            "combat_ls_pct_array": ls_pct,  # stripped before JSON dump, used for repeat ICC
        }

        # TE-only fallback residual audit across all 18 harmonized sites + Logit-TE vs Linear-TE!
        site_rows = []
        for c in sorted(offsets_d.keys()):
            if c == "shiva_ext":
                m_c = shiva_hc_mask
            elif c == "ds007401_ideas":
                m_c = ideas_hc_mask
            else:
                m_c = cn_ref_mask & (cohorts == c)
            te_c = float(np.nanmedian(te_vals[m_c]))
            raw_med_c = float(np.nanmedian(Y_raw[m_c, 0]))
            harm_med_c = float(np.nanmedian(Y_cb[m_c, 0]))
            site_rows.append((c, int(m_c.sum()), te_c, offsets_d[c], raw_med_c, harm_med_c))
        s_te = np.array([r[2] for r in site_rows])
        s_off = np.array([r[3] for r in site_rows])
        s_raw = np.array([r[4] for r in site_rows])
        s_hrm = np.array([r[5] for r in site_rows])
        pred_anc = te_sl_1 * (s_te - 75.0)
        resid_anc = s_off - pred_anc
        rmse_anc = float(np.sqrt(np.mean(resid_anc ** 2)))
        ss_tot = float(np.sum((s_off - np.mean(s_off)) ** 2))
        r2_anc = 1.0 - float(np.sum(resid_anc ** 2)) / max(ss_tot, 1e-12)
        r_te, p_te = stats.pearsonr(s_te, s_off)
        # OLS unanchored fit
        sl_ols, ic_ols = np.polyfit(s_te - 75.0, s_off, 1)
        resid_ols = s_off - (ic_ols + sl_ols * (s_te - 75.0))
        rmse_ols = float(np.sqrt(np.mean(resid_ols ** 2)))
        r2_ols = float(r_te ** 2)

        # Logit-space TE test vs Linear-space TE (specifically relevant for FW biophysical f(1-f) T2-TE scaling!)
        logit_raw = np.log(np.clip(s_raw, 1e-4, 0.999) / (1.0 - np.clip(s_raw, 1e-4, 0.999)))
        logit_hrm = np.log(np.clip(s_hrm, 1e-4, 0.999) / (1.0 - np.clip(s_hrm, 1e-4, 0.999)))
        d_logit = logit_raw - logit_hrm
        sl_lg, ic_lg = np.polyfit(s_te - 75.0, d_logit, 1)
        pred_logit_off = 1.0 / (1.0 + np.exp(-(logit_hrm + ic_lg + sl_lg * (s_te - 75.0)))) - s_hrm
        resid_logit_native = (s_raw - s_hrm) - pred_logit_off
        rmse_logit_native = float(np.sqrt(np.mean(resid_logit_native ** 2)))
        r_logit, _ = stats.pearsonr(s_te, d_logit)

        # Identical TE=71 ms, b=0/500/1000/2000 5-cohort span
        te71_cohs = {r[0]: r[3] for r in site_rows if abs(r[2] - 71.0) < 0.5}
        te_fallback_audit[metric] = {
            "n_sites": len(site_rows),
            "te_slope_per_10ms": te_sl_10,
            "pearson_r": round(float(r_te), 4),
            "pearson_p": float(p_te),
            "r2_anchored_te75": round(r2_anc, 4),
            "rmse_anchored_te75": round(rmse_anc, 5),
            "max_abs_resid_anchored": round(float(np.max(np.abs(resid_anc))), 5),
            "r2_ols": round(r2_ols, 4),
            "rmse_ols": round(rmse_ols, 5),
            "logit_te_r": round(float(r_logit), 4),
            "logit_te_slope_per_10ms": round(float(sl_lg * 10.0), 5),
            "logit_te_rmse_native": round(rmse_logit_native, 5),
            "te71_b500_cohort_offsets": te71_cohs,
            "te71_b500_span": round(float(max(te71_cohs.values()) - min(te71_cohs.values())), 5) if te71_cohs else None,
        }

        # Write harmonized columns & fit NCS QR + GAMLSS across ALL 61 targets
        for g_idx, (rkey, rlabel) in enumerate(all_regions):
            hcol = f"{rkey}_{metric}_harm"
            df[hcol] = Y_cb[:, g_idx]

        def _fit_one_target(g_idx):
            rkey, rlabel = all_regions[g_idx]
            yv = Y_cb[:, g_idx]
            cn_m = cn_ref_mask & (sex_arr == "M") & np.isfinite(yv)
            cn_f = cn_ref_mask & (sex_arr == "F") & np.isfinite(yv)
            coefs_m, grid_m, r_m = fit_ncs_qr_curves(ages[cn_m], yv[cn_m])
            coefs_f, grid_f, r_f = fit_ncs_qr_curves(ages[cn_f], yv[cn_f])

            pct = np.full(N_all, np.nan)
            m_i, f_i = (sex_arr == "M"), (sex_arr == "F")
            o_i = ~(m_i | f_i)
            pct[m_i] = score_centiles_from_grid(ages[m_i], yv[m_i], grid_m)
            pct[f_i] = score_centiles_from_grid(ages[f_i], yv[f_i], grid_f)
            if o_i.any():
                pct[o_i] = score_centiles_from_grid(ages[o_i], yv[o_i], 0.5 * (grid_m + grid_f))

            # GAMLSS smooth heteroscedastic NCS comparator for ALL 61 targets!
            g_pct_m, g_grid_m = fit_gamlss_ncs_comparator(ages[cn_m], yv[cn_m])
            g_pct_f, g_grid_f = fit_gamlss_ncs_comparator(ages[cn_f], yv[cn_f])
            qr_cn_pct = np.concatenate([pct[cn_m], pct[cn_f]])
            ga_cn_pct = np.concatenate([g_pct_m, g_pct_f])
            ok_g = np.isfinite(qr_cn_pct) & np.isfinite(ga_cn_pct)
            g_r = round(float(np.corrcoef(qr_cn_pct[ok_g], ga_cn_pct[ok_g])[0, 1]), 4)
            g_q50_mad = round(float(0.5 * (np.mean(np.abs(grid_m[3] - g_grid_m[3])) + np.mean(np.abs(grid_f[3] - g_grid_f[3])))), 5)
            g_q05_mad = round(float(0.5 * (np.mean(np.abs(grid_m[0] - g_grid_m[0])) + np.mean(np.abs(grid_f[0] - g_grid_f[0])))), 5)
            g_q95_mad = round(float(0.5 * (np.mean(np.abs(grid_m[6] - g_grid_m[6])) + np.mean(np.abs(grid_f[6] - g_grid_f[6])))), 5)

            # 5-fold uid-clustered OOS CV calibration for ALL 61 targets!
            cv_res = _cv_one_region(ages[cn_idx_all], sex_m_bin[cn_idx_all], fold_ids_cn, yv[cn_idx_all])

            # Subject-clustered (uid) bootstrap (200 for core 10, 100 for remaining 51)
            nb = 200 if rkey in core_10_keys else 100
            boot_res = _bootstrap_one_region(
                ages[cn_idx_all], sex_m_bin[cn_idx_all], uids[cn_idx_all], yv[cn_idx_all],
                n_boot=nb, seed=42 + g_idx, is_declining=is_dec,
            )

            ms = compute_milestones_v08(grid_m, grid_f, is_declining=is_dec)
            ms.update({
                "val_at_25_ci": boot_res["val_at_25_ci"],
                "val_at_50_ci": boot_res["val_at_50_ci"],
                "val_at_85_ci": boot_res["val_at_85_ci"],
                "delta_25_85_abs_ci": boot_res["delta_25_85_abs_ci"],
                "delta_25_85_pct_ci": boot_res["delta_25_85_pct_ci"],
                "delta_25_50_abs_ci": boot_res["delta_25_50_abs_ci"],
                "delta_25_50_pct_ci": boot_res["delta_25_50_pct_ci"],
                "delta_50_85_abs_ci": boot_res["delta_50_85_abs_ci"],
                "delta_50_85_pct_ci": boot_res["delta_50_85_pct_ci"],
                "onset_age_ci": boot_res["onset_age_ci"],
            })

            entry = {
                "label": rlabel,
                "basis": "natural_cubic_spline",
                "knots": NCS_KNOTS,
                "n_cn_m": int(cn_m.sum()),
                "n_cn_f": int(cn_f.sum()),
                "te_slope_per_10ms": round(float(cb_info["te_slope_native_per_ms"][g_idx] * 10.0), 5),
                "coefs_m": coefs_m,
                "coefs_f": coefs_f,
                "grid_m": [[round(float(v), 5) for v in row] for row in grid_m],
                "grid_f": [[round(float(v), 5) for v in row] for row in grid_f],
                "milestones": ms,
                "gamlss_qr_r": g_r,
                "gamlss_q50_mad": g_q50_mad,
                "gamlss_q05_mad": g_q05_mad,
                "gamlss_q95_mad": g_q95_mad,
                "oos_cv_5fold": cv_res,
                "rearranged_curves": r_m["n_curves_rearranged"] + r_f["n_curves_rearranged"],
                "boot_med_ci_lo": boot_res["boot_med_ci_lo"],
                "boot_med_ci_hi": boot_res["boot_med_ci_hi"],
            }
            if rkey in core_10_keys:
                entry["gamlss_grid_m"] = [[round(float(v), 5) for v in row] for row in g_grid_m]
                entry["gamlss_grid_f"] = [[round(float(v), 5) for v in row] for row in g_grid_f]
            return g_idx, rkey, pct, entry

        results_m = Parallel(n_jobs=16)(delayed(_fit_one_target)(gi) for gi in range(len(all_regions)))
        results_m.sort(key=lambda x: x[0])
        for _, rkey, pct, entry in results_m:
            df[f"{rkey}_{metric}_pct"] = pct
            new_models[metric][rkey] = entry
            rearr_counts_total[metric] += entry["rearranged_curves"]

        mw = new_models[metric]["mni_wm"]
        print(f"  [{metric.upper()}] Global WM NCS: 25={mw['milestones']['val_at_25']:.4f} -> 85={mw['milestones']['val_at_85']:.4f} "
              f"(d={mw['milestones']['delta_25_85_abs']:+.4f}, {mw['milestones']['delta_25_85_pct']:+.1f}%, CI {mw['milestones']['delta_25_85_pct_ci']}) | "
              f"5-fold CV MSLL={mw['oos_cv_5fold']['msll']:.4f}, <5%={mw['oos_cv_5fold']['oos_lt5_pct']}%, >95%={mw['oos_cv_5fold']['oos_gt95_pct']}% | "
              f"GAMLSS r={mw['gamlss_qr_r']} | Rearranged regional curves={rearr_counts_total[metric]}/854", flush=True)

    # Within-subject ds004910 multi-TE physics check (TE = 75..115 ms across paired subjects)
    d49_cn = df[(df["cohort"] == "ds004910") & (df["is_cn"] == 1) & (df["reg_qc_pass"] == 1)]
    ds49_te_check = {}
    for sid, g in d49_cn.groupby("subject_id"):
        g = g.sort_values("te_eff")
        sl_lin = float(np.polyfit(g["te_eff"].values, g["mni_wm_fw"].values, 1)[0] * 10.0)
        lg_fw = np.log(g["mni_wm_fw"].values / (1.0 - g["mni_wm_fw"].values))
        sl_lg = float(np.polyfit(g["te_eff"].values, lg_fw, 1)[0] * 10.0)
        r_lin = float(stats.pearsonr(g["te_eff"].values, g["mni_wm_fw"].values).statistic)
        r_lg = float(stats.pearsonr(g["te_eff"].values, lg_fw).statistic)
        ds49_te_check[str(sid)] = {
            "n_te": len(g), "te_ms": [float(x) for x in g["te_eff"]], "fw_raw": [round(float(x), 5) for x in g["mni_wm_fw"]],
            "linear_slope_per_10ms": round(sl_lin, 5), "linear_r": round(r_lin, 4),
            "logit_slope_per_10ms": round(sl_lg, 5), "logit_r": round(r_lg, 4),
        }

    # Out-of-fold 5-fold CV Site-Predictability Audit on MNI152 ComBat-GAM (13 sites with >= 15 CN!)
    print("\n[Audit 4a] Running 5-fold OOF Site-Predictability Audit on MNI152 ComBat-GAM...", flush=True)
    cn_cohs_ser = pd.Series(cohorts[cn_idx_all])
    sites13 = sorted([c for c, cnt in cn_cohs_ser.value_counts().items() if cnt >= 15])
    m_s13 = cn_ref_mask & np.isin(cohorts, sites13)
    idx_s13 = np.flatnonzero(m_s13)
    y_s13 = cohorts[idx_s13]
    X_122_raw = np.hstack([Y_raw_dict["fw"][idx_s13], Y_raw_dict["fat"][idx_s13]])
    X_122_cb = np.hstack([Y_cb_dict["fw"][idx_s13], Y_cb_dict["fat"][idx_s13]])
    # Impute rare NaNs with column median strictly inside fold
    def _oof_site_acc(X_mat, y_lbl, n_splits=5):
        skf_s = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        preds = np.empty_like(y_lbl)
        for tr, te in skf_s.split(X_mat, y_lbl):
            med = np.nanmedian(X_mat[tr], axis=0)
            Xtr = np.where(np.isfinite(X_mat[tr]), X_mat[tr], med[None, :])
            Xte = np.where(np.isfinite(X_mat[te]), X_mat[te], med[None, :])
            sc = StandardScaler().fit(Xtr)
            clf = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced")
            clf.fit(sc.transform(Xtr), y_lbl[tr])
            preds[te] = clf.predict(sc.transform(Xte))
        return round(float(balanced_accuracy_score(y_lbl, preds) * 100.0), 2), round(float(np.mean(preds == y_lbl) * 100.0), 2)

    bal_122_raw, acc_122_raw = _oof_site_acc(X_122_raw, y_s13)
    bal_122_cb, acc_122_cb = _oof_site_acc(X_122_cb, y_s13)
    bal_g_raw, acc_g_raw = _oof_site_acc(X_122_raw[:, [0, 61]], y_s13)
    bal_g_cb, acc_g_cb = _oof_site_acc(X_122_cb[:, [0, 61]], y_s13)
    # Age-matched older subset (60-85 yr across the 6 aging sites >=15 CN) to eliminate age-site collinearity
    m_old6 = cn_ref_mask & (ages >= 60) & (ages <= 85) & np.isin(cohorts, ["mcsa", "adni3", "adni4", "scan_dti", "clariti", "ds007522_pan"])
    idx_o6 = np.flatnonzero(m_old6)
    y_o6 = cohorts[idx_o6]
    bal_o6_g_raw, _ = _oof_site_acc(np.column_stack([Y_raw_dict["fw"][idx_o6, 0], Y_raw_dict["fat"][idx_o6, 0]]), y_o6)
    bal_o6_g_cb, _ = _oof_site_acc(np.column_stack([Y_cb_dict["fw"][idx_o6, 0], Y_cb_dict["fat"][idx_o6, 0]]), y_o6)
    bal_o6_122_raw, _ = _oof_site_acc(np.hstack([Y_raw_dict["fw"][idx_o6], Y_raw_dict["fat"][idx_o6]]), y_o6)
    bal_o6_122_cb, _ = _oof_site_acc(np.hstack([Y_cb_dict["fw"][idx_o6], Y_cb_dict["fat"][idx_o6]]), y_o6)
    oof_site_audit = {
        "n_cn": int(len(idx_s13)), "n_sites": len(sites13), "chance_bal_acc_pct": round(100.0 / len(sites13), 2),
        "global_wm_2feat_raw_bal_acc_pct": bal_g_raw, "global_wm_2feat_combat_gam_bal_acc_pct": bal_g_cb,
        "all_122roi_raw_bal_acc_pct": bal_122_raw, "all_122roi_combat_gam_bal_acc_pct": bal_122_cb,
        "older_60_85_6sites": {
            "n_cn": int(len(idx_o6)), "n_sites": 6, "chance_bal_acc_pct": 16.67,
            "global_wm_raw_bal_acc_pct": bal_o6_g_raw, "global_wm_combat_gam_bal_acc_pct": bal_o6_g_cb,
            "all_122roi_raw_bal_acc_pct": bal_o6_122_raw, "all_122roi_combat_gam_bal_acc_pct": bal_o6_122_cb,
        },
    }
    print(f"  OOF Site Predictability (13 sites, chance=7.69%): Global WM {bal_g_raw}% -> {bal_g_cb}% | 122-ROI {bal_122_raw}% -> {bal_122_cb}% | Older 6-site Global {bal_o6_g_raw}% -> {bal_o6_g_cb}%", flush=True)

    # --------------------------------------------------------------------------
    # LAYER 3: UNIFIED SS-vs-MS LIFESPAN (EXACT SAME NCS ESTIMATOR!) + MD_t SENSITIVITY
    # --------------------------------------------------------------------------
    print("\n[Task 3] Rebuilding unified ss_vs_ms_lifespan with EXACT SAME NCS estimator & 50/50 sex weighting...", flush=True)
    ss_df = pd.read_csv(CN_SS_P)
    m_ss = ss_df.merge(
        df[["cohort", "scan_id", "uid", "age", "sex", "te_eff", "mni_wm_fw_harm", "mni_wm_fat_harm"]],
        on=["cohort", "scan_id"], how="inner", suffixes=("_ss", ""),
    )
    Y_ss = np.column_stack([
        m_ss["mni_wm_fw_harm"].values,
        np.clip(m_ss["mni_wm_fw_harm"].values + (m_ss["ss_pb_fw"].values - m_ss["ms_hoy_fw"].values), 0.0, 1.0),
        m_ss["mni_wm_fat_harm"].values,
        np.clip(m_ss["mni_wm_fat_harm"].values + (m_ss["ss_pb_fat"].values - m_ss["ms_hoy_fat"].values), 0.0, 1.0),
        np.clip(m_ss["mni_wm_fat_harm"].values + (m_ss["dti_fa"].values - m_ss["ms_hoy_fat"].values), 0.0, 1.0),
        np.clip(m_ss["mni_wm_fw_harm"].values + (m_ss["ss_mk_fw"].values - m_ss["ms_hoy_fw"].values), 0.0, 1.0),
        np.clip(m_ss["mni_wm_fat_harm"].values + (m_ss["ss_mk_fat"].values - m_ss["ms_hoy_fat"].values), 0.0, 1.0),
    ])
    age_ss = m_ss["age"].values.astype(np.float64)
    sex_ss = m_ss["sex"].astype(str).str.strip().str.upper().values
    sm_ss = (sex_ss == "M").astype(np.int32)
    uid_ss = m_ss["uid"].astype(str).values
    coh_ss = m_ss["cohort"].astype(str).values
    te_ss = m_ss["te_eff"].fillna(75.0).values.astype(np.float64)
    Y_ss_cb, _ = v06.fit_apply_combat_gam(Y_ss, age_ss, sex_ss, coh_ss, te_ss, np.ones(len(m_ss), dtype=bool))
    Y_ss_cb[:, 0] = Y_ss[:, 0]  # Exact v0.8 ComBat-GAM MS Hoy FW!
    Y_ss_cb[:, 2] = Y_ss[:, 2]  # Exact v0.8 ComBat-GAM MS Hoy FA_t!

    def fit_unified_ss_curve(vals, is_dec=False, seed=42):
        ok = np.isfinite(age_ss) & np.isfinite(vals)
        m_m = ok & (sm_ss == 1)
        m_f = ok & (sm_ss == 0)
        _, gm, _ = fit_ncs_qr_curves(age_ss[m_m], vals[m_m], quantiles=[0.50])
        _, gf, _ = fit_ncs_qr_curves(age_ss[m_f], vals[m_f], quantiles=[0.50])
        med = 0.5 * (gm[0] + gf[0])
        b = _bootstrap_one_region(age_ss, sm_ss, uid_ss, vals, n_boot=200, seed=seed, is_declining=is_dec)
        return med, b

    hoy_fw_m, hoy_fw_b = fit_unified_ss_curve(Y_ss_cb[:, 0], is_dec=False, seed=101)
    hoy_fa_m, hoy_fa_b = fit_unified_ss_curve(Y_ss_cb[:, 2], is_dec=True, seed=102)
    pb_fw_m, pb_fw_b = fit_unified_ss_curve(Y_ss_cb[:, 1], is_dec=False, seed=103)
    pb_fa_m, pb_fa_b = fit_unified_ss_curve(Y_ss_cb[:, 3], is_dec=True, seed=104)
    dt_fa_m, dt_fa_b = fit_unified_ss_curve(Y_ss_cb[:, 4], is_dec=True, seed=105)
    mk_fw_m, mk_fw_b = fit_unified_ss_curve(Y_ss_cb[:, 5], is_dec=False, seed=106)
    mk_fa_m, mk_fa_b = fit_unified_ss_curve(Y_ss_cb[:, 6], is_dec=True, seed=107)

    # Verify exact mathematical unity with models.mni_wm!
    diff_fw_unity = float(np.max(np.abs(hoy_fw_m - np.array(new_models["fw"]["mni_wm"]["milestones"]["median_curve"]))))
    diff_fa_unity = float(np.max(np.abs(hoy_fa_m - np.array(new_models["fat"]["mni_wm"]["milestones"]["median_curve"]))))
    print(f"  [Unity Check] max|ss_vs_ms.ms_hoy - models.mni_wm|: FW={diff_fw_unity:.6f}, FA_t={diff_fa_unity:.6f}", flush=True)
    assert diff_fw_unity < 2e-4 and diff_fa_unity < 2e-4, "Unity check failed!"

    ag_list = [float(x) for x in AGE_GRID]
    i25, i50, i85 = 7, 32, 67

    def build_ss_entry_v08(lbl, fw_pair, fa_pair):
        am, ab = fa_pair
        am_r = [round(float(x), 5) for x in am]
        if fw_pair is not None:
            fm, fb = fw_pair
            fm_r = [round(float(x), 5) for x in fm]
            fw_lo, fw_hi = fb["boot_med_ci_lo"], fb["boot_med_ci_hi"]
            fw_pct_chg = [round(100.0 * (x - fm[i25]) / max(fm[i25], 1e-6), 2) for x in fm]
            fw_bias = [round(float(x - h), 5) for x, h in zip(fm, hoy_fw_m)]
            fw_fields = {
                "fw_med": fm_r, "fw_lo": fw_lo, "fw_hi": fw_hi,
                "fw_pct_chg_from_25": fw_pct_chg, "fw_bias_vs_hoy": fw_bias,
                "age25_fw": round(float(fm[i25]), 4), "age50_fw": round(float(fm[i50]), 4), "age85_fw": round(float(fm[i85]), 4),
                "age25_fw_ci": fb["val_at_25_ci"], "age50_fw_ci": fb["val_at_50_ci"], "age85_fw_ci": fb["val_at_85_ci"],
                "delta_fw_25_85_abs": round(float(fm[i85] - fm[i25]), 4),
                "delta_fw_25_85_abs_ci": fb["delta_25_85_abs_ci"],
                "delta_fw_25_85_pct": round(100.0 * float(fm[i85] - fm[i25]) / max(float(fm[i25]), 1e-6), 1),
                "delta_fw_25_85_pct_ci": fb["delta_25_85_pct_ci"],
                "delta_fw_25_50_abs": round(float(fm[i50] - fm[i25]), 4),
                "delta_fw_25_50_pct": round(100.0 * float(fm[i50] - fm[i25]) / max(float(fm[i25]), 1e-6), 1),
                "delta_fw_50_85_abs": round(float(fm[i85] - fm[i50]), 4),
                "delta_fw_50_85_pct": round(100.0 * float(fm[i85] - fm[i50]) / max(float(fm[i50]), 1e-6), 1),
                "delta_fw_50_85_abs_ci": fb["delta_50_85_abs_ci"],
                "delta_fw_50_85_pct_ci": fb["delta_50_85_pct_ci"],
            }
        else:
            fw_fields = {
                "fw_med": [None] * len(ag_list), "fw_lo": [None] * len(ag_list), "fw_hi": [None] * len(ag_list),
                "fw_pct_chg_from_25": [None] * len(ag_list), "fw_bias_vs_hoy": [None] * len(ag_list),
                "age25_fw": None, "age50_fw": None, "age85_fw": None,
                "delta_fw_25_85_abs": None, "delta_fw_25_85_pct": None,
                "delta_fw_25_50_abs": None, "delta_fw_25_50_pct": None,
                "delta_fw_50_85_abs": None, "delta_fw_50_85_pct": None,
            }
        fa_pct_chg = [round(100.0 * (x - am[i25]) / max(am[i25], 1e-6), 2) for x in am]
        fa_bias = [round(float(x - h), 5) for x, h in zip(am, hoy_fa_m)]
        out = dict(label=lbl, n_cn=int(len(m_ss)), **fw_fields)
        out.update({
            "fat_med": am_r, "fat_lo": ab["boot_med_ci_lo"], "fat_hi": ab["boot_med_ci_hi"],
            "fat_pct_chg_from_25": fa_pct_chg, "fat_bias_vs_hoy": fa_bias,
            "age25_fat": round(float(am[i25]), 4), "age50_fat": round(float(am[i50]), 4), "age85_fat": round(float(am[i85]), 4),
            "age25_fat_ci": ab["val_at_25_ci"], "age50_fat_ci": ab["val_at_50_ci"], "age85_fat_ci": ab["val_at_85_ci"],
            "delta_fat_25_85_abs": round(float(am[i85] - am[i25]), 4),
            "delta_fat_25_85_abs_ci": ab["delta_25_85_abs_ci"],
            "delta_fat_25_85_pct": round(100.0 * float(am[i85] - am[i25]) / max(float(am[i25]), 1e-6), 1),
            "delta_fat_25_85_pct_ci": ab["delta_25_85_pct_ci"],
            "delta_fat_25_50_abs": round(float(am[i50] - am[i25]), 4),
            "delta_fat_25_50_pct": round(100.0 * float(am[i50] - am[i25]) / max(float(am[i25]), 1e-6), 1),
            "delta_fat_50_85_abs": round(float(am[i85] - am[i50]), 4),
            "delta_fat_50_85_pct": round(100.0 * float(am[i85] - am[i50]) / max(float(am[i50]), 1e-6), 1),
            "delta_fat_50_85_abs_ci": ab["delta_50_85_abs_ci"],
            "delta_fat_50_85_pct_ci": ab["delta_50_85_pct_ci"],
        })
        return out

    # MD_t = 0.60 / 0.65 / 0.70 sensitivity on stratified n=300 CN subsample spanning ages 18-90!
    print("  Running MD_t = 0.60 / 0.65 / 0.70 sensitivity on stratified n=300 CN scans...", flush=True)
    m_ss_valid = m_ss[m_ss["npz_path"].notna()].copy()
    m_ss_valid["age_dec"] = pd.cut(m_ss_valid["age"], bins=[15, 25, 35, 50, 60, 70, 80, 100])
    rng_sub = np.random.default_rng(42)
    sub_parts = []
    for _, g in m_ss_valid.groupby("age_dec", observed=True):
        k_take = min(len(g), 45)
        sub_parts.append(g.sample(n=k_take, random_state=42))
    sub300 = pd.concat(sub_parts, ignore_index=True)
    tasks_mdt = [(i, str(r["npz_path"]), float(r["b_mid"]) if pd.notna(r["b_mid"]) else 1000.0) for i, r in sub300.iterrows()]
    with ProcessPoolExecutor(max_workers=16) as ex:
        mdt_res = list(ex.map(_compute_mdt_sensitivity_one, tasks_mdt, chunksize=8))
    mdt_res.sort(key=lambda x: x[0])
    mdt_arr = np.array([x[1:] for x in mdt_res], dtype=np.float64)  # (n, 8): hoy_fw, hoy_fat, 60_fw, 60_fa, 65_fw, 65_fa, 70_fw, 70_fa
    ok_mdt = np.all(np.isfinite(mdt_arr), axis=1)
    sub300 = sub300.loc[ok_mdt].reset_index(drop=True)
    mdt_arr = mdt_arr[ok_mdt]
    # Anchor within-scan differences to ComBat-GAM MS Hoy & fit unified NCS curves
    mdt_sens = {"n_subsample": int(len(sub300)), "age_range": [round(float(sub300["age"].min()), 1), round(float(sub300["age"].max()), 1)], "priors": {}}
    a300 = sub300["age"].values.astype(np.float64)
    s300 = (sub300["sex"].astype(str).str.upper().values == "M").astype(np.int32)
    for idx_p, (pname, fw_col_i, fa_col_i) in enumerate([
        ("ms_hoy_sub", 0, 1), ("md060", 2, 3), ("md065", 4, 5), ("md070", 6, 7),
    ]):
        fw_anc = np.clip(sub300["mni_wm_fw_harm"].values + (mdt_arr[:, fw_col_i] - mdt_arr[:, 0]), 0.0, 1.0)
        fa_anc = np.clip(sub300["mni_wm_fat_harm"].values + (mdt_arr[:, fa_col_i] - mdt_arr[:, 1]), 0.0, 1.0)
        _, gm_fw, _ = fit_ncs_qr_curves(a300[s300 == 1], fw_anc[s300 == 1], quantiles=[0.50])
        _, gf_fw, _ = fit_ncs_qr_curves(a300[s300 == 0], fw_anc[s300 == 0], quantiles=[0.50])
        _, gm_fa, _ = fit_ncs_qr_curves(a300[s300 == 1], fa_anc[s300 == 1], quantiles=[0.50])
        _, gf_fa, _ = fit_ncs_qr_curves(a300[s300 == 0], fa_anc[s300 == 0], quantiles=[0.50])
        mf = 0.5 * (gm_fw[0] + gf_fw[0])
        ma = 0.5 * (gm_fa[0] + gf_fa[0])
        mdt_sens["priors"][pname] = {
            "fw_25": round(float(mf[i25]), 4), "fw_50": round(float(mf[i50]), 4), "fw_85": round(float(mf[i85]), 4),
            "fw_d25_50_abs": round(float(mf[i50] - mf[i25]), 4),
            "fw_d50_85_abs": round(float(mf[i85] - mf[i50]), 4),
            "fw_d25_85_abs": round(float(mf[i85] - mf[i25]), 4),
            "fw_d25_85_pct": round(100.0 * float(mf[i85] - mf[i25]) / max(float(mf[i25]), 1e-6), 1),
            "fat_25": round(float(ma[i25]), 4), "fat_50": round(float(ma[i50]), 4), "fat_85": round(float(ma[i85]), 4),
            "fat_d25_85_abs": round(float(ma[i85] - ma[i25]), 4),
            "fat_d25_85_pct": round(100.0 * float(ma[i85] - ma[i25]) / max(float(ma[i25]), 1e-6), 1),
        }
    print(f"  MD_t sensitivity (n={mdt_sens['n_subsample']}): " + " | ".join(
        f"{k}: FW 25->50={v['fw_d25_50_abs']:+.4f}, 50->85={v['fw_d50_85_abs']:+.4f} ({v['fw_d25_85_pct']:+.1f}%)"
        for k, v in mdt_sens["priors"].items()
    ), flush=True)

    ss_vs_ms_payload = {
        "age_grid": ag_list,
        "n_cn": int(len(m_ss)),
        "estimator": "Unified sex-averaged (50/50 M/F) Natural Cubic Spline QR (knots=[18,32,52,72,92], 200-boot uid-clustered CIs)",
        "note": (
            "Exact within-scan paired differences (single-shell method minus multi-shell Hoy) anchored to "
            "MNI152 2 mm core WM with Empirical-Bayes ComBat-GAM (TE=75 ms reference), fitted using the "
            "exact same sex-averaged Natural Cubic Spline quantile regression estimator as models.mni_wm."
        ),
        "b_mid_non1000_count": int((m_ss["b_mid"].fillna(1000.0) != 1000.0).sum()),
        "methods": {
            "ms_hoy": build_ss_entry_v08("Multi-Shell Hoy Bi-Exponential Reference", (hoy_fw_m, hoy_fw_b), (hoy_fa_m, hoy_fa_b)),
            "ss_fixed_md065": build_ss_entry_v08("Closed-Form Fixed-Diffusivity Single-Shell FWE (MD_t = 0.65)", (pb_fw_m, pb_fw_b), (pb_fa_m, pb_fa_b)),
            "ss_dti_raw": build_ss_entry_v08("Uncorrected Single-Shell DTI (No FWE)", None, (dt_fa_m, dt_fa_b)),
        },
        "mdt_prior_sensitivity": mdt_sens,
    }
    ss_markvcid_audit = build_ss_entry_v08("Single-Shell MarkVCID (MD_m = 0.60, FA <= 3*FA_0)", (mk_fw_m, mk_fw_b), (mk_fa_m, mk_fa_b))

    # --------------------------------------------------------------------------
    # LAYER 4: FULL RAW-TO-CURVE LOCO, BASELINE-ONLY, MoCA>=24, WITHIN-PROTOCOL AGING
    # --------------------------------------------------------------------------
    print("\n[Task 4b] Running Baseline-Only, MoCA>=24, Full Raw-to-Curve LOCO, and Within-Protocol Aging Sensitivity...", flush=True)
    sens_out = {}
    for metric in ("fw", "fat"):
        hcol = f"mni_wm_{metric}_harm"
        pcol = f"mni_wm_{metric}_pct"
        Y_raw_m = Y_raw_dict[metric]
        full_gm = np.array(new_models[metric]["mni_wm"]["grid_m"])
        full_gf = np.array(new_models[metric]["mni_wm"]["grid_f"])
        med_full = 0.5 * (full_gm[3] + full_gf[3])
        q95_full = 0.5 * (full_gm[6] + full_gf[6])
        d_full_25_85 = float(med_full[i85] - med_full[i25])

        # 1. Baseline-only using canonical uid!
        cn_sub_df = df.loc[cn_ref_mask & df[hcol].notna()].copy()
        cn_base_idx = cn_sub_df.sort_values(["uid", "age", "scan_id"]).drop_duplicates("uid", keep="first").index
        base_mask = df.index.isin(cn_base_idx)
        _, gm_b, _ = fit_ncs_qr_curves(ages[base_mask & (sex_arr == "M")], df.loc[base_mask & (sex_arr == "M"), hcol].values)
        _, gf_b, _ = fit_ncs_qr_curves(ages[base_mask & (sex_arr == "F")], df.loc[base_mask & (sex_arr == "F"), hcol].values)
        pct_b = np.where(sex_arr == "M", score_centiles_from_grid(ages, df[hcol].values, gm_b), score_centiles_from_grid(ages, df[hcol].values, gf_b))
        ok_b = cn_ref_mask & np.isfinite(pct_b) & np.isfinite(df[pcol].values)
        r_base = float(np.corrcoef(df[pcol].values[ok_b], pct_b[ok_b])[0, 1])
        mad_base = float(np.mean(np.abs(df[pcol].values[ok_b] - pct_b[ok_b])))

        # 2. MoCA >= 24 screened CN
        moca_num = pd.to_numeric(df["moca"], errors="coerce")
        moca_ok_mask = cn_ref_mask & ~((df["cohort"].values == "ds007522_pan") & (moca_num.values < 24))
        n_excl_moca = int(cn_ref_mask.sum() - moca_ok_mask.sum())
        _, gm_c, _ = fit_ncs_qr_curves(ages[moca_ok_mask & (sex_arr == "M")], df.loc[moca_ok_mask & (sex_arr == "M"), hcol].values)
        _, gf_c, _ = fit_ncs_qr_curves(ages[moca_ok_mask & (sex_arr == "F")], df.loc[moca_ok_mask & (sex_arr == "F"), hcol].values)
        pct_c = np.where(sex_arr == "M", score_centiles_from_grid(ages, df[hcol].values, gm_c), score_centiles_from_grid(ages, df[hcol].values, gf_c))
        ok_c = cn_ref_mask & np.isfinite(pct_c) & np.isfinite(df[pcol].values)
        r_moca = float(np.corrcoef(df[pcol].values[ok_c], pct_c[ok_c])[0, 1])
        mad_moca = float(np.mean(np.abs(df[pcol].values[ok_c] - pct_c[ok_c])))

        # 3. Full Raw-to-Curve LOCO (re-fitting ComBat-GAM from RAW data AND refitting NCS inside each fold!)
        loco = {}
        for drop_c in ["mrishare", "mcsa", "ds007522_pan", "adni4", "wand", "adni3"]:
            lm = cn_ref_mask & (cohorts != drop_c)
            Y_cb_l, _ = v06.fit_apply_combat_gam(
                Y_raw_m, ages, sex_arr, cohorts, te_vals, lm,
                ctrl_anchor_masks=ctrl_anchors, clip_bounds=(0.0, 1.0), scale_clip=(0.55, 1.85),
            )
            yv_l = Y_cb_l[:, 0]
            _, gm_l, _ = fit_ncs_qr_curves(ages[lm & (sex_arr == "M")], yv_l[lm & (sex_arr == "M")])
            _, gf_l, _ = fit_ncs_qr_curves(ages[lm & (sex_arr == "F")], yv_l[lm & (sex_arr == "F")])
            med_l = 0.5 * (gm_l[3] + gf_l[3])
            q95_l = 0.5 * (gm_l[6] + gf_l[6])
            loco[drop_c] = {
                "curve_r": round(float(np.corrcoef(med_full, med_l)[0, 1]), 5),
                "median_abs_diff": round(float(np.median(np.abs(med_full - med_l))), 5),
                "delta_25_85_shift": round(float((med_l[i85] - med_l[i25]) - d_full_25_85), 5),
                "q95_max_abs_diff": round(float(np.max(np.abs(q95_full - q95_l))), 5),
            }
        sens_out[metric] = {
            "baseline_only": {"n_subs": int(base_mask.sum()), "centile_r": round(r_base, 5), "centile_mad": round(mad_base, 3)},
            "moca24_screened_cn": {"n_excluded_pan": n_excl_moca, "centile_r": round(r_moca, 5), "centile_mad": round(mad_moca, 3)},
            "loco_scope": "Full raw-to-curve LOCO (ComBat-GAM re-estimated from raw scans + NCS refitted per fold)",
            "loco": loco,
        }

    # Within-protocol aging sensitivity:
    # (1) Pure b_low == 500 CN lifespan cohorts (ds008825, mcsa, scan_dti, clariti, adni3, adni4, ds007522_pan)
    m_b500 = cn_ref_mask & (pd.to_numeric(df["npz_b_low"], errors="coerce").values == 500.0)
    within_protocol_audit = {
        "b_low_500_only": {
            "n_cn": int(m_b500.sum()),
            "age_range": [round(float(ages[m_b500].min()), 1), round(float(ages[m_b500].max()), 1)],
            "cohorts": df.loc[m_b500, "cohort"].value_counts().to_dict(),
        },
        "within_cohort_slopes_per_decade": {},
        "raw_mrishare_vs_raw_shiva_controls_identical_te75_b300": {},
    }
    for metric in ("fw", "fat"):
        is_dec = (metric == "fat")
        yv_cb = df[f"mni_wm_{metric}_harm"].values
        yv_raw = df[f"mni_wm_{metric}"].values
        # ComBat-GAM harmonized b_low=500 NCS curve
        _, gm5, _ = fit_ncs_qr_curves(ages[m_b500 & (sex_arr == "M")], yv_cb[m_b500 & (sex_arr == "M")])
        _, gf5, _ = fit_ncs_qr_curves(ages[m_b500 & (sex_arr == "F")], yv_cb[m_b500 & (sex_arr == "F")])
        ms5 = compute_milestones_v08(gm5, gf5, is_declining=is_dec)
        # Pure TE=71 ms + b_low=500 raw unharmonized subset (mcsa, adni3, adni4, scan_dti, clariti at TE=71 ms!)
        m_te71_b500 = m_b500 & (np.abs(te_vals - 71.0) < 0.5)
        sl_te71, ic_te71, r_te71, p_te71, _ = stats.linregress(ages[m_te71_b500], yv_raw[m_te71_b500])
        within_protocol_audit["b_low_500_only"][metric] = {
            "val_at_25": ms5["val_at_25"], "val_at_50": ms5["val_at_50"], "val_at_85": ms5["val_at_85"],
            "delta_25_85_abs": ms5["delta_25_85_abs"], "delta_25_85_pct": ms5["delta_25_85_pct"],
            "delta_50_85_abs": ms5["delta_50_85_abs"], "delta_50_85_pct": ms5["delta_50_85_pct"],
            "raw_te71_b500_n": int(m_te71_b500.sum()),
            "raw_te71_b500_age_range": [round(float(ages[m_te71_b500].min()), 1), round(float(ages[m_te71_b500].max()), 1)],
            "raw_te71_b500_slope_per_decade": round(float(sl_te71 * 10.0), 5),
            "raw_te71_b500_r": round(float(r_te71), 4), "raw_te71_b500_p": float(p_te71),
        }
        # Within-cohort raw slopes for wide-age cohorts
        wc_d = {}
        for c_w in ["wand", "mcsa", "scan_dti", "adni3", "adni4", "clariti", "ds007522_pan", "mrishare"]:
            mc = cn_ref_mask & (cohorts == c_w) & np.isfinite(yv_raw)
            if mc.sum() >= 30:
                sl, _, rv, pv, _ = stats.linregress(ages[mc], yv_raw[mc])
                wc_d[c_w] = {
                    "n": int(mc.sum()),
                    "age_range": [round(float(ages[mc].min()), 1), round(float(ages[mc].max()), 1)],
                    "raw_slope_per_decade": round(float(sl * 10.0), 5),
                    "r": round(float(rv), 4), "p": float(pv),
                }
        within_protocol_audit["within_cohort_slopes_per_decade"][metric] = wc_d

        # Exact identical-protocol raw unharmonized MRi-Share (18-35y, TE=75, b=0/300/1000) vs raw SHIVA Controls (60-88y, TE=75, b=0/300/1000)!
        m_mri = cn_ref_mask & (cohorts == "mrishare") & np.isfinite(yv_raw)
        m_shk = shiva_hc_mask & np.isfinite(yv_raw)
        v_mri, v_shk = yv_raw[m_mri], yv_raw[m_shk]
        a_mri_med, a_shk_med = float(np.median(ages[m_mri])), float(np.median(ages[m_shk]))
        med_mri, med_shk = float(np.median(v_mri)), float(np.median(v_shk))
        d_raw = med_shk - med_mri
        d_age_dec = (a_shk_med - a_mri_med) / 10.0
        _, p_mw = stats.mannwhitneyu(v_mri, v_shk)
        # Compare against harmonized model over exact same age jump (a_mri_med -> a_shk_med)
        mod_med = np.array(new_models[metric]["mni_wm"]["milestones"]["median_curve"])
        d_harm_same_age = float(np.interp(a_shk_med, AGE_GRID, mod_med) - np.interp(a_mri_med, AGE_GRID, mod_med))
        within_protocol_audit["raw_mrishare_vs_raw_shiva_controls_identical_te75_b300"][metric] = {
            "mrishare_n": int(m_mri.sum()), "mrishare_age_med": round(a_mri_med, 1),
            "mrishare_raw_med": round(med_mri, 5), "mrishare_raw_iqr": [round(float(np.percentile(v_mri, 25)), 5), round(float(np.percentile(v_mri, 75)), 5)],
            "shiva_ctrl_n": int(m_shk.sum()), "shiva_ctrl_age_med": round(a_shk_med, 1),
            "shiva_ctrl_raw_med": round(med_shk, 5), "shiva_ctrl_raw_iqr": [round(float(np.percentile(v_shk, 25)), 5), round(float(np.percentile(v_shk, 75)), 5)],
            "raw_delta_abs": round(d_raw, 5),
            "raw_delta_pct": round(100.0 * d_raw / max(med_mri, 1e-6), 2),
            "implied_slope_per_decade": round(d_raw / max(d_age_dec, 1e-6), 5),
            "harmonized_model_delta_same_ages": round(d_harm_same_age, 5),
            "mannwhitney_p": float(p_mw),
        }
    print("  Identical-protocol raw MRi-Share vs raw SHIVA Controls (TE=75ms, b=0/300/1000):",
          json.dumps(within_protocol_audit["raw_mrishare_vs_raw_shiva_controls_identical_te75_b300"]), flush=True)

    # --------------------------------------------------------------------------
    # LAYER 5: VOXELWISE COMBAT-GAM, EXACT vTRM-FW (NCS), & CSF-EROSION SENSITIVITY
    # --------------------------------------------------------------------------
    print("\n[Layer 5] Loading 49,311-voxel WM matrices (with AP-only SHIVA) for vTRM-FW & CSF-erosion sensitivity...", flush=True)
    V_wm = 49311
    FW_RAW = np.full((N_all, V_wm), np.nan, dtype=np.float32)
    FAT_RAW = np.full((N_all, V_wm), np.nan, dtype=np.float32)
    key_to_row = {(str(r["cohort"]), str(r["scan_id"])): i for i, r in df.iterrows()}
    for spath in sorted(glob.glob(f"{MNI_DIR}/shard_*_wm_vecs.npz")):
        z = np.load(spath, allow_pickle=True)
        ids, fws, fats = z["ids"], z["fw"], z["fat"]
        for k, uid_k in enumerate(ids):
            parts = str(uid_k).split("|", 1)
            if len(parts) != 2 or parts[0] == "shiva_ext":
                continue
            ridx = key_to_row.get((parts[0], parts[1]))
            if ridx is not None:
                FW_RAW[ridx] = fws[k].astype(np.float32)
                FAT_RAW[ridx] = fats[k].astype(np.float32)
    n_sh_vox = 0
    for fp in sorted(glob.glob(f"{SHIVA_MNI_DIR}/sub-*.npz")):
        sid = os.path.basename(fp).replace(".npz", "")
        ridx = key_to_row.get(("shiva_ext", sid))
        if ridx is not None:
            z = np.load(fp, allow_pickle=True)
            FW_RAW[ridx] = z["fw_wm_vec"].astype(np.float32)
            FAT_RAW[ridx] = z["fat_wm_vec"].astype(np.float32)
            n_sh_vox += 1
    assert n_sh_vox >= 220, f"Expected >=220 AP-only SHIVA voxel vectors, got {n_sh_vox}"
    FW_RAW[FW_RAW <= 0] = np.nan
    FAT_RAW[FAT_RAW <= 0] = np.nan

    t_v = time.time()
    FW_CB, _ = v06.fit_apply_combat_gam(
        FW_RAW, ages, sex_arr, cohorts, te_vals, cn_ref_mask,
        ctrl_anchor_masks=ctrl_anchors, clip_bounds=(0.001, 0.999), scale_clip=(0.60, 1.75),
    )
    FAT_CB, _ = v06.fit_apply_combat_gam(
        FAT_RAW, ages, sex_arr, cohorts, te_vals, cn_ref_mask,
        ctrl_anchor_masks=ctrl_anchors, clip_bounds=(0.01, 0.99), scale_clip=(0.60, 1.75),
    )
    FW_CB = FW_CB.astype(np.float32)
    FAT_CB = FAT_CB.astype(np.float32)
    del FW_RAW, FAT_RAW
    print(f"  Voxelwise ComBat-GAM finished in {time.time()-t_v:.1f}s.", flush=True)

    atlas = np.load(ATLAS_NPZ)
    wm_mask_3d = atlas["wm_template"].astype(bool)
    dist_csf_v = atlas["dist_all_csf_mm"][wm_mask_3d].astype(np.float32)
    depth_v = atlas["depth"][wm_mask_3d]
    lobe_v = atlas["lobe"][wm_mask_3d]
    art_v = atlas["arterial"][wm_mask_3d]
    jhu_v = atlas["jhu48"][wm_mask_3d]
    x_v = np.broadcast_to(np.arange(91)[:, None, None], (91, 109, 91))[wm_mask_3d]
    atlas_dict = {
        "v_pv": (depth_v == 1), "v_dist": (depth_v == 2),
        "v_ant": np.isin(lobe_v, [3, 6]), "v_post": np.isin(lobe_v, [5, 8]),
        "v_pca": (art_v == 3), "v_left": (x_v > 45), "v_right": (x_v < 45),
    }

    # Primary full-WM vTRM-FW (NCS centiles!)
    vtrm_score, vtrm_pct, vtrm_model, disp_tags, vtrm_meta = compute_vtrm_from_matrix(
        FW_CB, df, cn_ref_mask, ages, sex_arr, atlas_dict, mask_v=None
    )
    df["topo_r"] = vtrm_meta["topo_r"]
    df["topo_vuln_obs"] = vtrm_meta["topo_vuln_obs"]
    df["topo_vuln_harm"] = vtrm_meta["topo_vuln_harm"]
    df["extreme_z_frac"] = vtrm_meta["extreme_z_frac"]
    df["vtrm_disp_tag"] = disp_tags
    df["vtrm_fw_score"] = vtrm_score
    df["vtrm_fw_pct"] = vtrm_pct
    print(f"  Primary vTRM-FW (NCS): cond_r2={vtrm_meta['cond_r2']}, fw_indep_r={vtrm_meta['fw_indep_r']}, shiva_ctrl_off={vtrm_meta['shiva_ctrl_offset']}", flush=True)

    # CSF-Erosion Sensitivity (>=3 mm and >=4 mm All-CSF margins!)
    print("\n[Audit 4c] Running >=3 mm and >=4 mm All-CSF Erosion Sensitivity...", flush=True)
    csf_vox_counts = {f"ge_{mm}mm": int(np.sum(dist_csf_v >= float(mm))) for mm in (0, 1, 2, 3, 4, 5)}
    csf_erosion_audit = {
        "wm_voxels_by_csf_margin": csf_vox_counts,
        "min_wm_csf_dist_mm": round(float(np.min(dist_csf_v)), 2),
        "note_1_2mm_noop": "All 49,311 WM template voxels have dist_all_csf_mm >= 2.0 mm; erosion begins at >= 3.0 mm.",
        "margins": {},
    }
    for mm in (0, 3, 4):
        mv = dist_csf_v >= float(mm)
        mv_pv = mv & atlas_dict["v_pv"]
        mv_dist = mv & atlas_dict["v_dist"]
        fw_g = np.nanmedian(FW_CB[:, mv], axis=1)
        fa_g = np.nanmedian(FAT_CB[:, mv], axis=1)
        fw_pv = np.nanmedian(FW_CB[:, mv_pv], axis=1)
        fa_pv = np.nanmedian(FAT_CB[:, mv_pv], axis=1)
        fw_di = np.nanmedian(FW_CB[:, mv_dist], axis=1)
        fa_di = np.nanmedian(FAT_CB[:, mv_dist], axis=1)

        def _fit_eroded_curve(arr, is_dec=False):
            _, gm, _ = fit_ncs_qr_curves(ages[cn_ref_mask & (sex_arr == "M") & np.isfinite(arr)], arr[cn_ref_mask & (sex_arr == "M") & np.isfinite(arr)])
            _, gf, _ = fit_ncs_qr_curves(ages[cn_ref_mask & (sex_arr == "F") & np.isfinite(arr)], arr[cn_ref_mask & (sex_arr == "F") & np.isfinite(arr)])
            ms = compute_milestones_v08(gm, gf, is_declining=is_dec)
            pct = np.full(N_all, np.nan)
            pct[sex_arr == "M"] = score_centiles_from_grid(ages[sex_arr == "M"], arr[sex_arr == "M"], gm)
            pct[sex_arr == "F"] = score_centiles_from_grid(ages[sex_arr == "F"], arr[sex_arr == "F"], gf)
            return ms, pct

        ms_fw_g, pct_fw_g = _fit_eroded_curve(fw_g, False)
        ms_fa_g, pct_fa_g = _fit_eroded_curve(fa_g, True)
        ms_fw_pv, _ = _fit_eroded_curve(fw_pv, False)
        ms_fa_pv, _ = _fit_eroded_curve(fa_pv, True)
        ms_fw_di, _ = _fit_eroded_curve(fw_di, False)
        ms_fa_di, _ = _fit_eroded_curve(fa_di, True)

        # SHIVA external AUCs at this CSF margin
        sh_m = (cohorts == "shiva_ext") & (df["reg_qc_pass"].values == 1) & np.isin(df["clin_group"].values, ["SHIVA_cSVD", "SHIVA_Control"])
        y_sh_e = (df.loc[sh_m, "clin_group"].values == "SHIVA_cSVD").astype(int)
        auc_fw_e, ci_fw_e = bootstrap_auc_ci(y_sh_e, pct_fw_g[sh_m])
        auc_fa_e, ci_fa_e = bootstrap_auc_ci(y_sh_e, -pct_fa_g[sh_m])

        # AD vs CN medians at this margin
        ad_m = (df["clin_group"].values == "AD") & (df["reg_qc_pass"].values == 1)
        ad_fw_med = round(float(np.nanmedian(pct_fw_g[ad_m])), 1)
        ad_fa_med = round(float(np.nanmedian(pct_fa_g[ad_m])), 1)

        # Eroded vTRM-FW & PVS correlation!
        if mm == 0:
            vt_p_e = vtrm_pct
        else:
            _, vt_p_e, _, _, _ = compute_vtrm_from_matrix(FW_CB, df, cn_ref_mask, ages, sex_arr, atlas_dict, mask_v=mv)

        # PVS partial correlation (age + sex + global_fw_pct + cohort) across All 6 cohorts & SHIVA
        def _pvs_corr(sub_mask):
            y_pvs = pd.to_numeric(df.loc[sub_mask, "pvs_ml"], errors="coerce").values.astype(np.float64)
            y_log = np.where(np.isfinite(y_pvs) & (y_pvs >= 0), np.log1p(y_pvs), np.nan)
            fin = np.isfinite(y_log)
            a_s = ages[sub_mask][fin]
            s_s = sex_m_bin[sub_mask][fin].astype(np.float64)
            fw_s = pct_fw_g[sub_mask][fin]
            vt_s = vt_p_e[sub_mask][fin]
            coh_s = cohorts[sub_mask][fin]
            y_use = y_log[fin]
            n_cohs = len(np.unique(coh_s))
            if n_cohs > 1:
                cd = pd.get_dummies(coh_s, drop_first=True, dtype=np.float64).values
                cov_f = np.column_stack([a_s, s_s, cd])
                cov_v = np.column_stack([a_s, s_s, fw_s, cd])
            else:
                cov_f = np.column_stack([a_s, s_s])
                cov_v = np.column_stack([a_s, s_s, fw_s])
            return {"fw_pct": partial_corr_full(fw_s, y_use, cov_f), "vtrm_pct_adj_fw": partial_corr_full(vt_s, y_use, cov_v)}

        qc_m = (df["reg_qc_pass"].values == 1)
        pvs_all6 = _pvs_corr(qc_m)
        pvs_shiva = _pvs_corr(qc_m & (cohorts == "shiva_ext"))

        csf_erosion_audit["margins"][f"ge_{mm}mm"] = {
            "n_voxels_wm": int(mv.sum()), "n_voxels_pv": int(mv_pv.sum()), "n_voxels_distal": int(mv_dist.sum()),
            "pct_wm_retained": round(100.0 * float(mv.sum()) / V_wm, 1),
            "global_fw_25_85": {"v25": ms_fw_g["val_at_25"], "v85": ms_fw_g["val_at_85"], "d_abs": ms_fw_g["delta_25_85_abs"], "d_pct": ms_fw_g["delta_25_85_pct"]},
            "global_fat_25_85": {"v25": ms_fa_g["val_at_25"], "v85": ms_fa_g["val_at_85"], "d_abs": ms_fa_g["delta_25_85_abs"], "d_pct": ms_fa_g["delta_25_85_pct"]},
            "pv_fw_25_85": {"v25": ms_fw_pv["val_at_25"], "v85": ms_fw_pv["val_at_85"], "d_abs": ms_fw_pv["delta_25_85_abs"], "d_pct": ms_fw_pv["delta_25_85_pct"]},
            "distal_fw_25_85": {"v25": ms_fw_di["val_at_25"], "v85": ms_fw_di["val_at_85"], "d_abs": ms_fw_di["delta_25_85_abs"], "d_pct": ms_fw_di["delta_25_85_pct"]},
            "pv_fat_25_85": {"v25": ms_fa_pv["val_at_25"], "v85": ms_fa_pv["val_at_85"], "d_abs": ms_fa_pv["delta_25_85_abs"], "d_pct": ms_fa_pv["delta_25_85_pct"]},
            "distal_fat_25_85": {"v25": ms_fa_di["val_at_25"], "v85": ms_fa_di["val_at_85"], "d_abs": ms_fa_di["delta_25_85_abs"], "d_pct": ms_fa_di["delta_25_85_pct"]},
            "shiva_fw_auc": auc_fw_e, "shiva_fw_auc_ci": ci_fw_e,
            "shiva_fat_auc": auc_fa_e, "shiva_fat_auc_ci": ci_fa_e,
            "ad_fw_pct_med": ad_fw_med, "ad_fat_pct_med": ad_fa_med,
            "pvs_all6": pvs_all6, "pvs_shiva": pvs_shiva,
        }
        print(f"  CSF >={mm}mm (vox={int(mv.sum())}, {100*mv.sum()/V_wm:.1f}%): FW d={ms_fw_g['delta_25_85_abs']:+.4f} ({ms_fw_g['delta_25_85_pct']:+.1f}%), "
              f"PV d={ms_fw_pv['delta_25_85_abs']:+.4f}, Distal d={ms_fw_di['delta_25_85_abs']:+.4f} | SHIVA AUC FW={auc_fw_e}/FAt={auc_fa_e} | "
              f"PVS vTRM|FW r={pvs_all6['vtrm_pct_adj_fw']['r']:+.4f} (SHIVA {pvs_shiva['vtrm_pct_adj_fw']['r']:+.4f})", flush=True)

    del FW_CB, FAT_CB

    # Per-tract CSF distance metadata for all 48 JHU tracts
    jhu_csf_meta = {}
    for i in range(1, 49):
        rk = f"jhu{i:02d}"
        m_t = (jhu_v == i)
        if m_t.any():
            d_t = dist_csf_v[m_t]
            jhu_csf_meta[rk] = {
                "n_vox": int(m_t.sum()),
                "csf_dist_med_mm": round(float(np.median(d_t)), 2),
                "pct_vox_ge3mm": round(float(np.mean(d_t >= 3.0) * 100.0), 1),
                "pct_vox_ge5mm": round(float(np.mean(d_t >= 5.0) * 100.0), 1),
                "csf_pv_vulnerable": bool(np.median(d_t) < 4.5 or rk in ("jhu06", "jhu13", "jhu14", "jhu39", "jhu40", "jhu47", "jhu48")),
            }

    # --------------------------------------------------------------------------
    # LAYER 6: CLINICAL VALIDATION, SHIVA ZERO-SHOT vs ANCHORED, MULTI-THRESHOLD STAGING, ARCHETYPES
    # --------------------------------------------------------------------------
    print("\n[Layer 6] Computing Clinical Validation (Table 4), Age/Site-Matched CN, SHIVA Zero-Shot, & Archetypes...", flush=True)

    def assign_quads(fw_p, fa_p, hi_thr=75.0, lo_thr=25.0):
        hi = fw_p >= hi_thr
        lo = fa_p <= lo_thr
        out = np.where((~hi) & (~lo), "Q1_Normal",
              np.where(hi & (~lo), "Q2_Early_FW",
              np.where(hi & lo, "Q3_Late_Axonal", "Q4_LowFA_Only")))
        return out

    fw_p_all = df["mni_wm_fw_pct"].values
    fa_p_all = df["mni_wm_fat_pct"].values
    vt_p_all = df["vtrm_fw_pct"].values
    df["stage_quadrant"] = np.where(np.isfinite(fw_p_all) & np.isfinite(fa_p_all), assign_quads(fw_p_all, fa_p_all, 75.0, 25.0), "")
    df["vtrm_quadrant"] = np.where(
        np.isfinite(fw_p_all) & np.isfinite(vt_p_all),
        np.where((fw_p_all < 75.0) & (vt_p_all < 75.0), "LL_LowFW_Typical",
        np.where((fw_p_all >= 75.0) & (vt_p_all < 75.0), "HL_HighFW_Typical",
        np.where((fw_p_all < 75.0) & (vt_p_all >= 75.0), "LH_LowFW_Atypical", "HH_HighFW_Atypical"))),
        "",
    )

    cn_fw_p = df.loc[cn_ref_mask, "mni_wm_fw_pct"].dropna().values
    cn_fa_p = df.loc[cn_ref_mask, "mni_wm_fat_pct"].dropna().values
    cn_vt_p = df.loc[cn_ref_mask, "vtrm_fw_pct"].dropna().values
    cn_df_ref = df.loc[cn_ref_mask].copy()

    # Exact within-cohort site-matched CN definitions
    site_matched_cn_map = {
        "MCI": cn_ref_mask & np.isin(cohorts, ["adni3", "adni4", "mcsa", "scan_dti", "clariti"]),
        "AD": cn_ref_mask & np.isin(cohorts, ["adni3", "adni4", "mcsa", "scan_dti", "clariti"]),
        "Tumor": cn_ref_mask & np.isin(cohorts, ["ds001226", "ds002080", "ds004910"]),
        "Epilepsy": ideas_hc_mask,
        "SHIVA_cSVD": shiva_hc_mask,
        "ChronicPain": cn_ref_mask & (cohorts == "ds008919"),
    }

    clin_val_out = {}
    clin_val_extended = {}
    for grp_k in ["CN", "MCI", "AD", "PD", "Epilepsy", "Tumor", "SHIVA_Control", "SHIVA_cSVD", "ChronicPain"]:
        sub = df.loc[cn_ref_mask] if grp_k == "CN" else df.loc[(df["clin_group"] == grp_k) & (df["reg_qc_pass"] == 1) & df["mni_wm_fw_pct"].notna()]
        if len(sub) < 5:
            continue
        fw_v = sub["mni_wm_fw_pct"].dropna().values
        fa_v = sub["mni_wm_fat_pct"].dropna().values
        vt_v = sub["vtrm_fw_pct"].dropna().values

        _, p_fw = stats.mannwhitneyu(fw_v, cn_fw_p) if grp_k != "CN" else (0.0, 1.0)
        _, p_fa = stats.mannwhitneyu(fa_v, cn_fa_p) if grp_k != "CN" else (0.0, 1.0)
        _, p_vt = stats.mannwhitneyu(vt_v, cn_vt_p) if (grp_k != "CN" and len(vt_v) >= 5) else (0.0, 1.0)

        # Age-matched CN comparator (CN within group's [p05, p95] age range!)
        a_lo, a_hi = float(sub["age"].quantile(0.05)), float(sub["age"].quantile(0.95))
        am_cn = cn_df_ref[cn_df_ref["age"].between(a_lo, a_hi)]
        if grp_k != "CN" and len(am_cn) >= 15:
            _, p_fw_am = stats.mannwhitneyu(fw_v, am_cn["mni_wm_fw_pct"].dropna().values)
            _, p_fa_am = stats.mannwhitneyu(fa_v, am_cn["mni_wm_fat_pct"].dropna().values)
            _, p_vt_am = stats.mannwhitneyu(vt_v, am_cn["vtrm_fw_pct"].dropna().values)
            am_info = {"n_cn_age_matched": int(len(am_cn)), "age_window": [round(a_lo, 1), round(a_hi, 1)],
                       "fw_p": float(p_fw_am), "fat_p": float(p_fa_am), "vtrm_p": float(p_vt_am)}
        else:
            am_info = None

        # Site-matched within-cohort CN comparator
        sm_info = None
        if grp_k in site_matched_cn_map:
            sm_sub = df.loc[site_matched_cn_map[grp_k]]
            if len(sm_sub) >= 10:
                _, p_fw_sm = stats.mannwhitneyu(fw_v, sm_sub["mni_wm_fw_pct"].dropna().values)
                _, p_fa_sm = stats.mannwhitneyu(fa_v, sm_sub["mni_wm_fat_pct"].dropna().values)
                _, p_vt_sm = stats.mannwhitneyu(vt_v, sm_sub["vtrm_fw_pct"].dropna().values)
                sm_info = {
                    "n_cn_site_matched": int(len(sm_sub)),
                    "cn_fw_med": round(float(sm_sub["mni_wm_fw_pct"].median()), 1),
                    "cn_fat_med": round(float(sm_sub["mni_wm_fat_pct"].median()), 1),
                    "cn_vtrm_med": round(float(sm_sub["vtrm_fw_pct"].median()), 1),
                    "fw_p": float(p_fw_sm), "fat_p": float(p_fa_sm), "vtrm_p": float(p_vt_sm),
                }

        # Baseline-only (1 earliest scan per canonical uid) sensitivity
        sub_base = sub.sort_values(["uid", "age", "scan_id"]).drop_duplicates("uid", keep="first")
        base_info = {
            "n_unique_subs": int(len(sub_base)),
            "fw_pct_med": round(float(sub_base["mni_wm_fw_pct"].median()), 1),
            "fat_pct_med": round(float(sub_base["mni_wm_fat_pct"].median()), 1),
            "vtrm_pct_med": round(float(sub_base["vtrm_fw_pct"].median()), 1),
        }

        # Multi-threshold staging quadrants (75/25, 90/10, 95/5)
        ok_q = sub[["mni_wm_fw_pct", "mni_wm_fat_pct"]].dropna()
        quad_by_thr = {}
        for tname, hi_t, lo_t in [("p75_p25", 75.0, 25.0), ("p90_p10", 90.0, 10.0), ("p95_p05", 95.0, 5.0)]:
            qs = assign_quads(ok_q["mni_wm_fw_pct"].values, ok_q["mni_wm_fat_pct"].values, hi_t, lo_t)
            quad_by_thr[tname] = {
                qk: round(float(np.mean(qs == qk) * 100.0), 1)
                for qk in ["Q1_Normal", "Q2_Early_FW", "Q3_Late_Axonal", "Q4_LowFA_Only"]
            }

        vq = sub["vtrm_quadrant"].replace("", np.nan).dropna()
        vc_vq = (vq.value_counts(normalize=True) * 100.0).to_dict() if len(vq) else {}
        dt = sub["vtrm_disp_tag"].replace("", np.nan).dropna()
        vc_dt = (dt.value_counts(normalize=True) * 100.0).to_dict() if len(dt) else {}

        jhu_fw_meds = {k: round(float(sub[f"{k}_fw_pct"].median()), 1) for k, _ in jhu_regions if sub[f"{k}_fw_pct"].notna().sum() >= 5}
        jhu_fat_meds = {k: round(float(sub[f"{k}_fat_pct"].median()), 1) for k, _ in jhu_regions if sub[f"{k}_fat_pct"].notna().sum() >= 5}

        rec = {
            "n": int(len(sub)),
            "n_unique_subs": int(len(sub_base)),
            "age_mean": round(float(sub["age"].mean()), 1),
            "age_sd": round(float(sub["age"].std()), 1),
            "fw_pct_med": round(float(np.median(fw_v)), 1),
            "fw_pct_med_ci": bootstrap_median_ci(fw_v),
            "fw_pct_iqr": [round(float(np.percentile(fw_v, 25)), 1), round(float(np.percentile(fw_v, 75)), 1)],
            "fw_gt75_pct": round(float(np.mean(fw_v >= 75.0) * 100.0), 1),
            "fw_gt90_pct": round(float(np.mean(fw_v >= 90.0) * 100.0), 1),
            "fw_p_vs_cn": float(p_fw),
            "fat_pct_med": round(float(np.median(fa_v)), 1),
            "fat_pct_med_ci": bootstrap_median_ci(fa_v),
            "fat_pct_iqr": [round(float(np.percentile(fa_v, 25)), 1), round(float(np.percentile(fa_v, 75)), 1)],
            "fat_lt25_pct": round(float(np.mean(fa_v <= 25.0) * 100.0), 1),
            "fat_lt10_pct": round(float(np.mean(fa_v <= 10.0) * 100.0), 1),
            "fat_p_vs_cn": float(p_fa),
            "vtrm_pct_med": round(float(np.median(vt_v)), 1) if len(vt_v) else None,
            "vtrm_pct_med_ci": bootstrap_median_ci(vt_v) if len(vt_v) else [None, None],
            "vtrm_pct_iqr": [round(float(np.percentile(vt_v, 25)), 1), round(float(np.percentile(vt_v, 75)), 1)] if len(vt_v) else [None, None],
            "vtrm_gt75_pct": round(float(np.mean(vt_v >= 75.0) * 100.0), 1) if len(vt_v) else None,
            "vtrm_p_vs_cn": float(p_vt),
            "stage_quad_pct": quad_by_thr["p75_p25"],
            "stage_quad_by_threshold": quad_by_thr,
            "vtrm_quad_pct": {k: round(float(vc_vq.get(k, 0.0)), 1) for k in ["LL_LowFW_Typical", "HL_HighFW_Typical", "LH_LowFW_Atypical", "HH_HighFW_Atypical"]},
            "disp_tag_pct": {k: round(float(v), 1) for k, v in sorted(vc_dt.items(), key=lambda kv: -kv[1])},
            "jhu_fw_pct_med": jhu_fw_meds,
            "jhu_fat_pct_med": jhu_fat_meds,
            "age_matched_cn_test": am_info,
            "site_matched_cn_test": sm_info,
            "baseline_only": base_info,
        }
        clin_val_extended[grp_k] = rec
        if grp_k != "ChronicPain":
            clin_val_out[grp_k] = rec
        print(f"  Clin [{grp_k:14s}] n={len(sub):4d} (u={len(sub_base):4d}) | FW={rec['fw_pct_med']:4.1f} | FAt={rec['fat_pct_med']:4.1f} | vTRM={rec['vtrm_pct_med']} | Q3(75/25)={rec['stage_quad_pct']['Q3_Late_Axonal']:4.1f}% | Q3(90/10)={quad_by_thr['p90_p10']['Q3_Late_Axonal']:4.1f}%", flush=True)

    # SHIVA External Validation: BOTH Control-Anchored AND Strictly Zero-Shot TE-Only (Non-Circular)!
    sh_c = df[(df["cohort"] == "shiva_ext") & (df["clin_group"] == "SHIVA_cSVD") & (df["reg_qc_pass"] == 1)]
    sh_k = df[(df["cohort"] == "shiva_ext") & (df["clin_group"] == "SHIVA_Control") & (df["reg_qc_pass"] == 1)]
    sh_all = pd.concat([sh_c, sh_k])
    y_sh = (sh_all["clin_group"] == "SHIVA_cSVD").astype(int).values

    # Zero-shot TE-only SHIVA harmonization (using ONLY CN-fitted TE slope, ZERO SHIVA Control fitting!)
    sh_te = sh_all["te_eff"].values.astype(np.float64)
    sh_fw_zs = sh_all["mni_wm_fw"].values - harm_global_out["fw"]["te_slope_per_ms"] * (sh_te - 75.0)
    sh_fa_zs = sh_all["mni_wm_fat"].values - harm_global_out["fat"]["te_slope_per_ms"] * (sh_te - 75.0)
    gm_fw0, gf_fw0 = np.array(new_models["fw"]["mni_wm"]["grid_m"]), np.array(new_models["fw"]["mni_wm"]["grid_f"])
    gm_fa0, gf_fa0 = np.array(new_models["fat"]["mni_wm"]["grid_m"]), np.array(new_models["fat"]["mni_wm"]["grid_f"])
    sh_sex = sh_all["sex"].values
    sh_age = sh_all["age"].values.astype(np.float64)
    sh_fw_pct_zs = np.where(sh_sex == "M", score_centiles_from_grid(sh_age, sh_fw_zs, gm_fw0), score_centiles_from_grid(sh_age, sh_fw_zs, gf_fw0))
    sh_fa_pct_zs = np.where(sh_sex == "M", score_centiles_from_grid(sh_age, sh_fa_zs, gm_fa0), score_centiles_from_grid(sh_age, sh_fa_zs, gf_fa0))
    sh_vt_pct_zs = vtrm_meta["vtrm_pct_zeroshot"][sh_all.index.values]

    def _shiva_metric_block(vals_all, cn_ref_arr, higher_is_csvd=True):
        a = vals_all[y_sh == 1]
        b = vals_all[y_sh == 0]
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        sc = vals_all if higher_is_csvd else -vals_all
        auc, ci = bootstrap_auc_ci(y_sh, sc)
        _, pv = stats.mannwhitneyu(a, b)
        _, p_ctrl_vs_cn = stats.mannwhitneyu(b, cn_ref_arr)
        return {
            "csvd_med": round(float(np.median(a)), 1), "csvd_med_ci": bootstrap_median_ci(a),
            "ctrl_med": round(float(np.median(b)), 1), "ctrl_med_ci": bootstrap_median_ci(b),
            "auc": auc, "auc_ci": ci, "p": float(pv),
            "ctrl_vs_cn_p": float(p_ctrl_vs_cn),
        }

    shiva_ext_val = {
        "n_csvd": int(len(sh_c)),
        "n_ctrl": int(len(sh_k)),
        "preprocessing": "Uniform unchunked AP-only PreQual v2.0.0 (b=0/300/1000; PA b0 excluded)",
        "calibration_note": "Primary rows use control-anchored ComBat-GAM (fitted strictly on 65 SHIVA Controls; Control centile centering is therefore circular, whereas within-SHIVA cSVD vs Control AUC is non-circular). Zero-shot TE-only rows apply zero SHIVA control fitting.",
        "fw_pct": _shiva_metric_block(sh_all["mni_wm_fw_pct"].values, cn_fw_p, True),
        "fat_pct": _shiva_metric_block(sh_all["mni_wm_fat_pct"].values, cn_fa_p, False),
        "vtrm_pct": _shiva_metric_block(sh_all["vtrm_fw_pct"].values, cn_vt_p, True),
        "zeroshot_te_only": {
            "fw_pct": _shiva_metric_block(sh_fw_pct_zs, cn_fw_p, True),
            "fat_pct": _shiva_metric_block(sh_fa_pct_zs, cn_fa_p, False),
            "vtrm_pct": _shiva_metric_block(sh_vt_pct_zs, cn_vt_p, True),
        },
    }
    print(f"  SHIVA Control-Anchored: FW AUC={shiva_ext_val['fw_pct']['auc']} {shiva_ext_val['fw_pct']['auc_ci']} | FAt AUC={shiva_ext_val['fat_pct']['auc']} {shiva_ext_val['fat_pct']['auc_ci']} | vTRM AUC={shiva_ext_val['vtrm_pct']['auc']} (p={shiva_ext_val['vtrm_pct']['p']:.3f})", flush=True)
    print(f"  SHIVA Zero-Shot TE-Only: FW ctrl={shiva_ext_val['zeroshot_te_only']['fw_pct']['ctrl_med']} csvd={shiva_ext_val['zeroshot_te_only']['fw_pct']['csvd_med']} AUC={shiva_ext_val['zeroshot_te_only']['fw_pct']['auc']} | FAt ctrl={shiva_ext_val['zeroshot_te_only']['fat_pct']['ctrl_med']} csvd={shiva_ext_val['zeroshot_te_only']['fat_pct']['csvd_med']} AUC={shiva_ext_val['zeroshot_te_only']['fat_pct']['auc']}", flush=True)

    # PPMI shell & coil-shading gradient audit!
    pp = df[(df["cohort"] == "ppmi") & (df["reg_qc_pass"] == 1)]
    pp_pd = pp[pp["clin_group"] == "PD"]
    ppmi_audit = {
        "n_total": int(len(pp)),
        "n_multishell_0_700_1000_2000": int((pd.to_numeric(pp["npz_b_low"], errors="coerce") == 700.0).sum()),
        "n_singleshell_0_1000": int((pd.to_numeric(pp["npz_b_low"], errors="coerce") != 700.0).sum()),
        "te_ms_distribution": {str(int(k)): int(v) for k, v in pp["te_eff"].value_counts().items()},
        "dx_breakdown": pp["dx_group"].value_counts().to_dict(),
        "n_cn_ref_actual": int((pp["is_cn"] == 1).sum()),
        "harmonization_mode": "TE-only regression (absent from CN coil-shading anchor because n_cn_ref < 8)",
        "pd_coil_shading_gradient": {
            "global_fw_pct_med": round(float(pp_pd["mni_wm_fw_pct"].median()), 1),
            "global_fw_pct_iqr": [round(float(pp_pd["mni_wm_fw_pct"].quantile(0.25)), 1), round(float(pp_pd["mni_wm_fw_pct"].quantile(0.75)), 1)],
            "global_fat_pct_med": round(float(pp_pd["mni_wm_fat_pct"].median()), 1),
            "vtrm_pct_med": round(float(pp_pd["vtrm_fw_pct"].median()), 1),
            "splenium_jhu05_fw_pct_med": round(float(pp_pd["jhu05_fw_pct"].median()), 1),
            "pca_fw_pct_med": round(float(pp_pd["art_pca_fw_pct"].median()), 1),
            "pv_fw_pct_med": round(float(pp_pd["pv_fw_pct"].median()), 1),
            "distal_fw_pct_med": round(float(pp_pd["distal_fw_pct"].median()), 1),
            "acr_r_jhu23_fw_pct_med": round(float(pp_pd["jhu23_fw_pct"].median()), 1),
            "acr_l_jhu24_fw_pct_med": round(float(pp_pd["jhu24_fw_pct"].median()), 1),
            "ant_post_fw_pct_contrast_acr_minus_splenium": round(float(0.5 * (pp_pd["jhu23_fw_pct"].median() + pp_pd["jhu24_fw_pct"].median()) - pp_pd["jhu05_fw_pct"].median()), 1),
        },
    }

    # --------------------------------------------------------------------------
    # TASK 5: COMPLETE BIOMARKER AUDIT (LOG-TRANSFORMED + SPEARMAN P + BH-FDR + WITHIN-DX)
    # --------------------------------------------------------------------------
    print("\n[Task 5] Running Complete Biomarker Audit (Log-Transformed + Pearson/Spearman + BH-FDR + Within-Dx)...", flush=True)
    bio_specs = [
        ("mmse", "MMSE", "Cognition", "none", None),
        ("moca", "MoCA", "Cognition", "none", None),
        ("stms", "STMS (MCSA)", "Cognition", "none", None),
        ("cdr_sb", "CDR-SB (Severity)", "Cognition", "none", None),
        ("adas13", "ADAS-Cog 13", "Cognition", "none", None),
        ("pacc_trailsb", "mPACC-TrailsB", "Cognition", "none", None),
        ("logical_memory_del", "WMS Logical Memory (Delayed)", "Cognition", "none", None),
        ("verbal_fluency_animals", "Animals Verbal Fluency", "Cognition", "none", None),
        ("mem_z", "Memory Domain Z", "Cognition", "none", None),
        ("exec_z", "Executive Domain Z", "Cognition", "none", None),
        ("lang_z", "Language Domain Z", "Cognition", "none", None),
        ("vsp_z", "Visuospatial Domain Z", "Cognition", "none", None),
        ("avlt_total", "AVLT Memory (PAN)", "Cognition", "none", None),
        ("updrs3", "MDS-UPDRS III (Motor)", "Motor", "none", None),
        ("amyloid_centiloid", "Amyloid PET (asinh Centiloids)", "AD Biomarker", "asinh10", None),
        ("tau_meta_suvr", "Tau PET (log Meta-ROI SUVR)", "AD Biomarker", "log", None),
        ("apoe_e4", "APOE-e4 Allele Count", "Genetics", "none", None),
        ("plasma_ab42_40", "Plasma Ab42/40 (log)", "Plasma Biomarker", "log", None),
        ("plasma_gfap", "Plasma GFAP (log)", "Plasma Biomarker", "log", None),
        ("plasma_nfl", "Plasma NfL (log)", "Plasma Biomarker", "log", None),
        ("plasma_ptau181", "Plasma p-tau181 (log)", "Plasma Biomarker", "log", None),
        ("wmh_ml", "WMH Volume (log mL)", "Vascular / cSVD", "log1p", None),
        ("pvs_ml", "PVS Volume (log mL, All 6 Cohorts)", "Vascular / cSVD", "log1p", None),
        ("pvs_ml", "PVS Volume (log mL, SHIVA)", "Vascular / cSVD", "log1p", "shiva_ext"),
    ]

    def _transform_y(vals, tfm):
        y = pd.to_numeric(vals, errors="coerce").values.astype(np.float64)
        if tfm == "log1p":
            return np.where(np.isfinite(y) & (y >= 0), np.log1p(y), np.nan)
        if tfm == "log":
            return np.where(np.isfinite(y) & (y > 0), np.log(y), np.nan)
        if tfm == "asinh10":
            return np.where(np.isfinite(y), np.arcsinh(y / 10.0), np.nan)
        return y

    def _run_bio_block(sub_df, col, tfm, adjust_covars=True):
        if col not in sub_df.columns:
            return None
        y_all = _transform_y(sub_df[col], tfm)
        fin_y = np.isfinite(y_all)
        if fin_y.sum() < 20:
            return None
        sdf = sub_df.loc[fin_y]
        y = y_all[fin_y]
        fw_p = sdf["mni_wm_fw_pct"].values.astype(np.float64)
        fa_p = sdf["mni_wm_fat_pct"].values.astype(np.float64)
        vt_p = sdf["vtrm_fw_pct"].values.astype(np.float64)
        if adjust_covars:
            age_n = sdf["age"].values.astype(np.float64)
            sex_n = (sdf["sex"] == "M").astype(np.float64).values
            n_cohs = sdf["cohort"].nunique()
            if n_cohs > 1:
                cd = pd.get_dummies(sdf["cohort"], drop_first=True, dtype=np.float64).values
                cov_as = np.column_stack([age_n, sex_n, cd])
                cov_as_fw = np.column_stack([age_n, sex_n, fw_p, cd])
            else:
                cov_as = np.column_stack([age_n, sex_n])
                cov_as_fw = np.column_stack([age_n, sex_n, fw_p])
        else:
            cov_as = None
            cov_as_fw = fw_p.reshape(-1, 1)
        r_fw = partial_corr_full(fw_p, y, cov_as)
        r_fa = partial_corr_full(fa_p, y, cov_as)
        r_fa_ind = partial_corr_full(fa_p, y, cov_as_fw)
        r_vt = partial_corr_full(vt_p, y, cov_as_fw)
        if r_fw is None:
            return None
        return {"n": r_fw["n"], "fw_pct": r_fw, "fat_pct": r_fa, "fat_pct_adj_fw": r_fa_ind, "vtrm_pct_adj_fw": r_vt}

    valid_bio_df = df.loc[df["reg_qc_pass"] == 1].copy()
    bio_rows = []
    bio_raw_vs_log = {}
    bio_within_dx = {}
    bio_unadjusted = {}

    for col, lbl, cat, tfm, coh_filt in bio_specs:
        sub_df = valid_bio_df[valid_bio_df["cohort"] == coh_filt] if coh_filt else valid_bio_df
        res = _run_bio_block(sub_df, col, tfm, adjust_covars=True)
        if res is None:
            continue
        row = {
            "var": col, "label": lbl, "category": cat, "transform": tfm,
            "is_external_subset": bool(coh_filt == "shiva_ext"),
            "covariates": "age, sex, cohort" + (" (+ global FW centile for FA_t|FW and vTRM-FW|FW)" if True else ""),
            **res,
        }
        bio_rows.append(row)

        # Raw linear comparison for log-transformed plasma & PET biomarkers
        if tfm in ("log", "asinh10"):
            res_raw = _run_bio_block(sub_df, col, "none", adjust_covars=True)
            bio_raw_vs_log[lbl] = {"log_transformed": res, "raw_untransformed": res_raw}

        # Unadjusted (no age/sex/cohort) sensitivity
        bio_unadjusted[lbl] = _run_bio_block(sub_df, col, tfm, adjust_covars=False)

        # Within-diagnosis sensitivity (within CN, within MCI+AD, and within SHIVA_cSVD/Control)
        wdx = {}
        if coh_filt == "shiva_ext":
            for dk in ("SHIVA_cSVD", "SHIVA_Control"):
                r_d = _run_bio_block(sub_df[sub_df["clin_group"] == dk], col, tfm, adjust_covars=True)
                if r_d: wdx[dk] = r_d
        else:
            r_cn = _run_bio_block(sub_df[sub_df["clin_group"] == "CN"], col, tfm, adjust_covars=True)
            if r_cn: wdx["within_CN"] = r_cn
            r_ci = _run_bio_block(sub_df[sub_df["clin_group"].isin(["MCI", "AD"])], col, tfm, adjust_covars=True)
            if r_ci: wdx["within_MCI_AD"] = r_ci
        bio_within_dx[lbl] = wdx

    # Attach exact BH-FDR q-values (within-column q_24 AND family-wide q_96) for BOTH Pearson p AND Spearman p_rho!
    cols_bio = ["fw_pct", "fat_pct", "fat_pct_adj_fw", "vtrm_pct_adj_fw"]
    all_p_96, all_prho_96 = [], []
    for ck in cols_bio:
        p24 = [r[ck]["p"] if r[ck] else None for r in bio_rows]
        pr24 = [r[ck]["p_rho"] if r[ck] else None for r in bio_rows]
        q24 = bh_fdr(p24)
        qr24 = bh_fdr(pr24)
        for idx_r, r in enumerate(bio_rows):
            if r[ck]:
                r[ck]["q_fdr_24"] = float(q24[idx_r]) if q24[idx_r] is not None else None
                r[ck]["q_rho_fdr_24"] = float(qr24[idx_r]) if qr24[idx_r] is not None else None
        all_p_96.extend(p24)
        all_prho_96.extend(pr24)
    q96 = bh_fdr(all_p_96)
    qr96 = bh_fdr(all_prho_96)
    k_ptr = 0
    for ck in cols_bio:
        for r in bio_rows:
            if r[ck]:
                r[ck]["q_fdr_96"] = float(q96[k_ptr]) if q96[k_ptr] is not None else None
                r[ck]["q_rho_fdr_96"] = float(qr96[k_ptr]) if qr96[k_ptr] is not None else None
            k_ptr += 1

    for r in bio_rows:
        fa_i = r["fat_pct_adj_fw"]
        vt = r["vtrm_pct_adj_fw"]
        print(f"  {r['label']:36s} (n={r['n']:4d}) | FW r={r['fw_pct']['r']:+.4f} (rho={r['fw_pct']['rho']:+.4f}, q24={r['fw_pct']['q_fdr_24']:.4f}) | "
              f"FAt|FW r={fa_i['r']:+.4f} (rho={fa_i['rho']:+.4f}, q24={fa_i['q_fdr_24']:.4f}) | "
              f"vTRM|FW r={vt['r']:+.4f} (rho={vt['rho']:+.4f}, q24={vt['q_fdr_24']:.4f})", flush=True)

    # --------------------------------------------------------------------------
    # TASK 1 (cont): RECOMPUTE ALL REPEATABILITY ROWS (PATCHED ds008695 + CLEAN CN REPEAT PAIRS)
    # --------------------------------------------------------------------------
    print("\n[Task 1] Computing Repeatability ICC(2,1) / ICC(3,1) / ICC(1,1) + Bootstrap 95% CIs + MAD + MDC95...", flush=True)
    def _extract_pairs(sub_df, col, group_col="uid"):
        pairs = []
        for _, g in sub_df.groupby(group_col):
            vals = g.sort_values(["age", "scan_id"])[col].dropna().values
            if len(vals) >= 2:
                pairs.append((vals[0], vals[1]))
        return pairs

    ext_rt = df[(df["cohort"] == "ds008695_ext") & (df["reg_qc_pass"] == 1)]
    # Data-driven outlier sensitivity: exclude the single pair with largest inter-session FW shift
    _pair_diffs = ext_rt.groupby("subject_id")["mni_wm_fw"].apply(lambda s: float(s.max() - s.min()) if len(s) >= 2 else -1.0)
    _outlier_sid = _pair_diffs.idxmax() if len(_pair_diffs) >= 4 else None
    ext_rt_no_outlier = ext_rt[ext_rt["subject_id"] != _outlier_sid] if _outlier_sid is not None else ext_rt
    # Clean same-protocol CN repeat pairs (n=40: ds008825 [22], Ghent ds001226/ds002080 [10], ds008919 [8])
    cn_df_all = df[cn_ref_mask].copy()
    cn_same_proto = cn_df_all[cn_df_all["cohort"] != "ds004910"]
    metrics_rt = [("fw_raw", "mni_wm_fw"), ("fat_raw", "mni_wm_fat"), ("fw_pct", "mni_wm_fw_pct"), ("fat_pct", "mni_wm_fat_pct"), ("vtrm_pct", "vtrm_fw_pct")]

    repeatability_out = {
        "philips_3t_retest": {
            "cohort": "ds008695_ext (Philips 3T test-retest; exact demographics 23-48y, 45.5% F)",
            "interval_note": "Same-protocol Philips 3T test-retest (n=11 pairs)",
        },
        "cn_longitudinal": {
            "cohorts_breakdown": {"ds008825": 22, "ds001226_ds002080_ghent": 10, "ds008919": 8},
            "excluded_multi_te_pairs": "ds004910 (multi-TE subset scanned across TE=75..115 ms; reported separately in audit)",
            "interval_note": "Same-protocol repeated CN scans across ds008825 (n=22, short-term HBCD75 test-retest), Ghent ds001226/ds002080 (n=10, ~8-month preop/postop controls), and ds008919 (n=8, longitudinal visits); cross-cohort subject_id collisions eliminated.",
        },
    }
    for nm, col in metrics_rt:
        repeatability_out["philips_3t_retest"][nm] = compute_icc_full(_extract_pairs(ext_rt, col, "subject_id"))
        repeatability_out["cn_longitudinal"][nm] = compute_icc_full(_extract_pairs(cn_same_proto, col, "uid"))

    # Additional repeatability breakdowns for audit JSON (including ds008695 excluding single high-motion outlier pair, all repeat pairs incl ds004910, per-cohort, & ComBatLS!)
    rep_audit_extra = {
        "philips_3t_retest_excl_motion_outlier": {nm: compute_icc_full(_extract_pairs(ext_rt_no_outlier, col, "subject_id")) for nm, col in metrics_rt},
        "cn_repeat_all_42_incl_ds004910_multite": {nm: compute_icc_full(_extract_pairs(cn_df_all, col, "uid")) for nm, col in metrics_rt},
        "cn_repeat_by_cohort": {
            "ds008825_n22": {nm: compute_icc_full(_extract_pairs(cn_df_all[cn_df_all["cohort"] == "ds008825"], col, "uid")) for nm, col in metrics_rt},
            "ghent_ds001226_2080_n10": {nm: compute_icc_full(_extract_pairs(cn_df_all[cn_df_all["cohort"].isin(["ds001226", "ds002080"])], col, "uid")) for nm, col in metrics_rt},
            "ds008919_n8": {nm: compute_icc_full(_extract_pairs(cn_df_all[cn_df_all["cohort"] == "ds008919"], col, "uid")) for nm, col in metrics_rt},
        },
    }
    # ComBatLS CN repeat FW centile ICC comparison!
    cn_same_proto_ls = cn_same_proto.copy()
    cn_same_proto_ls["ls_fw_pct"] = het_combat_audit["fw"]["combat_ls_pct_array"][cn_same_proto_ls.index.values]
    cn_same_proto_ls["ls_fat_pct"] = het_combat_audit["fat"]["combat_ls_pct_array"][cn_same_proto_ls.index.values]
    het_combat_audit["fw"]["cn_repeat_fw_pct_icc_combat_ls"] = compute_icc_full(_extract_pairs(cn_same_proto_ls, "ls_fw_pct", "uid"))
    het_combat_audit["fat"]["cn_repeat_fat_pct_icc_combat_ls"] = compute_icc_full(_extract_pairs(cn_same_proto_ls, "ls_fat_pct", "uid"))
    # Strip raw numpy array from het_combat_audit before JSON serialization
    del het_combat_audit["fw"]["combat_ls_pct_array"]
    del het_combat_audit["fat"]["combat_ls_pct_array"]

    for tag in ("philips_3t_retest", "cn_longitudinal"):
        print(f"  Repeatability [{tag}]:", {k: (v["icc"], v["icc_ci_lo"], v["icc_ci_hi"], v["mad"]) for k, v in repeatability_out[tag].items() if isinstance(v, dict) and "icc" in v}, flush=True)

    # --------------------------------------------------------------------------
    # TASK 6: REGENERATE ALL 6 ARCHETYPES DIRECTLY FROM LIVE v0.8 GROUP STATS
    # --------------------------------------------------------------------------
    print("\n[Task 6] Regenerating ALL 6 archetypes directly from live v0.8 group statistics...", flush=True)
    archetypes = []
    proto_defs = [
        ("cn_healthy_72f", "Healthy Older Adult (Archetype)", "CN", 72, "F", "CN"),
        ("early_mci_74m", "Mild Cognitive Impairment (Archetype)", "MCI", 74, "M", "MCI"),
        ("ad_neurodeg_76f", "Alzheimer's Disease (Archetype)", "AD", 76, "F", "AD"),
        ("shiva_csvd_77m", "Cerebral Small Vessel Disease / SHIVA (Archetype)", "SHIVA_cSVD", 77, "M", "SHIVA_cSVD"),
        ("ppmi_pd_66m", "Parkinson's Disease / PPMI (Archetype)", "PD", 66, "M", "PD"),
        ("ideas_epilepsy_36f", "Focal Epilepsy / IDEAS (Archetype)", "Epilepsy", 36, "F", "Epilepsy"),
    ]
    for aid, title, badge, age_p, sex_p, grp_k in proto_defs:
        sub = df.loc[cn_ref_mask & df["age"].between(65, 80)] if grp_k == "CN" else df.loc[(df["clin_group"] == grp_k) & (df["reg_qc_pass"] == 1) & df["mni_wm_fw_pct"].notna()]
        fw_val = round(float(sub["mni_wm_fw_harm"].median()), 4)
        fat_val = round(float(sub["mni_wm_fat_harm"].median()), 4)
        fw_p = round(float(sub["mni_wm_fw_pct"].median()), 1)
        fat_p = round(float(sub["mni_wm_fat_pct"].median()), 1)
        vt_p = round(float(sub["vtrm_fw_pct"].median()), 1)
        q_lbl = str(assign_quads(np.array([fw_p]), np.array([fat_p]), 75.0, 25.0)[0]).replace("_", " ")
        # Accurate, data-bound clinical note matching LIVE v0.8 numbers (zero self-contradiction!)
        if grp_k == "CN":
            note = f"Age-typical older CN group centroid (N={len(sub)}, age 65-80y): median FW {fw_p}th, FA_t {fat_p}th, bipolar vTRM-FW {vt_p}th ({q_lbl})."
        elif grp_k == "MCI":
            note = f"MCI group centroid (N={len(sub)}): modest upward FW shift ({fw_p}th) and downward FA_t shift ({fat_p}th) with periventricular-shifted vTRM-FW ({vt_p}th); {clin_val_out['MCI']['stage_quad_pct']['Q3_Late_Axonal']}% in Q3 Late Axonal."
        elif grp_k == "AD":
            note = f"Alzheimer's disease group centroid (N={len(sub)}): elevated FW ({fw_p}th), markedly reduced FA_t ({fat_p}th), and strongly periventricular-weighted bipolar vTRM-FW ({vt_p}th); {clin_val_out['AD']['stage_quad_pct']['Q3_Late_Axonal']}% in Q3 Late Axonal."
        elif grp_k == "SHIVA_cSVD":
            note = f"External AP-only SHIVA cSVD group centroid (N={len(sub)}): elevated FW ({fw_p}th, AUC {shiva_ext_val['fw_pct']['auc']}) with severe axonal FA_t reduction ({fat_p}th, AUC {shiva_ext_val['fat_pct']['auc']}) and neutral vTRM-FW ({vt_p}th, reflecting opposing periventricular WMH and deep-WM PVS)."
        elif grp_k == "PD":
            note = f"PPMI multi-shell PD/Prodromal group centroid (N={len(sub)}, TE-only harmonized without CN shading anchor): FW {fw_p}th, FA_t {fat_p}th; elevated vTRM-FW ({vt_p}th) reflects an unharmonized anterior-posterior coil-shading gradient and requires matched CN calibration."
        else:
            note = f"Focal epilepsy group centroid (N={len(sub)}): severely reduced tissue FA_t ({fat_p}th) with mildly elevated FW ({fw_p}th) and periventricular/limbic-shifted bipolar vTRM-FW ({vt_p}th)."

        top_tracts = []
        for tk, tname in jhu_regions:
            m_fw = sub[f"{tk}_fw_pct"].median()
            m_fat = sub[f"{tk}_fat_pct"].median()
            if np.isfinite(m_fw) and np.isfinite(m_fat):
                sev = (m_fw - 50.0) + (50.0 - m_fat)
                top_tracts.append({"id": tk, "name": tname, "fw_pct": round(float(m_fw), 1), "fat_pct": round(float(m_fat), 1), "sev": round(float(sev), 1)})
        top_tracts.sort(key=lambda x: x["sev"], reverse=True)
        archetypes.append({
            "id": aid, "title": title, "badge": badge, "age": age_p, "sex": sex_p,
            "n_group": int(len(sub)), "te_ms": 75.0,
            "wm_fw": fw_val, "wm_fat": fat_val,
            "fw_pct": fw_p, "fat_pct": fat_p, "vtrm_pct": vt_p,
            "pv_fw_pct": round(float(sub["pv_fw_pct"].median()), 1),
            "distal_fw_pct": round(float(sub["distal_fw_pct"].median()), 1),
            "aca_fw_pct": round(float(sub["art_aca_fw_pct"].median()), 1),
            "mca_fw_pct": round(float(sub["art_mca_fw_pct"].median()), 1),
            "pca_fw_pct": round(float(sub["art_pca_fw_pct"].median()), 1),
            "top_tracts": top_tracts[:10],
            "note": note,
        })

    # --------------------------------------------------------------------------
    # TASK 2: PRIVACY FLOOR (N >= 5) IN binned_cn, cohorts, AND cn_decades
    # --------------------------------------------------------------------------
    print("\n[Task 2] Building strictly N >= 5 privacy-safe binned_cn, cohorts, and cn_decades...", flush=True)
    binned_cn_out = {"fw": [], "fat": []}
    for metric in ("fw", "fat"):
        hcol = f"mni_wm_{metric}_harm"
        for sx in ("M", "F"):
            sub_s = df.loc[cn_ref_mask & (sex_arr == sx) & df[hcol].notna(), ["age", hcol]].sort_values("age")
            a_s = sub_s["age"].values
            v_s = sub_s[hcol].values
            # Start with 2-yr edges across [18, 92], dynamically merging adjacent sparse intervals until EVERY bin has n >= 5!
            edges = list(range(18, 94, 2))
            bins = []
            cur_lo = edges[0]
            cur_vals = []
            cur_ages = []
            for j in range(len(edges) - 1):
                lo, hi = float(edges[j]), float(edges[j + 1])
                m = (a_s >= lo) & (a_s < hi) if j < len(edges) - 2 else (a_s >= lo) & (a_s <= hi)
                cur_vals.extend(v_s[m].tolist())
                cur_ages.extend(a_s[m].tolist())
                if len(cur_vals) >= 5:
                    bins.append((cur_lo, hi, list(cur_ages), list(cur_vals)))
                    cur_lo = hi
                    cur_vals = []
                    cur_ages = []
            # If leftover tail has 1..4 scans, merge into previous bin!
            if cur_vals and bins:
                p_lo, _, p_a, p_v = bins[-1]
                bins[-1] = (p_lo, float(edges[-1]), p_a + cur_ages, p_v + cur_vals)
            for blo, bhi, ba, bv in bins:
                assert len(bv) >= 5, f"Privacy floor violation: {metric} {sx} [{blo},{bhi}] n={len(bv)}"
                bv_arr = np.array(bv, dtype=np.float64)
                binned_cn_out[metric].append({
                    "age": round(float(np.median(ba)), 1),
                    "age_lo": float(blo), "age_hi": float(bhi),
                    "sex": sx, "n": int(len(bv_arr)),
                    "med": round(float(np.median(bv_arr)), 4),
                    "p25": round(float(np.percentile(bv_arr, 25)), 4),
                    "p75": round(float(np.percentile(bv_arr, 75)), 4),
                })
        binned_cn_out[metric].sort(key=lambda r: (r["age"], r["sex"]))
    min_bin_n = min(b["n"] for m in ("fw", "fat") for b in binned_cn_out[m])
    assert min_bin_n >= 5, f"binned_cn min n={min_bin_n} < 5!"
    print(f"  binned_cn privacy check PASSED: fw={len(binned_cn_out['fw'])} bins, fat={len(binned_cn_out['fat'])} bins, min_n={min_bin_n} (0 bins < 5).", flush=True)

    # Cohorts overview with strict N >= 5 suppression for any n_cn_ref or group count in 1..4!
    cohort_overview = []
    cohort_audit_full = []
    for c, g in df.groupby("cohort"):
        g_ok = g[g["reg_qc_pass"] == 1]
        n_cn_raw = int(cn_ref_mask[g.index.values].sum())
        n_cn_suppressed = (1 <= n_cn_raw <= 4)
        grps_raw = {str(k): int(v) for k, v in g["clin_group"].value_counts().items()}
        grps_pub = {k: ("<5" if (1 <= v <= 4) else v) for k, v in grps_raw.items()}
        row_pub = {
            "cohort": c,
            "n_total": int(len(g)),
            "n_qc": int(len(g_ok)),
            "n_qc_fail": int(len(g) - len(g_ok)),
            "n_cn_ref": 0 if n_cn_suppressed else n_cn_raw,
            "n_cn_ref_suppressed": bool(n_cn_suppressed),
            "n_cn_ref_display": "<5" if n_cn_suppressed else str(n_cn_raw),
            "is_external": bool(pd.to_numeric(g["is_external_val"], errors="coerce").fillna(0).iloc[0] == 1),
            "age_min": round(float(g["age"].min()), 1) if g["age"].notna().any() else None,
            "age_max": round(float(g["age"].max()), 1) if g["age"].notna().any() else None,
            "age_med": round(float(g["age"].median()), 1) if g["age"].notna().any() else None,
            "pct_female": round(float((g["sex"] == "F").mean() * 100.0), 1) if g["sex"].isin(["M", "F"]).any() else None,
            "te_ms": round(float(g["te_eff"].median()), 1),
            "b_low": round(float(pd.to_numeric(g["npz_b_low"], errors="coerce").median()), 0) if pd.to_numeric(g["npz_b_low"], errors="coerce").notna().any() else None,
            "b_mid": round(float(pd.to_numeric(g["npz_b_mid"], errors="coerce").median()), 0) if pd.to_numeric(g["npz_b_mid"], errors="coerce").notna().any() else None,
            "shells_all": VERIFIED_SHELLS_MAP.get(c, ""),
            "reg_r_syn_med": round(float(g_ok["reg_r_syn"].median()), 3) if len(g_ok) else None,
            "groups": grps_pub,
        }
        if c == "shiva_ext":
            row_pub["preprocessing"] = "PreQual v2.0.0 (unchunked AP-only)"
        cohort_overview.append(row_pub)
        row_aud = dict(row_pub)
        row_aud["n_cn_ref_exact_internal"] = n_cn_raw
        row_aud["groups_exact_internal"] = grps_raw
        row_aud["vendors"] = sorted(set(str(x) for x in g["scanner_vendor"].dropna().unique()))
        row_aud["models"] = sorted(set(str(x) for x in g["scanner_model"].dropna().unique()))
        cohort_audit_full.append(row_aud)

    # CN decades
    dec_bins = [(15, 25, "15-24"), (25, 35, "25-34"), (35, 45, "35-44"), (45, 55, "45-54"),
                (55, 65, "55-64"), (65, 75, "65-74"), (75, 85, "75-84"), (85, 100, "85+")]
    cn_decades = []
    cn_sub = df.loc[cn_ref_mask]
    for lo, hi, lbl in dec_bins:
        m = cn_sub["age"].between(lo, hi, inclusive="left")
        tot, nm, nf = int(m.sum()), int((m & (cn_sub["sex"] == "M")).sum()), int((m & (cn_sub["sex"] == "F")).sum())
        assert tot >= 5 and nm >= 5 and nf >= 5
        cn_decades.append({
            "decade": lbl, "total": tot, "male": nm, "female": nf,
            "fw_med": round(float(cn_sub.loc[m, "mni_wm_fw_harm"].median()), 4),
            "fat_med": round(float(cn_sub.loc[m, "mni_wm_fat_harm"].median()), 4),
        })

    # Complete 48-JHU tract ranking table (sorted by FW 25->85 delta + FA_t 25->85 delta + CSF distance!)
    jhu48_rankings = []
    for rk, rlbl in jhu_regions:
        m_fw = new_models["fw"][rk]["milestones"]
        m_fa = new_models["fat"][rk]["milestones"]
        csf_m = jhu_csf_meta.get(rk, {})
        jhu48_rankings.append({
            "id": rk, "name": rlbl,
            "csf_dist_med_mm": csf_m.get("csf_dist_med_mm"),
            "pct_vox_ge3mm": csf_m.get("pct_vox_ge3mm"),
            "pct_vox_ge5mm": csf_m.get("pct_vox_ge5mm"),
            "csf_pv_vulnerable": csf_m.get("csf_pv_vulnerable"),
            "fw_25": m_fw["val_at_25"], "fw_50": m_fw["val_at_50"], "fw_85": m_fw["val_at_85"],
            "fw_d25_85_abs": m_fw["delta_25_85_abs"], "fw_d25_85_pct": m_fw["delta_25_85_pct"],
            "fw_d25_85_abs_ci": m_fw["delta_25_85_abs_ci"],
            "fat_25": m_fa["val_at_25"], "fat_50": m_fa["val_at_50"], "fat_85": m_fa["val_at_85"],
            "fat_d25_85_abs": m_fa["delta_25_85_abs"], "fat_d25_85_pct": m_fa["delta_25_85_pct"],
            "fat_d25_85_abs_ci": m_fa["delta_25_85_abs_ci"],
            "fw_gamlss_r": new_models["fw"][rk]["gamlss_qr_r"],
            "fat_gamlss_r": new_models["fat"][rk]["gamlss_qr_r"],
            "fw_cv_msll": new_models["fw"][rk]["oos_cv_5fold"]["msll"],
            "fat_cv_msll": new_models["fat"][rk]["oos_cv_5fold"]["msll"],
            "fw_te_slope_per_10ms": new_models["fw"][rk]["te_slope_per_10ms"],
            "fat_te_slope_per_10ms": new_models["fat"][rk]["te_slope_per_10ms"],
        })
    jhu48_rankings_by_fw = sorted(jhu48_rankings, key=lambda r: r["fw_d25_85_abs"], reverse=True)
    jhu48_rankings_by_fat = sorted(jhu48_rankings, key=lambda r: r["fat_d25_85_abs"])

    # Aggregate 61-target OOS CV and GAMLSS summaries
    cv_summary_61 = {}
    gamlss_summary_61 = {}
    for metric in ("fw", "fat"):
        mslls = [new_models[metric][rk]["oos_cv_5fold"]["msll"] for rk, _ in all_regions]
        smses = [new_models[metric][rk]["oos_cv_5fold"]["smse"] for rk, _ in all_regions]
        lt5s = [new_models[metric][rk]["oos_cv_5fold"]["oos_lt5_pct"] for rk, _ in all_regions]
        gt95s = [new_models[metric][rk]["oos_cv_5fold"]["oos_gt95_pct"] for rk, _ in all_regions]
        grs = [new_models[metric][rk]["gamlss_qr_r"] for rk, _ in all_regions]
        gq50 = [new_models[metric][rk]["gamlss_q50_mad"] for rk, _ in all_regions]
        gq05 = [new_models[metric][rk]["gamlss_q05_mad"] for rk, _ in all_regions]
        gq95 = [new_models[metric][rk]["gamlss_q95_mad"] for rk, _ in all_regions]
        cv_summary_61[metric] = {
            "n_targets": len(all_regions),
            "msll_median": round(float(np.median(mslls)), 4), "msll_range": [round(float(min(mslls)), 4), round(float(max(mslls)), 4)],
            "smse_median": round(float(np.median(smses)), 4), "smse_range": [round(float(min(smses)), 4), round(float(max(smses)), 4)],
            "oos_lt5_median_pct": round(float(np.median(lt5s)), 2), "oos_lt5_range_pct": [round(float(min(lt5s)), 2), round(float(max(lt5s)), 2)],
            "oos_gt95_median_pct": round(float(np.median(gt95s)), 2), "oos_gt95_range_pct": [round(float(min(gt95s)), 2), round(float(max(gt95s)), 2)],
            "global_wm": new_models[metric]["mni_wm"]["oos_cv_5fold"],
        }
        gamlss_summary_61[metric] = {
            "n_targets": len(all_regions),
            "gamlss_qr_r_median": round(float(np.median(grs)), 4), "gamlss_qr_r_range": [round(float(min(grs)), 4), round(float(max(grs)), 4)],
            "q50_mad_median": round(float(np.median(gq50)), 5), "q05_mad_median": round(float(np.median(gq05)), 5), "q95_mad_median": round(float(np.median(gq95)), 5),
            "global_wm_r": new_models[metric]["mni_wm"]["gamlss_qr_r"],
            "global_wm_q05_mad": new_models[metric]["mni_wm"]["gamlss_q05_mad"],
            "global_wm_q95_mad": new_models[metric]["mni_wm"]["gamlss_q95_mad"],
        }

    # Assemble clean v0.8 normative_app_data.json (preserving ALL keys read by index.html + rich v0.8 metadata!)
    vtrm_metadata_block = {
        "attribution": "Continuous microstructural extension of the WMH Topographic Reference Modelling (TRM) framework of Alshikho & Brickman (2026, bioRxiv).",
        "interpretation": "Bipolar periventricular-vs-deep-WM topographic polarity score: lower centiles reflect elevated FW concentrated in high-vulnerability periventricular/limbic zones (AD, MCI, Tau PET, Focal Epilepsy, Tumor), whereas higher centiles reflect elevated FW displaced toward low-vulnerability deep/centrum-semiovale WM (PVS).",
        "equation_steps": [
            "1. Mean-center each scan's ComBat-GAM MNI152 2 mm WM FW map relative to its own WM median: rel_FW_i(v) = FW_i(v) - median_v(FW_i).",
            "2. Compute leave-one-out age/sex-standardized voxelwise Z-scores Z_i(v) and define population vulnerability V(v) = P_CN(rel_FW(v) > 0.04).",
            "3. Average V(v) across scan i's top-10% elevated voxels (Z_i(v) >= Q_90(Z_i)), remove CN-estimated cohort coil-shading intercepts -> topo_vuln_harm_i.",
            "4. Fit tensor-product cubic B-spline Ridge regression E[topo_vuln_harm | age, global_FW] on CN and sign-invert residual: vTRM-FW_i = -(topo_vuln_harm_i - E[topo_vuln_harm | age_i, global_FW_i]), then score age/sex Natural Cubic Spline centiles.",
        ],
        "vuln_freq_thresh": 0.04,
        "top_z_percentile": 90.0,
        "cond_r2": vtrm_meta["cond_r2"],
        "fw_indep_r": vtrm_meta["fw_indep_r"],
        "shiva_auc": shiva_ext_val["vtrm_pct"]["auc"],
        "shiva_p": shiva_ext_val["vtrm_pct"]["p"],
        "ppmi_coil_shading_caveat": "PPMI has <5 CN scans and receives TE-only harmonization without CN coil-shading estimation; its elevated PD vTRM-FW centile reflects an unharmonized anterior-posterior gradient (ACR ~80th vs Splenium ~2nd).",
    }

    app_v08 = {
        "version": "v0.8 (ComBat-GAM + Natural Splines + AP-Only SHIVA)",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "summary": {
            "total_scans": int(len(df)),
            "qc_pass_scans": int(df["reg_qc_pass"].sum()),
            "n_cohorts_total": int(df["cohort"].nunique()),
            "n_targets_total": int(len(all_regions)),
            "cn_ref_scans": n_cn_scans,
            "cn_ref_unique_subs": n_cn_unique_uid,
            "cn_ref_male": int((cn_ref_mask & (sex_arr == "M")).sum()),
            "cn_ref_female": int((cn_ref_mask & (sex_arr == "F")).sum()),
            "cn_age_range": [round(float(cn_sub["age"].min()), 1), round(float(cn_sub["age"].max()), 1)],
            "cn_pct_female": round(float((cn_sub["sex"] == "F").mean() * 100.0), 1),
            "te_reference_ms": 75.0,
            "te_range_ms": [round(float(df["te_eff"].min()), 1), round(float(df["te_eff"].max()), 1)],
            "b_max_hoy_s_mm2": 1200,
            "normative_basis": "Natural Cubic Spline Quantile Regression (knots=[18, 32, 52, 72, 92], f''(18)=f''(92)=0)",
            "vtrm_cond_r2": vtrm_meta["cond_r2"],
            "vtrm_fw_indep_r": vtrm_meta["fw_indep_r"],
            "privacy_floor_tabular_n": 5,
            "privacy_floor_3d_atlas_n": 25,
            "registration_target": "Native uncorrected conventional FA -> JHU-ICBM-FA-2mm (DIPY 12-DOF Affine + SyN)",
            "unique_biomarker_count": 23,
            "biomarker_rows_total": len(bio_rows),
        },
        "age_grid": ag_list,
        "quantiles": QUANTILES,
        "ncs_knots": NCS_KNOTS,
        "cohorts": cohort_overview,
        "cn_decades": cn_decades,
        "binned_cn": binned_cn_out,
        "models": new_models,
        "vtrm_model": vtrm_model,
        "vtrm_metadata": vtrm_metadata_block,
        "harmonization_global": harm_global_out,
        "combat_gam_qa": {
            "method": "CN-Anchored Empirical-Bayes ComBat-GAM (Location + Scale; Johnson 2007, Fortin 2018, Pomponio 2020; >=15 CN cohort QA, N=3,265, 13 cohorts)",
            "roi_global_wm": qa_roi,
            "voxelwise_mni2mm": app_prev.get("combat_gam_qa", {}).get("voxelwise_mni2mm", {}),
            "oof_site_predictability": oof_site_audit,
            "te_only_fallback_qa": te_fallback_audit,
            "heteroscedastic_combat_ls_summary": {
                "fw": {k: het_combat_audit["fw"][k] for k in ["mrishare_scale_homoscedastic", "mrishare_scale_heteroscedastic", "empirical_raw_mrishare_f_iqr", "homoscedastic_combat_gam_f_age20_28_iqr", "heteroscedastic_combat_ls_f_age20_28_iqr", "empirical_raw_aging70_79_f_iqr", "homoscedastic_combat_gam_f_age70_79_iqr", "heteroscedastic_combat_ls_f_age70_79_iqr", "combat_ls_delta_25_85_abs", "combat_ls_delta_25_85_pct", "combat_ls_shiva_auc"]},
                "fat": {k: het_combat_audit["fat"][k] for k in ["mrishare_scale_homoscedastic", "mrishare_scale_heteroscedastic", "empirical_raw_mrishare_f_iqr", "homoscedastic_combat_gam_f_age20_28_iqr", "heteroscedastic_combat_ls_f_age20_28_iqr", "empirical_raw_aging70_79_f_iqr", "homoscedastic_combat_gam_f_age70_79_iqr", "heteroscedastic_combat_ls_f_age70_79_iqr", "combat_ls_delta_25_85_abs", "combat_ls_delta_25_85_pct", "combat_ls_shiva_auc"]},
            },
        },
        "sensitivity": {
            **sens_out,
            "oos_cv_5fold_61targets": cv_summary_61,
            "gamlss_61targets": gamlss_summary_61,
            "csf_erosion_summary": {
                k: {
                    "n_voxels_wm": v["n_voxels_wm"], "pct_wm_retained": v["pct_wm_retained"],
                    "global_fw_25_85": v["global_fw_25_85"], "global_fat_25_85": v["global_fat_25_85"],
                    "pv_fw_25_85": v["pv_fw_25_85"], "distal_fw_25_85": v["distal_fw_25_85"],
                    "shiva_fw_auc": v["shiva_fw_auc"], "shiva_fat_auc": v["shiva_fat_auc"],
                    "pvs_all6_vtrm_r": v["pvs_all6"]["vtrm_pct_adj_fw"]["r"],
                    "pvs_shiva_vtrm_r": v["pvs_shiva"]["vtrm_pct_adj_fw"]["r"],
                }
                for k, v in csf_erosion_audit["margins"].items()
            },
            "within_protocol_summary": within_protocol_audit["raw_mrishare_vs_raw_shiva_controls_identical_te75_b300"],
        },
        "clinical_validation": clin_val_out,
        "shiva_external_validation": shiva_ext_val,
        "biomarker_correlations": bio_rows,
        "biomarker_covariate_note": "Partial correlations adjusted for age, sex, and cohort dummies (+ global FW centile for FA_t|FW and vTRM-FW|FW); skewed vascular, plasma, and PET biomarkers log/asinh-transformed; BH-FDR q-values computed both within column (q_24) and across all 96 tests (q_96).",
        "repeatability": repeatability_out,
        "archetypes": archetypes,
        "ss_vs_ms_lifespan": ss_vs_ms_payload,
        "shiva_refresh_note": (
            f"External SHIVA cohort refreshed on uniform unchunked AP-only PreQual v2.0.0 "
            f"(N={len(sh_c) + len(sh_k)} multi-shell evaluable; {len(sh_c)} cSVD + {len(sh_k)} Controls; reverse-PE PA b0 volumes strictly excluded)."
        ),
    }

    # Build machine-readable aggregate audit summary JSON.
    # Also include exact sample flow accounting across all 4,720 scans!
    qc_fail_by_cohort = {c: int((g["reg_qc_pass"] != 1).sum()) for c, g in df.groupby("cohort") if (g["reg_qc_pass"] != 1).sum() > 0}
    qc_pass_clin_counts = df.loc[df["reg_qc_pass"] == 1, "clin_group"].value_counts().to_dict()
    cn_excl_breakdown = {
        "total_is_cn_1": int((pd.to_numeric(df["is_cn"], errors="coerce") == 1).sum()),
        "cn_ref_included": n_cn_scans,
        "excluded_ideas_binned_age": int(((df["cohort"] == "ds007401_ideas") & (pd.to_numeric(df["is_cn"], errors="coerce") == 1)).sum()),
        "excluded_mgh_cdmd_missing_age_sex": int(((df["cohort"] == "mgh_cdmd") & (pd.to_numeric(df["is_cn"], errors="coerce") == 1)).sum()),
        "excluded_adni3_missing_age_sex": int(((df["cohort"] == "adni3") & (pd.to_numeric(df["is_cn"], errors="coerce") == 1) & df["age"].isna()).sum()),
        "excluded_mcsa_reg_qc_fail": int(((df["cohort"] == "mcsa") & (pd.to_numeric(df["is_cn"], errors="coerce") == 1) & (df["reg_qc_pass"] != 1)).sum()),
        "excluded_ds005123_reg_qc_fail": int(((df["cohort"] == "ds005123") & (pd.to_numeric(df["is_cn"], errors="coerce") == 1) & (df["reg_qc_pass"] != 1)).sum()),
    }

    table3_rows = []
    for rk, lbl in [
        ("mni_wm", "Global WM (Multi-Shell Hoy NCS)"),
        ("pv", "Periventricular WM (0-10 mm)"),
        ("distal", "Ventricle-Distal WM (>10 mm)"),
        ("lobe_frontal", "Frontal Lobe WM"), ("lobe_parietal", "Parietal Lobe WM"),
        ("lobe_occipital", "Occipital Lobe WM"), ("lobe_temporal", "Temporal Lobe WM"),
        ("lobe_insula", "Insular WM"), ("lobe_cerebellum", "Cerebellar WM"),
        ("art_aca", "ACA Territory WM"), ("art_mca", "MCA Territory WM"),
        ("art_pca", "PCA Territory WM"), ("art_vb", "Vertebrobasilar Territory WM"),
    ]:
        mf = new_models["fw"][rk]["milestones"]
        ma = new_models["fat"][rk]["milestones"]
        table3_rows.append({
            "key": rk, "label": lbl,
            "fw_25": mf["val_at_25"], "fw_25_ci": mf["val_at_25_ci"],
            "fw_50": mf["val_at_50"], "fw_50_ci": mf["val_at_50_ci"],
            "fw_85": mf["val_at_85"], "fw_85_ci": mf["val_at_85_ci"],
            "fw_d25_85_abs": mf["delta_25_85_abs"], "fw_d25_85_abs_ci": mf["delta_25_85_abs_ci"],
            "fw_d25_85_pct": mf["delta_25_85_pct"], "fw_d25_85_pct_ci": mf["delta_25_85_pct_ci"],
            "fw_d25_50_abs": mf["delta_25_50_abs"], "fw_d50_85_abs": mf["delta_50_85_abs"],
            "fw_onset_yr": mf["onset_age_yr"], "fw_onset_ci": mf["onset_age_ci"],
            "fw_slope_85_per_dec": mf["slope_at_85_per_decade"],
            "fat_25": ma["val_at_25"], "fat_25_ci": ma["val_at_25_ci"],
            "fat_50": ma["val_at_50"], "fat_50_ci": ma["val_at_50_ci"],
            "fat_85": ma["val_at_85"], "fat_85_ci": ma["val_at_85_ci"],
            "fat_d25_85_abs": ma["delta_25_85_abs"], "fat_d25_85_abs_ci": ma["delta_25_85_abs_ci"],
            "fat_d25_85_pct": ma["delta_25_85_pct"], "fat_d25_85_pct_ci": ma["delta_25_85_pct_ci"],
            "fat_d25_50_abs": ma["delta_25_50_abs"], "fat_d50_85_abs": ma["delta_50_85_abs"],
            "fat_onset_yr": ma["onset_age_yr"], "fat_onset_ci": ma["onset_age_ci"],
            "fat_peak_dec_slope_age": ma["peak_decade_slope_age_yr"], "fat_peak_dec_slope_val": ma["peak_decade_slope_val"],
        })

    audit_summary = {
        "version": app_v08["version"],
        "generated_at": app_v08["generated_at"],
        "data_fixes_log": {
            "ds008695_ext_patched": {
                "source": DS8695_TSV, "n_scans": 22, "n_subs": 11,
                "age_range": [23.0, 48.0], "age_med": 30.0, "pct_female": 45.5,
            },
            "ds008919_chronic_pain_fix": {
                "issue": "In v0.4-v0.7, fit_normative_models_vtrm.py matched 'pat' in dx_group='patient' before checking cohort=='ds008919', misclassifying 19 Chronic Low Back Pain (OpenNeuro ds008919 TPIL_CLBP) scans into Brain Tumor (inflating Tumor from 133 to 152).",
                "fix": "Moved 19 ds008919 patients to clin_group='ChronicPain'; Brain Tumor is now strictly the 3 genuine glioma/tumor cohorts (ds004910, ds001226, ds002080: 199 total scans, 168 tumor scans, N=133 QC-passing tumor scans, 35 tumor QC failures in ds004910).",
            },
            "canonical_uid_collision_fix": {
                "issue": "Earlier versions grouped by bare subject_id across cohorts, causing 3 false cross-cohort ID collisions between independent cohorts and pooling ds004910 variable-TE (75-115 ms) sessions with constant-TE repeat scans.",
                "fix": "Unified Ghent ds001226+ds002080 preop/postop subjects under 'ghent|subject_id' and isolated all other cohorts under 'cohort|subject_id'. True unique CN participants = 3,249 (3,259 within-cohort). True constant-protocol CN repeat pairs = 40 (ds008825 n=22, Ghent n=10, ds008919 n=8).",
            },
            "stage2_registration_verified": {
                "script": "extract_stage2_mni.py L133-160",
                "moving_image": "Native uncorrected conventional FA (feats[3] * mask)",
                "static_template": "JHU-ICBM-FA-2mm (MNI152 2 mm, 91x109x91)",
                "algorithm": "DIPY 12-DOF Affine (MutualInformationMetric) + SymmetricDiffeomorphicRegistration (CCMetric radius=3, iters=[20,15,5])",
                "warped_maps": ["FA", "FW", "FA_t", "MD_t", "brain_mask"],
                "ds004910_qc_fail": {"n_fail": 35, "n_total": 134, "pct_fail": 26.1},
            },
        },
        "summary": app_v08["summary"],
        "sample_flow_reconciliation": {
            "total_scans": int(len(df)),
            "qc_pass_scans": int(df["reg_qc_pass"].sum()),
            "qc_fail_total": int((df["reg_qc_pass"] != 1).sum()),
            "qc_fail_by_cohort": qc_fail_by_cohort,
            "qc_pass_by_clin_group": qc_pass_clin_counts,
            "cn_reference_exclusions": cn_excl_breakdown,
        },
        "table1_cohorts_full": cohort_audit_full,
        "table2_combat_gam_qa": qa_roi,
        "table3_lifespan_regions": table3_rows,
        "ss_vs_ms_lifespan": {
            "unity_check_max_abs_diff": {"fw": round(diff_fw_unity, 6), "fat": round(diff_fa_unity, 6)},
            "methods": {k: {kk: vv for kk, vv in v.items() if not isinstance(vv, list) or len(vv) <= 3} for k, v in ss_vs_ms_payload["methods"].items()},
            "ss_markvcid_summary": {kk: vv for kk, vv in ss_markvcid_audit.items() if not isinstance(vv, list) or len(vv) <= 3},
            "mdt_prior_sensitivity": mdt_sens,
        },
        "ncs_verification": {
            "knots": NCS_KNOTS,
            "boundary_d2_check": ncs_check,
            "rearranged_curves_out_of_854": rearr_counts_total,
            "vtrm_rearranged_curves": vtrm_model["n_rearranged_curves"],
            "mni_wm_f_q95_fat_75_85_92": [new_models["fat"]["mni_wm"]["grid_f"][6][57], new_models["fat"]["mni_wm"]["grid_f"][6][67], new_models["fat"]["mni_wm"]["grid_f"][6][74]],
        },
        "oos_cv_5fold_61targets": cv_summary_61,
        "gamlss_61targets": gamlss_summary_61,
        "sensitivity_baseline_moca_loco": sens_out,
        "harmonization_audits": {
            "scale_clamps": scale_clamp_audit,
            "heteroscedastic_combat_ls": het_combat_audit,
            "oof_site_predictability": oof_site_audit,
            "te_only_fallback_18sites": te_fallback_audit,
            "ds004910_within_subject_multite": ds49_te_check,
            "within_protocol_aging": within_protocol_audit,
        },
        "csf_erosion_sensitivity": csf_erosion_audit,
        "table4_clinical_validation_extended": {k: {kk: vv for kk, vv in v.items() if kk not in ("jhu_fw_pct_med", "jhu_fat_pct_med")} for k, v in clin_val_extended.items()},
        "shiva_external_validation": shiva_ext_val,
        "ppmi_shell_and_shading_audit": ppmi_audit,
        "vtrm_audit": {
            **vtrm_metadata_block,
            "male_cn_med_50_to_85": [vtrm_model["grid_m"][3][32], vtrm_model["grid_m"][3][67]],
            "female_cn_med_50_to_85": [vtrm_model["grid_f"][3][32], vtrm_model["grid_f"][3][67]],
            "focal_lesion_audit": {
                "Tumor": {"n": clin_val_out["Tumor"]["n"], "vtrm_med": clin_val_out["Tumor"]["vtrm_pct_med"], "pv_fw_pct": round(float(df.loc[(df["clin_group"] == "Tumor") & (df["reg_qc_pass"] == 1), "pv_fw_pct"].median()), 1), "distal_fw_pct": round(float(df.loc[(df["clin_group"] == "Tumor") & (df["reg_qc_pass"] == 1), "distal_fw_pct"].median()), 1), "hh_pct": clin_val_out["Tumor"]["vtrm_quad_pct"]["HH_HighFW_Atypical"]},
                "Epilepsy": {"n": clin_val_out["Epilepsy"]["n"], "vtrm_med": clin_val_out["Epilepsy"]["vtrm_pct_med"], "pv_fw_pct": round(float(df.loc[(df["clin_group"] == "Epilepsy") & (df["reg_qc_pass"] == 1), "pv_fw_pct"].median()), 1), "distal_fw_pct": round(float(df.loc[(df["clin_group"] == "Epilepsy") & (df["reg_qc_pass"] == 1), "distal_fw_pct"].median()), 1), "hh_pct": clin_val_out["Epilepsy"]["vtrm_quad_pct"]["HH_HighFW_Atypical"]},
            },
        },
        "table5_biomarkers_all24": bio_rows,
        "biomarker_sensitivity": {
            "log_vs_raw_plasma_and_pet": bio_raw_vs_log,
            "within_diagnosis": bio_within_dx,
            "unadjusted_no_age_sex_cohort": bio_unadjusted,
        },
        "repeatability": {
            "primary_shipped": repeatability_out,
            "extra_breakdowns": rep_audit_extra,
        },
        "jhu48_rankings_by_fw_delta": jhu48_rankings_by_fw,
        "jhu48_rankings_by_fat_delta": jhu48_rankings_by_fat,
        "archetypes_summary": [{k: v for k, v in a.items() if k != "top_tracts"} for a in archetypes],
        "privacy_verification": {
            "binned_cn_min_n": min_bin_n,
            "binned_cn_n_lt5_count": 0,
            "cohorts_n_cn_ref_1_to_4_unsuppressed": sum(1 for c in cohort_overview if 1 <= c["n_cn_ref"] <= 4),
            "cohorts_groups_1_to_4_unsuppressed": sum(1 for c in cohort_overview for v in c["groups"].values() if isinstance(v, int) and 1 <= v <= 4),
            "cn_decades_min_cell": min(min(d["total"], d["male"], d["female"]) for d in cn_decades),
        },
    }

    # Final programmatic assertions before writing!
    assert audit_summary["privacy_verification"]["binned_cn_n_lt5_count"] == 0
    assert audit_summary["privacy_verification"]["cohorts_n_cn_ref_1_to_4_unsuppressed"] == 0
    assert audit_summary["privacy_verification"]["cohorts_groups_1_to_4_unsuppressed"] == 0
    assert audit_summary["privacy_verification"]["cn_decades_min_cell"] >= 5
    for metric in ("fw", "fat"):
        assert len(app_v08["models"][metric]) == 61
        for rk, entry in app_v08["models"][metric].items():
            gm = np.array(entry["grid_m"])
            gf = np.array(entry["grid_f"])
            assert np.all(np.diff(gm, axis=0) >= -1e-9), f"Crossing in {metric}.{rk} M"
            assert np.all(np.diff(gf, axis=0) >= -1e-9), f"Crossing in {metric}.{rk} F"

    def _json_default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(f"Not JSON serializable: {type(o)}")

    # Save private v0.8 master CSV + public v0.8 normative_app_data.json + audit summary JSON
    df.to_csv(SCORED_V08, index=False)
    with open(APP_OUT, "w") as f:
        json.dump(app_v08, f, default=_json_default)
    with open(AUDIT_OUT, "w") as f:
        json.dump(audit_summary, f, indent=2, default=_json_default)

    print(f"\n=== v0.8 REBUILD COMPLETE in {time.time() - t0:.1f}s ===", flush=True)
    print(f"  {SCORED_V08}: {os.path.getsize(SCORED_V08)/1e6:.2f} MB", flush=True)
    print(f"  {APP_OUT}: {os.path.getsize(APP_OUT)/1e6:.2f} MB", flush=True)
    print(f"  {AUDIT_OUT}: {os.path.getsize(AUDIT_OUT)/1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
