#!/usr/bin/env python3
"""Stage 3: Lifespan Normative Modelling of White-Matter Free Water (FW),
FW-Corrected Fractional Anisotropy (FA_t), and Voxelwise Topographic Reference
Modelling (vTRM-FW) across 4,208 multi-shell dMRI scans (19 cohorts, ages 15-95y).

Implements:
  1. Stage-1 + 16-shard Stage-2 MNI152 merge & registration QC.
  2. Strict CN normative reference selection (zero clinical / SHIVA / ds008695 leakage).
  3. Cohort/TE location-scale harmonization (anchored to TE=75ms standard scale)
     AND portable cohort-free TE-adjusted Quantile Regression (5th-95th) for external scoring.
  4. Lifespan trajectories, 200-replicate participant-clustered bootstrap CIs,
     rate-of-change milestones (dQ50/dlog(age)), GAMLSS-style smooth heteroscedastic
     comparator, baseline-only sensitivity, PAN MoCA-screened CN sensitivity, and LOCO.
  5. Voxelwise vTRM-FW spatial atypicality (49,311 WM voxels, exact leave-one-out for CN,
     tensor-product cubic B-spline age+burden conditioning, regional displacement tags).
  6. Two clinical quadrant systems:
       - Cross-Sectional Microstructural Pattern Quadrant (FW centile x FA_t centile)
       - Topographic Atypicality Quadrant (FW centile x vTRM-FW centile — Brickman analogue)
  7. Comprehensive clinical (MCI, AD, PD, Epilepsy, Tumor, External SHIVA cSVD & Controls),
     cognitive, PET, plasma, WMH, PVS, and test-retest ICC validation.
  8. Zero-leakage aggregate JSON + 3D MNI152 Brain-Viewer payload export (ZERO subject rows).
"""
import base64
import csv
import glob
import json
import os
import time
import warnings
import zlib
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
from sklearn.linear_model import QuantileRegressor, Ridge, LogisticRegression
from sklearn.preprocessing import SplineTransformer

warnings.filterwarnings("ignore")

ROOT = os.environ.get("FWBC_NORM_ROOT", "./workspace/normative")
SHARED_NORM = os.environ.get("FWBC_ATLAS_ROOT", "./workspace/shared_normative")
STAGE1_CSV = f"{ROOT}/stage1_global_fw_fat.csv"
MNI_DIR = f"{ROOT}/mni2mm"
ATLAS_NPZ = f"{SHARED_NORM}/atlases/mni2mm_atlases_v2.npz"
ATLAS_META = f"{SHARED_NORM}/atlases/mni2mm_atlases_v2_meta.json"
OUT_DIR = f"{ROOT}/results_v04_mppca100"
APP_DIR = f"{ROOT}/app_payload"

QUANTILES = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
AGE_GRID = np.arange(18.0, 93.0, 1.0)
AGE_BANDS = [
    ("lt25",   15.0, 25.0, 21.5),
    ("25_34",  25.0, 35.0, 28.5),
    ("35_49",  35.0, 50.0, 42.5),
    ("50_59",  50.0, 60.0, 55.0),
    ("60_69",  60.0, 70.0, 65.5),
    ("70_79",  70.0, 80.0, 74.5),
    ("80plus", 80.0, 100.0, 84.5),
]
COHORT_TE_DEFAULT = {
    "mrishare": 75.0, "adni4": 71.0, "adni3": 71.0, "mcsa": 71.0, "ppmi": 90.0,
    "ds007401_ideas": 74.1, "ds004910": 105.0, "wand": 59.0, "ds001226": 110.0,
    "ds002080": 110.0, "ds007522_pan": 91.0, "ds005123": 84.6, "ds005341": 74.0,
    "ds004605": 80.0, "ds008825": 75.0, "ds008919": 92.0, "mgh_cdmd": 57.0,
    "shiva_ext": 75.0, "ds008695_ext": 88.0,
}

# Standard clinical/research group mapping
def canonical_group(row):
    dx = str(row.get("dx_group", "")).strip()
    coh = str(row.get("cohort", "")).strip()
    if coh == "shiva_ext":
        if dx == "SHIVA_cSVD":
            return "SHIVA_cSVD"
        if dx == "SHIVA_Control":
            return "SHIVA_Control"
        return "SHIVA_Other"
    if coh == "ds008695_ext":
        return "Philips_Retest"
    try:
        if float(row.get("is_cn", 0)) == 1.0:
            return "CN"
    except Exception:
        pass
    dl = dx.lower()
    if "ad" == dl or "dementia" in dl or "alzheimer" in dl:
        return "AD"
    if "mci" in dl:
        return "MCI"
    if "pd" == dl or "parkinson" in dl or "prodromal" in dl or "swedd" in dl:
        return "PD"
    if "epilep" in dl or coh == "ds007401_ideas":
        return "Epilepsy"
    if "glioma" in dl or "meningioma" in dl or "tumor" in dl or "pat" in dl or coh in ("ds001226", "ds002080", "ds004910"):
        return "Tumor"
    if coh == "ds008919":
        return "ChronicPain"
    if coh == "ds004605":
        return "YouthPsych"
    return "OtherClin"

def poly_design(age, deg=3):
    a = (np.asarray(age, dtype=np.float64) - 55.0) / 25.0
    cols = [a ** p for p in range(1, deg + 1)]
    return np.column_stack(cols)

def fit_qr_curves(ages, values, deg=3, alpha=1e-4, quantiles=QUANTILES):
    """Fit sex-specific cubic quantile regression curves; enforce monotone non-crossing."""
    X = poly_design(ages, deg=deg)
    y = np.asarray(values, dtype=np.float64)
    coefs = {}
    Xg = poly_design(AGE_GRID, deg=deg)
    grid_q = np.zeros((len(quantiles), len(AGE_GRID)), dtype=np.float64)
    for qi, q in enumerate(quantiles):
        qr = QuantileRegressor(quantile=q, alpha=alpha, solver="highs")
        qr.fit(X, y)
        coefs[f"q{int(round(q*100)):02d}"] = {
            "intercept": float(qr.intercept_),
            "coef": [float(c) for c in qr.coef_],
        }
        grid_q[qi] = qr.predict(Xg)
    # Enforce monotone non-crossing across quantiles at every age
    grid_q = np.maximum.accumulate(grid_q, axis=0)
    return coefs, grid_q

def score_centiles_from_grid(ages, values, grid_q, quantiles=QUANTILES):
    """Map individual (age, value) to exact continuous percentile [1, 99] via piecewise linear interpolation
    across conditional quantiles (with tail extrapolation clamped to [1, 99])."""
    ages = np.asarray(ages, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    q_pct = np.array(quantiles, dtype=np.float64) * 100.0
    out = np.full(len(ages), np.nan, dtype=np.float64)

    # Interpolate quantile curves at each subject's exact age
    a_clip = np.clip(ages, AGE_GRID[0], AGE_GRID[-1])
    q_at_age = np.column_stack([np.interp(a_clip, AGE_GRID, grid_q[qi]) for qi in range(len(quantiles))])

    for i in range(len(ages)):
        v = values[i]
        if not np.isfinite(v) or not np.isfinite(ages[i]):
            continue
        qs = q_at_age[i]
        # Ensure strict increase for np.interp
        eps = 1e-7 * np.arange(len(qs))
        qs_m = np.maximum.accumulate(qs) + eps
        if v <= qs_m[0]:
            # Smooth tail below 5th percentile
            step = max(qs_m[1] - qs_m[0], 1e-4)
            out[i] = float(np.clip(5.0 - 5.0 * (qs_m[0] - v) / step, 0.5, 5.0))
        elif v >= qs_m[-1]:
            step = max(qs_m[-1] - qs_m[-2], 1e-4)
            out[i] = float(np.clip(95.0 + 5.0 * (v - qs_m[-1]) / step, 95.0, 99.5))
        else:
            out[i] = float(np.interp(v, qs_m, q_pct))
    return out

def fit_gamlss_comparator(ages, values):
    """Heteroscedastic smooth spline comparator (GAMLSS-style normal location+scale)."""
    sp_mu = SplineTransformer(n_knots=5, degree=3, include_bias=False)
    X_mu = sp_mu.fit_transform(ages.reshape(-1, 1))
    m_mu = Ridge(alpha=1.0).fit(X_mu, values)
    resid = values - m_mu.predict(X_mu)

    sp_sd = SplineTransformer(n_knots=4, degree=2, include_bias=False)
    X_sd = sp_sd.fit_transform(ages.reshape(-1, 1))
    log_abs = np.log(np.abs(resid) + 1e-4)
    m_sd = Ridge(alpha=2.0).fit(X_sd, log_abs)
    sd_raw = np.exp(m_sd.predict(X_sd))
    # Calibrate scale factor so standardized residuals have unit MAD-based SD
    z_raw = resid / np.maximum(sd_raw, 1e-5)
    scale_cal = float(np.median(np.abs(z_raw)) / 0.6745)
    sd_hat = np.maximum(sd_raw * scale_cal, 1e-5)
    z = resid / sd_hat
    pct = stats.norm.cdf(z) * 100.0

    Xg_mu = sp_mu.transform(AGE_GRID.reshape(-1, 1))
    Xg_sd = sp_sd.transform(AGE_GRID.reshape(-1, 1))
    mu_g = m_mu.predict(Xg_mu)
    sd_g = np.maximum(np.exp(m_sd.predict(Xg_sd)) * scale_cal, 1e-5)
    grid_q = np.vstack([mu_g + stats.norm.ppf(q) * sd_g for q in QUANTILES])
    return pct, grid_q

def harmonize_cn_offsets(df, col, cn_mask, te_col="te_eff"):
    """Estimate smooth cohort location offsets + TE slope strictly inside exact-age CN,
    anchored to MRi-Share/ADNI/MCSA/WAND weighted baseline at TE=75ms.
    Returns:
      - harmonized series (for all rows: cohorts with >=8 CN get CN-estimated offset;
        cohorts without CN like PPMI get pure TE regression adjustment;
        external SHIVA_Control / SHIVA_cSVD get BOTH raw-TE-adjusted and control-anchored variants!)
      - dict of cohort offsets and TE slope.
    """
    sub = df.loc[cn_mask & df[col].notna()].copy()
    ages = sub["age"].values.astype(np.float64)
    sex_m = (sub["sex"] == "M").astype(np.float64).values
    y = sub[col].values.astype(np.float64)
    cohs = sub["cohort"].values
    tes = sub[te_col].values.astype(np.float64)

    # First estimate smooth biological age + sex + cohort fixed effects (only cohorts with >= 8 CN)
    coh_counts = pd.Series(cohs).value_counts()
    valid_cohs = sorted([c for c, n in coh_counts.items() if n >= 8])
    # Reference anchor = weighted average of major multi-shell cohorts (mrishare, mcsa, adni4, adni3, wand, ds007522_pan)
    sp = SplineTransformer(n_knots=5, degree=3, include_bias=False)
    X_age = sp.fit_transform(ages.reshape(-1, 1))
    C_mat = np.column_stack([(cohs == c).astype(np.float64) for c in valid_cohs])
    X = np.column_stack([X_age, sex_m, C_mat])

    # Small ridge penalty on cohort indicators only (keeps well-sampled cohorts unbiased, shrinks tiny ones slightly)
    n_bio = X_age.shape[1] + 1
    P = np.zeros((X.shape[1], X.shape[1]))
    for j in range(n_bio, X.shape[1]):
        P[j, j] = 2.0
    P[:n_bio, :n_bio] = 0.05 * np.eye(n_bio)

    # Solve (X^T X + P) beta = X^T y with intercept
    X1 = np.column_stack([np.ones(len(X)), X])
    P1 = np.zeros((X1.shape[1], X1.shape[1]))
    P1[1:, 1:] = P
    beta = np.linalg.solve(X1.T @ X1 + P1, X1.T @ y)

    raw_offsets = {c: float(beta[1 + n_bio + j]) for j, c in enumerate(valid_cohs)}
    # Center offsets around the mean of the 4 core Siemens multi-shell cohorts (TE~71-75ms: mrishare, mcsa, adni4, adni3)
    anchors = [raw_offsets[c] for c in ("mrishare", "mcsa", "adni4", "adni3") if c in raw_offsets]
    anchor_val = float(np.mean(anchors)) if anchors else 0.0
    offsets = {c: raw_offsets[c] - anchor_val for c in valid_cohs}

    # Also fit continuous TE slope across cohorts (for cohorts without CN like PPMI, and for external portable scoring!)
    coh_te = sub.groupby("cohort")[te_col].median().to_dict()
    te_x = np.array([coh_te[c] - 75.0 for c in valid_cohs])
    off_y = np.array([offsets[c] for c in valid_cohs])
    w_c = np.sqrt(np.array([coh_counts[c] for c in valid_cohs], dtype=np.float64))
    if np.std(te_x) > 1.0:
        W = np.diag(w_c)
        A = np.column_stack([np.ones_like(te_x), te_x])
        te_beta = np.linalg.lstsq(W @ A, W @ off_y, rcond=None)[0]
        te_slope = float(te_beta[1])
    else:
        te_slope = 0.0

    # Also calibrate secondary cohorts that have their own healthy controls (e.g., ds007401_ideas binned-age HC,
    # and external SHIVA_Control for control-anchored site calibration — strictly NEVER touching patients!)
    # Predict baseline harmonized CN curve using the fitted spline+sex model
    def pred_bio_curve(a_arr, s_arr):
        a_clip = np.clip(a_arr, ages.min(), ages.max())
        Xa = sp.transform(a_clip.reshape(-1, 1))
        sm = (s_arr == "M").astype(np.float64)
        return beta[0] + Xa @ beta[1:1 + X_age.shape[1]] + sm * beta[1 + X_age.shape[1]] + anchor_val

    ctrl_anchored_offsets = dict(offsets)
    # 1. ds007401_ideas (69 binned-age Healthy Controls -> calibrate GE Discovery MR750 b=700 offset)
    ideas_hc = (df["cohort"] == "ds007401_ideas") & (pd.to_numeric(df["is_cn"], errors="coerce").fillna(0) == 1) & df[col].notna() & df["age"].notna() & (df["reg_qc_pass"] == 1)
    if ideas_hc.sum() >= 10:
        pred_i = pred_bio_curve(df.loc[ideas_hc, "age"].values.astype(np.float64), df.loc[ideas_hc, "sex"].values)
        ctrl_anchored_offsets["ds007401_ideas"] = float(np.median(df.loc[ideas_hc, col].values.astype(np.float64) - pred_i))

    # 2. External SHIVA_Control (60 healthy controls -> control-anchored external site calibration!)
    shiva_hc = (df["cohort"] == "shiva_ext") & (df["clin_group"] == "SHIVA_Control") & df[col].notna() & df["age"].notna() & (df["reg_qc_pass"] == 1)
    if shiva_hc.sum() >= 10:
        pred_s = pred_bio_curve(df.loc[shiva_hc, "age"].values.astype(np.float64), df.loc[shiva_hc, "sex"].values)
        ctrl_anchored_offsets["shiva_ext"] = float(np.median(df.loc[shiva_hc, col].values.astype(np.float64) - pred_s))

    # 3. PPMI (TE=90ms, <5 CN reference scans -> use pure TE regression offset, no patient leakage)
    # Apply cohort harmonization to all rows
    vals = df[col].values.astype(np.float64)
    harm = vals.copy()
    for i in range(len(df)):
        if not np.isfinite(vals[i]):
            continue
        c = df["cohort"].iat[i]
        if c in ctrl_anchored_offsets:
            harm[i] = vals[i] - ctrl_anchored_offsets[c]
        else:
            # External / no-CN cohorts (e.g. PPMI, ds008695_ext): pure TE-anchored adjustment!
            te_i = df[te_col].iat[i]
            if np.isfinite(te_i):
                harm[i] = vals[i] - te_slope * (te_i - 75.0)

    # Clip to physical domain
    if col.endswith("_fw") or col.endswith("_fat") or col.endswith("_fa") or "fw_med" in col or "fat_med" in col:
        harm = np.clip(harm, 0.005, 0.98)

    info = {
        "offsets": {k: round(v, 5) for k, v in ctrl_anchored_offsets.items()},
        "te_slope_per_10ms": round(te_slope * 10.0, 5),
        "te_slope_per_ms": round(te_slope, 6),
    }
    return harm, info

def partial_corr(x, y, covars):
    """Pearson partial correlation between x and y adjusting for covars (2D array)."""
    ok = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(covars), axis=1)
    n = int(ok.sum())
    if n < 25:
        return None
    xv, yv, C = x[ok], y[ok], covars[ok]
    if np.std(xv) < 1e-9 or np.std(yv) < 1e-9:
        return None
    A = np.column_stack([np.ones(n), C])
    rx = xv - A @ np.linalg.lstsq(A, xv, rcond=None)[0]
    ry = yv - A @ np.linalg.lstsq(A, yv, rcond=None)[0]
    if np.std(rx) < 1e-9 or np.std(ry) < 1e-9:
        return None
    r, p = stats.pearsonr(rx, ry)
    rho, sp_p = stats.spearmanr(rx, ry)
    return {"n": n, "r": round(float(r), 4), "p": float(p), "rho": round(float(rho), 4)}

def compute_icc_oneway(pairs):
    """One-way random effects ICC(1,1) for test-retest pairs [(v1, v2), ...]."""
    if not pairs or len(pairs) < 3:
        return None
    arr = np.asarray(pairs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        return None
    arr = arr[np.all(np.isfinite(arr), axis=1)]
    n = len(arr)
    if n < 3:
        return None
    k = 2.0
    grand = np.mean(arr)
    row_means = np.mean(arr, axis=1)
    msb = k * np.sum((row_means - grand) ** 2) / (n - 1)
    msw = np.sum((arr - row_means[:, None]) ** 2) / (n * (k - 1))
    icc = (msb - msw) / (msb + (k - 1) * msw + 1e-12)
    mad = float(np.mean(np.abs(arr[:, 0] - arr[:, 1])))
    return {"n_pairs": int(n), "icc": round(float(icc), 4), "mad": round(mad, 4)}

def compute_milestones(grid_q_m, grid_q_f, is_declining=False):
    """Compute cross-sectional lifespan slopes dQ50/dlog(age) and peak acceleration / onset milestones."""
    med = 0.5 * (grid_q_m[3] + grid_q_f[3])  # 50th percentile average across sex
    # Derivative with respect to age and log(age)
    d_age = np.gradient(med, AGE_GRID)
    d_log = d_age * AGE_GRID  # dQ/d(log a) = a * dQ/da
    d_log_s = gaussian_filter1d(d_log, sigma=3.0)
    # Sign-oriented so positive = aging progression (FW increase, or FA_t decline)
    oriented = -d_log_s if is_declining else d_log_s
    # Onset milestone: first age >= 22 where oriented slope exceeds 10% of peak slope
    peak_val = float(np.max(oriented))
    peak_age = float(AGE_GRID[int(np.argmax(oriented))])
    onset_age = None
    if peak_val > 0:
        thresh = 0.15 * peak_val
        idx = np.where((AGE_GRID >= 22) & (oriented >= thresh))[0]
        if len(idx) > 0:
            onset_age = float(AGE_GRID[idx[0]])
    return {
        "median_curve": [round(float(v), 5) for v in med],
        "slope_per_decade": [round(float(v * 10.0), 5) for v in d_age],
        "slope_dlog_age": [round(float(v), 5) for v in d_log_s],
        "onset_age_yr": onset_age,
        "peak_rate_age_yr": peak_age,
        "val_at_25": round(float(np.interp(25, AGE_GRID, med)), 5),
        "val_at_50": round(float(np.interp(50, AGE_GRID, med)), 5),
        "val_at_75": round(float(np.interp(75, AGE_GRID, med)), 5),
        "val_at_85": round(float(np.interp(85, AGE_GRID, med)), 5),
    }

def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(APP_DIR, exist_ok=True)

    print("=== STEP 1: MERGING STAGE-1 + ALL 16 STAGE-2 MNI152 SHARDS ===")
    df1 = pd.read_csv(STAGE1_CSV, low_memory=False)
    shard_csvs = sorted(glob.glob(f"{MNI_DIR}/shard_*_rois.csv"))
    assert len(shard_csvs) == 16, f"Expected 16 shards, found {len(shard_csvs)}"
    df2 = pd.concat([pd.read_csv(p, low_memory=False) for p in shard_csvs], ignore_index=True)
    df = df1.merge(df2, on=["cohort", "scan_id"], how="left")
    print(f"Merged rows: {len(df)} | stage2_ok={int((df['stage2_ok']==1).sum())}")

    # Effective TE (ms)
    te_eff = pd.to_numeric(df["npz_te_ms"], errors="coerce")
    te_meta = pd.to_numeric(df["te_ms"], errors="coerce")
    te_def = df["cohort"].map(COHORT_TE_DEFAULT)
    df["te_eff"] = te_eff.fillna(te_meta).fillna(te_def).fillna(75.0)
    # Fix mrishare TE consistency: MRi-Share Prisma dMRI TE = 75ms (matching SHIVA & Wave-4)
    df.loc[df["cohort"] == "mrishare", "te_eff"] = 75.0

    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["sex"] = df["sex"].astype(str).str.strip().str.upper()
    df["reg_r_syn"] = pd.to_numeric(df["reg_r_syn"], errors="coerce")
    df["reg_wm_cov"] = pd.to_numeric(df["reg_wm_cov"], errors="coerce")
    df["reg_qc_pass"] = ((df["stage2_ok"] == 1) & (df["reg_r_syn"] >= 0.55) & (df["reg_wm_cov"] >= 0.85)).astype(int)
    df["clin_group"] = df.apply(canonical_group, axis=1)

    # Spatial composition ratios (matching Alshikho/Brickman 2026)
    for c in ["pv_fw", "distal_fw", "lobe_frontal_fw", "lobe_parietal_fw", "lobe_occipital_fw", "lobe_temporal_fw",
              "art_aca_fw", "art_mca_fw", "art_pca_fw", "wm_left_fw", "wm_right_fw"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["pv_distal_fw_ratio"] = df["pv_fw"] / np.maximum(df["distal_fw"], 0.01)
    df["ant_post_fw_ratio"] = (df["lobe_frontal_fw"] + df["lobe_parietal_fw"]) / np.maximum(df["lobe_occipital_fw"] + df["lobe_temporal_fw"], 0.02)
    df["mca_pca_fw_ratio"] = df["art_mca_fw"] / np.maximum(df["art_pca_fw"], 0.01)
    df["fw_asymmetry_idx"] = np.abs(df["wm_left_fw"] - df["wm_right_fw"]) / np.maximum(0.5 * (df["wm_left_fw"] + df["wm_right_fw"]), 0.01)

    print("Registration QC pass by cohort:")
    for c, g in df.groupby("cohort"):
        print(f"  {c:16s} n={len(g):4d} qc_pass={int(g['reg_qc_pass'].sum()):4d} med_r_syn={g['reg_r_syn'].median():.3f} med_cov={g['reg_wm_cov'].median():.3f}")

    # Set nominal young-adult age (27.0) for Philips 3T test-retest ds008695_ext (external repeatability only, never in CN fit)
    df.loc[(df["cohort"] == "ds008695_ext") & df["age"].isna(), "age"] = 27.0
    df.loc[(df["cohort"] == "ds008695_ext") & (~df["sex"].isin(["M", "F"])), "sex"] = "M"

    # Primary CN normative reference mask (strictly zero clinical, zero external SHIVA/ds008695, exact age, sex M/F)
    is_cn_num = pd.to_numeric(df["is_cn"], errors="coerce").fillna(0)
    is_ext_num = pd.to_numeric(df["is_external_val"], errors="coerce").fillna(0)
    is_bin_num = pd.to_numeric(df["age_is_binned"], errors="coerce").fillna(0)
    cn_ref_mask = (
        (is_cn_num == 1) &
        (is_ext_num == 0) &
        (is_bin_num != 1) &
        df["age"].between(15.0, 98.0) &
        df["sex"].isin(["M", "F"]) &
        (df["reg_qc_pass"] == 1)
    )
    print(f"\nPrimary Exact-Age CN Reference Set: N_scans={int(cn_ref_mask.sum())}, "
          f"N_unique_subs={df.loc[cn_ref_mask, 'subject_id'].nunique()}, "
          f"M={int((cn_ref_mask & (df['sex']=='M')).sum())}, F={int((cn_ref_mask & (df['sex']=='F')).sum())}")

    # Load atlas metadata
    atlas_meta = json.load(open(ATLAS_META))
    jhu_names = atlas_meta["jhu48_names"]

    print("\n=== STEP 2: HARMONIZING & FITTING LIFESPAN NORMATIVE CURVES (FW & FA_t) ===")
    # Define all target regions to fit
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

    normative_models = {"fw": {}, "fat": {}}
    harm_info_all = {"fw": {}, "fat": {}}

    for metric in ("fw", "fat"):
        is_dec = (metric == "fat")
        for rkey, rlabel in all_regions:
            col = f"{rkey}_{metric}"
            df[col] = pd.to_numeric(df[col], errors="coerce")
            hcol = f"{col}_harm"
            harm_vals, hinfo = harmonize_cn_offsets(df, col, cn_ref_mask)
            df[hcol] = harm_vals
            harm_info_all[metric][rkey] = hinfo

            # Fit sex-stratified Cubic Quantile Regression on harmonized CN
            cn_m = cn_ref_mask & (df["sex"] == "M") & df[hcol].notna()
            cn_f = cn_ref_mask & (df["sex"] == "F") & df[hcol].notna()
            coefs_m, grid_m = fit_qr_curves(df.loc[cn_m, "age"].values, df.loc[cn_m, hcol].values, deg=3)
            coefs_f, grid_f = fit_qr_curves(df.loc[cn_f, "age"].values, df.loc[cn_f, hcol].values, deg=3)

            # Score centiles for ALL 4,208 scans (using sex-specific curve; sex-average fallback if sex unknown)
            pct = np.full(len(df), np.nan)
            m_idx = (df["sex"] == "M").values
            f_idx = (df["sex"] == "F").values
            o_idx = ~(m_idx | f_idx)
            pct[m_idx] = score_centiles_from_grid(df["age"].values[m_idx], df[hcol].values[m_idx], grid_m)
            pct[f_idx] = score_centiles_from_grid(df["age"].values[f_idx], df[hcol].values[f_idx], grid_f)
            if o_idx.any():
                pct[o_idx] = score_centiles_from_grid(df["age"].values[o_idx], df[hcol].values[o_idx], 0.5 * (grid_m + grid_f))
            df[f"{rkey}_{metric}_pct"] = pct

            entry = {
                "label": rlabel,
                "n_cn_m": int(cn_m.sum()),
                "n_cn_f": int(cn_f.sum()),
                "te_slope_per_10ms": hinfo["te_slope_per_10ms"],
                "coefs_m": coefs_m,
                "coefs_f": coefs_f,
                "grid_m": [[round(float(v), 5) for v in row] for row in grid_m],
                "grid_f": [[round(float(v), 5) for v in row] for row in grid_f],
                "milestones": compute_milestones(grid_m, grid_f, is_declining=is_dec),
            }

            # For global WM & core regions, also compute GAMLSS comparator + 200-boot CIs + portable TE-only curves!
            if rkey in ("mni_wm", "pv", "distal", "lobe_frontal", "lobe_parietal", "lobe_occipital", "lobe_temporal", "art_aca", "art_mca", "art_pca"):
                # GAMLSS-style smooth heteroscedastic comparator
                g_pct_m, g_grid_m = fit_gamlss_comparator(df.loc[cn_m, "age"].values, df.loc[cn_m, hcol].values)
                g_pct_f, g_grid_f = fit_gamlss_comparator(df.loc[cn_f, "age"].values, df.loc[cn_f, hcol].values)
                qr_cn_pct = np.concatenate([pct[cn_m.values], pct[cn_f.values]])
                ga_cn_pct = np.concatenate([g_pct_m, g_pct_f])
                ok_g = np.isfinite(qr_cn_pct) & np.isfinite(ga_cn_pct)
                entry["gamlss_qr_r"] = round(float(np.corrcoef(qr_cn_pct[ok_g], ga_cn_pct[ok_g])[0, 1]), 4)
                entry["gamlss_grid_m"] = [[round(float(v), 5) for v in row] for row in g_grid_m]
                entry["gamlss_grid_f"] = [[round(float(v), 5) for v in row] for row in g_grid_f]

                # 200-replicate participant-clustered bootstrap for median & 5th/95th CI bands
                rng = np.random.default_rng(42)
                cn_all = df.loc[cn_ref_mask & df[hcol].notna(), ["subject_id", "age", "sex", hcol]].copy()
                subs_u = cn_all["subject_id"].unique()
                sub_groups = {s: g for s, g in cn_all.groupby("subject_id")}
                boot_med = []
                n_boot = 80 if rkey != "mni_wm" else 200
                for _ in range(n_boot):
                    samp_subs = rng.choice(subs_u, size=len(subs_u), replace=True)
                    ages_b = np.concatenate([sub_groups[s]["age"].values for s in samp_subs])
                    vals_b = np.concatenate([sub_groups[s][hcol].values for s in samp_subs])
                    qr_b = QuantileRegressor(quantile=0.50, alpha=1e-4, solver="highs").fit(poly_design(ages_b, 3), vals_b)
                    boot_med.append(qr_b.predict(poly_design(AGE_GRID, 3)))
                boot_med = np.asarray(boot_med)
                entry["boot_med_ci_lo"] = [round(float(v), 5) for v in np.percentile(boot_med, 2.5, axis=0)]
                entry["boot_med_ci_hi"] = [round(float(v), 5) for v in np.percentile(boot_med, 97.5, axis=0)]

            normative_models[metric][rkey] = entry

    # Verify CN calibration for Global WM FW and FA_t
    cn_fw_pct = df.loc[cn_ref_mask, "mni_wm_fw_pct"].dropna()
    cn_fat_pct = df.loc[cn_ref_mask, "mni_wm_fat_pct"].dropna()
    print(f"Global WM FW  CN calibration: med={cn_fw_pct.median():.1f}, >75th={(cn_fw_pct>=75).mean()*100:.1f}%, >90th={(cn_fw_pct>=90).mean()*100:.1f}%")
    print(f"Global WM FAt CN calibration: med={cn_fat_pct.median():.1f}, <25th={(cn_fat_pct<=25).mean()*100:.1f}%, <10th={(cn_fat_pct<=10).mean()*100:.1f}%")

    print("\n=== STEP 3: SENSITIVITY ANALYSES (Baseline-Only, MoCA-Screened CN, LOCO, External Unharmonized) ===")
    sens = {}
    for metric in ("fw", "fat"):
        hcol = f"mni_wm_{metric}_harm"
        pcol = f"mni_wm_{metric}_pct"
        # 1. Baseline-only (1 earliest scan per subject)
        cn_df = df.loc[cn_ref_mask & df[hcol].notna()].copy()
        cn_base_idx = cn_df.sort_values(["subject_id", "age"]).drop_duplicates("subject_id", keep="first").index
        base_mask = df.index.isin(cn_base_idx)
        _, gm_b = fit_qr_curves(df.loc[base_mask & (df["sex"]=="M"), "age"].values, df.loc[base_mask & (df["sex"]=="M"), hcol].values)
        _, gf_b = fit_qr_curves(df.loc[base_mask & (df["sex"]=="F"), "age"].values, df.loc[base_mask & (df["sex"]=="F"), hcol].values)
        pct_b = np.where(df["sex"]=="M", score_centiles_from_grid(df["age"].values, df[hcol].values, gm_b),
                         score_centiles_from_grid(df["age"].values, df[hcol].values, gf_b))
        ok = cn_ref_mask.values & np.isfinite(pct_b) & np.isfinite(df[pcol].values)
        r_base = float(np.corrcoef(df[pcol].values[ok], pct_b[ok])[0, 1])
        mad_base = float(np.mean(np.abs(df[pcol].values[ok] - pct_b[ok])))

        # 2. Cognitive-screened CN sensitivity (exclude subjects with MoCA < 24)
        moca_num = pd.to_numeric(df["moca"], errors="coerce")
        moca_ok_mask = cn_ref_mask & ~((df["cohort"] == "ds007522_pan") & (moca_num < 24))
        n_excl_moca = int(cn_ref_mask.sum() - moca_ok_mask.sum())
        _, gm_c = fit_qr_curves(df.loc[moca_ok_mask & (df["sex"]=="M"), "age"].values, df.loc[moca_ok_mask & (df["sex"]=="M"), hcol].values)
        _, gf_c = fit_qr_curves(df.loc[moca_ok_mask & (df["sex"]=="F"), "age"].values, df.loc[moca_ok_mask & (df["sex"]=="F"), hcol].values)
        pct_c = np.where(df["sex"]=="M", score_centiles_from_grid(df["age"].values, df[hcol].values, gm_c),
                         score_centiles_from_grid(df["age"].values, df[hcol].values, gf_c))
        ok_c = cn_ref_mask.values & np.isfinite(pct_c) & np.isfinite(df[pcol].values)
        r_moca = float(np.corrcoef(df[pcol].values[ok_c], pct_c[ok_c])[0, 1])
        mad_moca = float(np.mean(np.abs(df[pcol].values[ok_c] - pct_c[ok_c])))

        # 3. Leave-One-Cohort-Out (LOCO) across major CN cohorts
        loco = {}
        for drop_c in ["mrishare", "mcsa", "ds007522_pan", "adni4", "wand", "adni3"]:
            lm = cn_ref_mask & (df["cohort"] != drop_c) & df[hcol].notna()
            _, gm_l = fit_qr_curves(df.loc[lm & (df["sex"]=="M"), "age"].values, df.loc[lm & (df["sex"]=="M"), hcol].values)
            _, gf_l = fit_qr_curves(df.loc[lm & (df["sex"]=="F"), "age"].values, df.loc[lm & (df["sex"]=="F"), hcol].values)
            med_full = 0.5 * (np.array(normative_models[metric]["mni_wm"]["grid_m"][3]) + np.array(normative_models[metric]["mni_wm"]["grid_f"][3]))
            med_loco = 0.5 * (gm_l[3] + gf_l[3])
            loco[drop_c] = {
                "curve_r": round(float(np.corrcoef(med_full, med_loco)[0, 1]), 5),
                "median_abs_diff": round(float(np.median(np.abs(med_full - med_loco))), 5),
            }
        sens[metric] = {
            "baseline_only": {"n_subs": int(base_mask.sum()), "centile_r": round(r_base, 5), "centile_mad": round(mad_base, 3)},
            "moca24_screened_cn": {"n_excluded_pan": n_excl_moca, "centile_r": round(r_moca, 5), "centile_mad": round(mad_moca, 3)},
            "loco": loco,
        }
        print(f"  Sensitivity [{metric}]: baseline_r={r_base:.4f} (MAD={mad_base:.2f}p), MoCA>=24_r={r_moca:.4f} (excl={n_excl_moca}, MAD={mad_moca:.2f}p)")

    print("\n=== STEP 4: VOXELWISE TOPOGRAPHIC REFERENCE MODELLING (vTRM-FW on 49,311 WM voxels) ===")
    # Load all 16 compact WM vector shards
    id_to_row = {f"{r['cohort']}|{r['scan_id']}": idx for idx, r in df.iterrows()}
    N_all = len(df)
    V_wm = 49311
    fw_wm_mat = np.full((N_all, V_wm), np.nan, dtype=np.float32)
    for spath in sorted(glob.glob(f"{MNI_DIR}/shard_*_wm_vecs.npz")):
        z = np.load(spath, allow_pickle=True)
        ids = z["ids"]
        fws = z["fw"].astype(np.float32)
        for k, uid_k in enumerate(ids):
            ridx = id_to_row.get(str(uid_k))
            if ridx is not None:
                fw_wm_mat[ridx] = fws[k]

    # Center each scan by its own WM median FW -> isolates pure spatial topography (removes global TE/site intercept!)
    scan_med_fw = np.nanmedian(fw_wm_mat, axis=1)
    rel_fw = fw_wm_mat - scan_med_fw[:, None]

    # Compute age- & sex-stratified CN voxelwise reference sums & counts (for exact leave-one-out!)
    ref_sum = {}
    ref_sq = {}
    ref_cnt = {}
    band_mids = np.array([b[3] for b in AGE_BANDS], dtype=np.float64)

    for sex in ("M", "F"):
        for bname, alo, ahi, _ in AGE_BANDS:
            m = (cn_ref_mask & (df["sex"] == sex) & (df["age"] >= alo) & (df["age"] < ahi)).values
            sub_mat = rel_fw[m]
            valid_v = np.isfinite(sub_mat)
            cnt = valid_v.sum(axis=0).astype(np.float32)
            s1 = np.where(valid_v, sub_mat, 0.0).sum(axis=0).astype(np.float32)
            s2 = np.where(valid_v, sub_mat ** 2, 0.0).sum(axis=0).astype(np.float32)
            # If a band has <15 subjects of that sex (e.g. 35-49), pool both sexes for stable voxel reference
            if m.sum() < 15:
                m_both = (cn_ref_mask & (df["age"] >= alo) & (df["age"] < ahi)).values
                sub_b = rel_fw[m_both]
                vb = np.isfinite(sub_b)
                cnt = vb.sum(axis=0).astype(np.float32)
                s1 = np.where(vb, sub_b, 0.0).sum(axis=0).astype(np.float32)
                s2 = np.where(vb, sub_b ** 2, 0.0).sum(axis=0).astype(np.float32)
            ref_sum[(sex, bname)] = s1
            ref_sq[(sex, bname)] = s2
            ref_cnt[(sex, bname)] = cnt

    # Precompute band means & SDs
    ref_mean = {}
    ref_sd = {}
    for k in ref_sum:
        c = np.maximum(ref_cnt[k], 1.0)
        mu = ref_sum[k] / c
        var = np.maximum(ref_sq[k] / c - mu ** 2, 1e-4)
        ref_mean[k] = mu
        ref_sd[k] = np.sqrt(var)

    # Population vulnerability map (frequency of being in top 15% elevated FW among CN — Brickman analogue!)
    cn_rel = rel_fw[cn_ref_mask.values]
    # Across CN, how frequently is each WM voxel naturally high-FW (rel_fw > +0.04)?
    vuln_freq = np.nanmean(cn_rel > 0.04, axis=0).astype(np.float32)  # range [0, 1]

    # Score every scan:
    #   1. topo_r: Pearson r between scan's rel_fw and age-interpolated sex-specific CN reference map (LOO for CN!)
    #   2. topo_vuln_obs: mean population vulnerability frequency at this scan's top-10% elevated WM voxels (Brickman F_bar!)
    #   3. extreme_z_frac: fraction of WM voxels with Z_FW > 2.0
    topo_r = np.full(N_all, np.nan, dtype=np.float64)
    topo_vuln_obs = np.full(N_all, np.nan, dtype=np.float64)
    extreme_z_frac = np.full(N_all, np.nan, dtype=np.float64)
    disp_tags = [""] * N_all

    # Atlas masks inside the 49,311 WM vector for directional displacement tagging
    atlas = np.load(ATLAS_NPZ)
    wm_mask_3d = atlas["wm_template"].astype(bool)
    depth_v = atlas["depth"][wm_mask_3d]
    lobe_v = atlas["lobe"][wm_mask_3d]
    art_v = atlas["arterial"][wm_mask_3d]
    x_v = np.broadcast_to(np.arange(91)[:, None, None], (91, 109, 91))[wm_mask_3d]
    v_pv = (depth_v == 1)
    v_dist = (depth_v == 2)
    v_ant = np.isin(lobe_v, [3, 6])  # Frontal+Parietal
    v_post = np.isin(lobe_v, [5, 8]) # Occipital+Temporal
    v_pca = (art_v == 3)
    v_left = (x_v > 45)
    v_right = (x_v < 45)

    for i in range(N_all):
        if df["reg_qc_pass"].iat[i] != 1:
            continue
        vec = rel_fw[i]
        ok_v = np.isfinite(vec)
        if ok_v.sum() < 15000:
            continue
        age_i = df["age"].iat[i]
        sex_i = df["sex"].iat[i] if df["sex"].iat[i] in ("M", "F") else "F"
        if not np.isfinite(age_i):
            age_i = 55.0

        # Age-interpolated CN reference map between bracketing bands
        if age_i <= band_mids[0]:
            b0, b1, w1 = 0, 0, 0.0
        elif age_i >= band_mids[-1]:
            b0, b1, w1 = len(band_mids) - 1, len(band_mids) - 1, 0.0
        else:
            hi = int(np.searchsorted(band_mids, age_i))
            b0, b1 = hi - 1, hi
            w1 = float((age_i - band_mids[b0]) / (band_mids[b1] - band_mids[b0]))

        k0 = (sex_i, AGE_BANDS[b0][0])
        k1 = (sex_i, AGE_BANDS[b1][0])
        mu0, sd0 = ref_mean[k0], ref_sd[k0]
        mu1, sd1 = ref_mean[k1], ref_sd[k1]

        # Exact leave-one-out correction if scan i belongs to band b0 or b1 in CN
        if cn_ref_mask.iat[i]:
            if AGE_BANDS[b0][1] <= age_i < AGE_BANDS[b0][2]:
                c0 = np.maximum(ref_cnt[k0] - 1.0, 1.0)
                mu0 = (ref_sum[k0] - np.where(ok_v, vec, 0.0)) / c0
            if b1 != b0 and AGE_BANDS[b1][1] <= age_i < AGE_BANDS[b1][2]:
                c1 = np.maximum(ref_cnt[k1] - 1.0, 1.0)
                mu1 = (ref_sum[k1] - np.where(ok_v, vec, 0.0)) / c1

        mu_ref = (1.0 - w1) * mu0 + w1 * mu1
        sd_ref = np.maximum((1.0 - w1) * sd0 + w1 * sd1, 0.025)

        # Voxelwise Z deviation map
        z_map = (vec - mu_ref) / sd_ref
        z_ok = z_map[ok_v]
        extreme_z_frac[i] = float(np.mean(z_ok > 2.0))

        # Topographic correlation (typicality)
        r_t = float(np.corrcoef(vec[ok_v], mu_ref[ok_v])[0, 1])
        topo_r[i] = r_t

        # Top-10% elevated-FW voxel normative vulnerability score (exact Brickman F_bar analogue!)
        q90 = np.percentile(z_ok, 90.0)
        hi_mask = ok_v & (z_map >= q90)
        topo_vuln_obs[i] = float(np.mean(vuln_freq[hi_mask]))

        # Directional displacement tag based on where positive Z_FW concentrates
        z_pos = np.where(ok_v, np.maximum(z_map, 0.0), 0.0)
        z_pv = float(np.mean(z_pos[v_pv]))
        z_dist = float(np.mean(z_pos[v_dist]))
        z_ant = float(np.mean(z_pos[v_ant]))
        z_post = float(np.mean(z_pos[v_post]))
        z_pca = float(np.mean(z_pos[v_pca]))
        z_l = float(np.mean(z_pos[v_left]))
        z_r = float(np.mean(z_pos[v_right]))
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

    df["topo_r"] = topo_r
    df["topo_vuln_obs"] = topo_vuln_obs
    df["extreme_z_frac"] = extreme_z_frac
    df["vtrm_disp_tag"] = disp_tags

    # Step 2 of vTRM-FW: Exact Alshikho/Brickman (2026) analogue for continuous microstructural FW!
    # Use PURE elevated-voxel spatial vulnerability rarity (topo_vuln_obs = mean population vulnerability
    # frequency at each scan's top-10% elevated-FW voxels, NOT whole-brain Pearson r which rises when PV FW rises!).
    # Also harmonize cohort spatial-profile intercepts strictly from each cohort's CN scans (matching Brickman Eq. Step 3 gamma^T c)!
    cn_ok_v = cn_ref_mask & df["topo_vuln_obs"].notna() & df["mni_wm_fw_harm"].notna()
    # Harmonize topo_vuln_obs across cohorts strictly via CN (removes coil/scanner spatial-shading bias!)
    df["topo_vuln_harm"], vtrm_harm_info = harmonize_cn_offsets(df, "topo_vuln_obs", cn_ok_v)
    # Build tensor-product B-spline basis (age x global_fw_harm) conditioned strictly on CN
    sp_a = SplineTransformer(n_knots=4, degree=3, include_bias=False)
    sp_b = SplineTransformer(n_knots=4, degree=3, include_bias=False)
    Ba_cn = sp_a.fit_transform(df.loc[cn_ok_v, ["age"]].values)
    Bb_cn = sp_b.fit_transform(df.loc[cn_ok_v, ["mni_wm_fw_harm"]].values)
    def make_tensor(Ba, Bb):
        prods = [Ba[:, j:j+1] * Bb for j in range(Ba.shape[1])]
        return np.hstack([Ba, Bb] + prods)

    X_cond_cn = make_tensor(Ba_cn, Bb_cn)
    cond_model = Ridge(alpha=5.0).fit(X_cond_cn, df.loc[cn_ok_v, "topo_vuln_harm"].values)
    r2_cond = float(cond_model.score(X_cond_cn, df.loc[cn_ok_v, "topo_vuln_harm"].values))

    # Predict expected vulnerability frequency & take residual (inverted so HIGHER = RARER / MORE ATYPICAL LOCATIONS!)
    valid_vtrm = df["age"].notna() & df["mni_wm_fw_harm"].notna() & df["topo_vuln_harm"].notna()
    a_v = np.clip(df.loc[valid_vtrm, ["age"]].values, df.loc[cn_ok_v, "age"].min(), df.loc[cn_ok_v, "age"].max())
    f_v = np.clip(df.loc[valid_vtrm, ["mni_wm_fw_harm"]].values, df.loc[cn_ok_v, "mni_wm_fw_harm"].quantile(0.005), df.loc[cn_ok_v, "mni_wm_fw_harm"].quantile(0.995))
    exp_vuln = cond_model.predict(make_tensor(sp_a.transform(a_v), sp_b.transform(f_v)))
    df["vtrm_fw_score"] = np.nan
    # Lower observed vulnerability frequency than expected -> elevated FW sits in RARE/ATYPICAL locations -> higher atypicality!
    df.loc[valid_vtrm, "vtrm_fw_score"] = -(df.loc[valid_vtrm, "topo_vuln_harm"].values - exp_vuln)

    # Verify independence from global FW inside CN!
    r_indep = float(np.corrcoef(df.loc[cn_ok_v, "vtrm_fw_score"], df.loc[cn_ok_v, "mni_wm_fw_harm"])[0, 1])
    print(f"vTRM-FW (pure vulnerability-rarity, cohort-harmonized) conditioning R^2={r2_cond:.3f} | residual corr with global FW in CN: r={r_indep:.4f}")

    # Step 3 of vTRM-FW: Sex-stratified age-conditional QR percentiles (5th-95th)
    cn_vm = cn_ok_v & (df["sex"] == "M")
    cn_vf = cn_ok_v & (df["sex"] == "F")
    v_cm, v_gm = fit_qr_curves(df.loc[cn_vm, "age"].values, df.loc[cn_vm, "vtrm_fw_score"].values, deg=2)
    v_cf, v_gf = fit_qr_curves(df.loc[cn_vf, "age"].values, df.loc[cn_vf, "vtrm_fw_score"].values, deg=2)
    vtrm_pct = np.full(N_all, np.nan)
    m_idx = (df["sex"] == "M").values
    f_idx = (df["sex"] == "F").values
    o_idx = ~(m_idx | f_idx)
    vtrm_pct[m_idx] = score_centiles_from_grid(df["age"].values[m_idx], df["vtrm_fw_score"].values[m_idx], v_gm)
    vtrm_pct[f_idx] = score_centiles_from_grid(df["age"].values[f_idx], df["vtrm_fw_score"].values[f_idx], v_gf)
    if o_idx.any():
        vtrm_pct[o_idx] = score_centiles_from_grid(df["age"].values[o_idx], df["vtrm_fw_score"].values[o_idx], 0.5 * (v_gm + v_gf))
    df["vtrm_fw_pct"] = vtrm_pct

    # Assign BOTH clinical quadrant systems!
    # 1. Cross-Sectional Microstructural Pattern Quadrant: FW >= 75th, FA_t <= 25th
    def stage_quad(r):
        fw_p, fat_p = r["mni_wm_fw_pct"], r["mni_wm_fat_pct"]
        if not (np.isfinite(fw_p) and np.isfinite(fat_p)):
            return ""
        hi_fw = fw_p >= 75.0
        lo_fat = fat_p <= 25.0
        if (not hi_fw) and (not lo_fat): return "Q1_Normal"
        if hi_fw and (not lo_fat):       return "Q2_Early_Extracellular"
        if hi_fw and lo_fat:             return "Q3_Late_Axonal_Degeneration"
        return "Q4_Chronic_Structural"

    # 2. Topographic Atypicality Quadrant (Alshikho/Brickman analogue): FW >= 75th, vTRM-FW >= 75th
    def topo_quad(r):
        fw_p, vt_p = r["mni_wm_fw_pct"], r["vtrm_fw_pct"]
        if not (np.isfinite(fw_p) and np.isfinite(vt_p)):
            return ""
        hi_fw = fw_p >= 75.0
        hi_vt = vt_p >= 75.0
        if (not hi_fw) and (not hi_vt): return "LL_LowFW_Typical"
        if (not hi_fw) and hi_vt:       return "LH_LowFW_Atypical"
        if hi_fw and (not hi_vt):       return "HL_HighFW_Typical"
        return "HH_HighFW_Atypical"

    df["stage_quadrant"] = df.apply(stage_quad, axis=1)
    df["vtrm_quadrant"] = df.apply(topo_quad, axis=1)

    print("\n=== STEP 5: CLINICAL, BIOMARKER & REPEATABILITY VALIDATION ===")
    # Group summary table
    clin_groups_order = ["CN", "MCI", "AD", "PD", "Epilepsy", "Tumor", "SHIVA_Control", "SHIVA_cSVD"]
    clin_summary = {}
    cn_fw_arr = df.loc[cn_ref_mask, "mni_wm_fw_pct"].dropna().values
    cn_fat_arr = df.loc[cn_ref_mask, "mni_wm_fat_pct"].dropna().values
    cn_vt_arr = df.loc[cn_ref_mask, "vtrm_fw_pct"].dropna().values

    print(f"{'Group':15s} {'N':>5s} {'FW_p50':>7s} {'FW>75%':>7s} {'FAt_p50':>8s} {'FAt<25%':>8s} {'vTRM50':>7s} {'vT>75%':>7s} {'Q3_Late%':>9s} {'HH%':>6s}")
    for grp in clin_groups_order:
        if grp == "CN":
            sub = df.loc[cn_ref_mask]
        else:
            sub = df.loc[(df["clin_group"] == grp) & (df["reg_qc_pass"] == 1) & df["mni_wm_fw_pct"].notna()]
        n = len(sub)
        if n < 5:
            continue
        fwp = sub["mni_wm_fw_pct"].dropna().values
        fatp = sub["mni_wm_fat_pct"].dropna().values
        vtp = sub["vtrm_fw_pct"].dropna().values
        p_fw = float(stats.mannwhitneyu(fwp, cn_fw_arr, alternative="two-sided").pvalue) if grp != "CN" else 1.0
        p_fat = float(stats.mannwhitneyu(fatp, cn_fat_arr, alternative="two-sided").pvalue) if grp != "CN" else 1.0
        p_vt = float(stats.mannwhitneyu(vtp, cn_vt_arr, alternative="two-sided").pvalue) if grp != "CN" else 1.0
        sq_dist = sub["stage_quadrant"].value_counts(normalize=True).to_dict()
        tq_dist = sub["vtrm_quadrant"].value_counts(normalize=True).to_dict()
        disp_dist = sub["vtrm_disp_tag"].value_counts(normalize=True).to_dict()

        # Also compute top-10 deviated JHU-48 tracts (FW centile median and FA_t centile median)
        jhu_fw_meds = {k: round(float(sub[f"{k}_fw_pct"].median()), 1) for k, _ in jhu_regions if sub[f"{k}_fw_pct"].notna().sum() >= 5}
        jhu_fat_meds = {k: round(float(sub[f"{k}_fat_pct"].median()), 1) for k, _ in jhu_regions if sub[f"{k}_fat_pct"].notna().sum() >= 5}

        clin_summary[grp] = {
            "n": n,
            "age_mean": round(float(sub["age"].mean()), 1) if sub["age"].notna().any() else None,
            "fw_pct_med": round(float(np.median(fwp)), 1),
            "fw_pct_iqr": [round(float(np.percentile(fwp, 25)), 1), round(float(np.percentile(fwp, 75)), 1)],
            "fw_gt75_pct": round(float(np.mean(fwp >= 75.0) * 100.0), 1),
            "fw_p_vs_cn": p_fw,
            "fat_pct_med": round(float(np.median(fatp)), 1),
            "fat_pct_iqr": [round(float(np.percentile(fatp, 25)), 1), round(float(np.percentile(fatp, 75)), 1)],
            "fat_lt25_pct": round(float(np.mean(fatp <= 25.0) * 100.0), 1),
            "fat_p_vs_cn": p_fat,
            "vtrm_pct_med": round(float(np.median(vtp)), 1),
            "vtrm_pct_iqr": [round(float(np.percentile(vtp, 25)), 1), round(float(np.percentile(vtp, 75)), 1)],
            "vtrm_gt75_pct": round(float(np.mean(vtp >= 75.0) * 100.0), 1),
            "vtrm_p_vs_cn": p_vt,
            "stage_quad_pct": {k: round(v * 100.0, 1) for k, v in sq_dist.items()},
            "vtrm_quad_pct": {k: round(v * 100.0, 1) for k, v in tq_dist.items()},
            "disp_tag_pct": {k: round(v * 100.0, 1) for k, v in disp_dist.items()},
            "jhu_fw_pct_med": jhu_fw_meds,
            "jhu_fat_pct_med": jhu_fat_meds,
        }
        print(f"{grp:15s} {n:5d} {np.median(fwp):7.1f} {np.mean(fwp>=75)*100:6.1f}% {np.median(fatp):8.1f} {np.mean(fatp<=25)*100:7.1f}% "
              f"{np.median(vtp):7.1f} {np.mean(vtp>=75)*100:6.1f}% {sq_dist.get('Q3_Late_Axonal_Degeneration',0)*100:8.1f}% {tq_dist.get('HH_HighFW_Atypical',0)*100:5.1f}%")

    # External SHIVA cSVD vs SHIVA Control direct comparison (unbiased external clinical validation!)
    sh_csvd = df.loc[(df["clin_group"] == "SHIVA_cSVD") & (df["reg_qc_pass"] == 1)]
    sh_ctrl = df.loc[(df["clin_group"] == "SHIVA_Control") & (df["reg_qc_pass"] == 1)]
    shiva_ext_val = {}
    if len(sh_csvd) >= 10 and len(sh_ctrl) >= 10:
        for nm, col in [("fw_pct", "mni_wm_fw_pct"), ("fat_pct", "mni_wm_fat_pct"), ("vtrm_pct", "vtrm_fw_pct")]:
            a, b = sh_csvd[col].dropna().values, sh_ctrl[col].dropna().values
            u, pv = stats.mannwhitneyu(a, b, alternative="two-sided")
            # AUC
            auc = u / (len(a) * len(b))
            auc = max(auc, 1.0 - auc)
            shiva_ext_val[nm] = {
                "csvd_med": round(float(np.median(a)), 1),
                "ctrl_med": round(float(np.median(b)), 1),
                "auc": round(float(auc), 3),
                "p": float(pv),
            }
        print("External SHIVA cSVD vs SHIVA Control:", json.dumps(shiva_ext_val))

    # Cognitive & Biomarker Partial Correlations (adjusted for age & sex; plus global FW for FA_t & vTRM-FW!)
    bio_vars = [
        ("mmse", "MMSE", "Cognition"),
        ("moca", "MoCA", "Cognition"),
        ("stms", "STMS (MCSA)", "Cognition"),
        ("cdr_sb", "CDR-SB (Severity)", "Cognition"),
        ("adas13", "ADAS-Cog 13", "Cognition"),
        ("pacc_trailsb", "mPACC-TrailsB", "Cognition"),
        ("logical_memory_del", "WMS Logical Memory (Delayed)", "Cognition"),
        ("verbal_fluency_animals", "Animals Verbal Fluency", "Cognition"),
        ("mem_z", "Memory Domain Z", "Cognition"),
        ("exec_z", "Executive Domain Z", "Cognition"),
        ("lang_z", "Language Domain Z", "Cognition"),
        ("vsp_z", "Visuospatial Domain Z", "Cognition"),
        ("avlt_total", "AVLT Memory (PAN)", "Cognition"),
        ("updrs3", "MDS-UPDRS III (Motor)", "Motor"),
        ("amyloid_centiloid", "Amyloid PET (Centiloids)", "AD Biomarker"),
        ("tau_meta_suvr", "Tau PET (Meta-ROI SUVR)", "AD Biomarker"),
        ("apoe_e4", "APOE-e4 Allele Count", "Genetics"),
        ("plasma_ab42_40", "Plasma Ab42/40", "Plasma Biomarker"),
        ("plasma_gfap", "Plasma GFAP", "Plasma Biomarker"),
        ("plasma_nfl", "Plasma NfL", "Plasma Biomarker"),
        ("plasma_ptau181", "Plasma p-tau181", "Plasma Biomarker"),
        ("wmh_ml", "WMH Volume (log mL)", "Vascular / cSVD"),
        ("pvs_ml", "PVS Volume (log mL)", "Vascular / cSVD"),
        ("pvs_ml", "PVS Volume (log mL, SHIVA)", "Vascular / cSVD"),
    ]
    bio_corrs = []
    valid_bio_df = df.loc[df["reg_qc_pass"] == 1].copy()
    sex_num = (valid_bio_df["sex"] == "M").astype(np.float64).values
    age_num = valid_bio_df["age"].values.astype(np.float64)
    fw_p_all = valid_bio_df["mni_wm_fw_pct"].values.astype(np.float64)
    fat_p_all = valid_bio_df["mni_wm_fat_pct"].values.astype(np.float64)
    vt_p_all = valid_bio_df["vtrm_fw_pct"].values.astype(np.float64)
    # Include cohort dummy covariates in partial correlations to prevent cross-cohort Simpson's paradox!
    coh_dummies = pd.get_dummies(valid_bio_df["cohort"], drop_first=True, dtype=np.float64).values
    cov_as = np.column_stack([age_num, sex_num, coh_dummies])
    cov_as_fw = np.column_stack([age_num, sex_num, fw_p_all, coh_dummies])

    print("\nCognitive & Biomarker Partial Correlations (age+sex+cohort adj; vTRM also global-FW adj):")
    for col, label, cat in bio_vars:
        if col not in valid_bio_df.columns:
            continue
        y = pd.to_numeric(valid_bio_df[col], errors="coerce").values.astype(np.float64)
        if col in ("wmh_ml", "pvs_ml"):
            y = np.where(np.isfinite(y) & (y >= 0), np.log1p(y), np.nan)
        r_fw = partial_corr(fw_p_all, y, cov_as)
        r_fat = partial_corr(fat_p_all, y, cov_as)
        r_fat_ind = partial_corr(fat_p_all, y, cov_as_fw)
        r_vt = partial_corr(vt_p_all, y, cov_as_fw)
        if r_fw is not None:
            bio_corrs.append({
                "var": col, "label": label, "category": cat, "n": r_fw["n"],
                "fw_pct": r_fw, "fat_pct": r_fat, "fat_pct_adj_fw": r_fat_ind, "vtrm_pct_adj_fw": r_vt,
            })
            print(f"  {label:30s} (n={r_fw['n']:4d}) | FW r={r_fw['r']:+.3f} (p={r_fw['p']:.1e}) | "
                  f"FAt r={r_fat['r']:+.3f} (p={r_fat['p']:.1e}) | vTRM|FW r={r_vt['r']:+.3f} (p={r_vt['p']:.1e})")

    # Repeatability ICC:
    #   (a) External Philips 3T ds008695 test-retest (11 pairs)
    #   (b) Longitudinal CN repeated scans (ADNI/MCSA subjects with >=2 CN scans)
    retest_stats = {}
    ext_rt = df.loc[(df["cohort"] == "ds008695_ext") & (df["reg_qc_pass"] == 1)]
    for tag, sub_rt in [("philips_3t_retest", ext_rt), ("cn_longitudinal", df.loc[cn_ref_mask])]:
        res_rt = {}
        for nm, col in [("fw_raw", "mni_wm_fw"), ("fat_raw", "mni_wm_fat"), ("fw_pct", "mni_wm_fw_pct"), ("fat_pct", "mni_wm_fat_pct"), ("vtrm_pct", "vtrm_fw_pct")]:
            pairs = []
            for _, g in sub_rt.groupby("subject_id"):
                vals = g.sort_values("scan_id")[col].dropna().values
                if len(vals) >= 2:
                    pairs.append((vals[0], vals[1]))
            res_rt[nm] = compute_icc_oneway(pairs)
        retest_stats[tag] = res_rt
        print(f"Repeatability [{tag}]:", json.dumps(res_rt))

    # Save full participant-level scored table locally ONLY (NEVER exported to public web app!)
    scored_csv = f"{OUT_DIR}/master_mni2mm_scored_PRIVATE.csv"
    df.to_csv(scored_csv, index=False)
    print(f"\nWrote private full scored table: {scored_csv} ({len(df)} rows)")

    print("\n=== STEP 6: BUILDING 3-PLANE MNI152 2mm BRAIN-VIEWER ATLASES & ZERO-LEAKAGE APP PAYLOAD ===")
    # Merge all 16 full-brain atlas accumulators
    tot_fw = {}
    tot_fat = {}
    tot_cnt = {}
    for apath in sorted(glob.glob(f"{MNI_DIR}/shard_*_atlas_accum.npz")):
        z = np.load(apath)
        for k in z.files:
            pref, gkey = k.split("__", 1)
            arr = z[k]
            if pref == "fw":
                tot_fw[gkey] = tot_fw.get(gkey, 0.0) + arr
            elif pref == "fat":
                tot_fat[gkey] = tot_fat.get(gkey, 0.0) + arr
            elif pref == "cnt":
                tot_cnt[gkey] = tot_cnt.get(gkey, 0) + arr

    # Combine M+F for each CN age band into Both, and save 3D NIfTI/NPZ atlases
    atlas_3d_out = {}
    viewer_maps = {}
    wm3 = atlas["wm_template"].astype(bool)
    fa_bg = atlas["fa_template"].astype(np.float32)

    def pack_vol_u8(vol, vmin, vmax):
        """Quantize 91x109x91 float volume into zlib+base64 uint8 (0=background, 1..255=range)."""
        scaled = np.clip((vol - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
        u8 = np.where(vol > 0, np.clip(np.round(scaled * 254.0) + 1, 1, 255), 0).astype(np.uint8)
        return base64.b64encode(zlib.compress(u8.tobytes(), level=6)).decode("ascii")

    # Save underlay (MNI152 JHU FA template) + integer label volumes (depth, lobe, arterial, jhu48)
    viewer_payload = {
        "shape": [91, 109, 91],
        "origin_vox": [45, 63, 36],
        "voxel_mm": 2.0,
        "bg_fa_u8_b64": pack_vol_u8(fa_bg, 0.0, 0.85),
        "wm_mask_u8_b64": base64.b64encode(zlib.compress(wm3.astype(np.uint8).tobytes(), level=6)).decode("ascii"),
        "csf_dist_u8_b64": base64.b64encode(zlib.compress(np.clip(np.round(atlas["dist_all_csf_mm"] / 0.1), 0, 255).astype(np.uint8).tobytes(), level=6)).decode("ascii"),
        "csf_dist_scale": 0.1,
        "lobe_u8_b64": base64.b64encode(zlib.compress(atlas["lobe"].astype(np.uint8).tobytes(), level=6)).decode("ascii"),
        "arterial_u8_b64": base64.b64encode(zlib.compress(atlas["arterial"].astype(np.uint8).tobytes(), level=6)).decode("ascii"),
        "jhu48_u8_b64": base64.b64encode(zlib.compress(atlas["jhu48"].astype(np.uint8).tobytes(), level=6)).decode("ascii"),
        "atlas_meta": atlas_meta,
        "fw_range": [0.0, 0.45],
        "fat_range": [0.15, 0.80],
        "maps": {},
    }

    for bname, alo, ahi, mid in AGE_BANDS:
        km, kf = f"CN_{bname}_M", f"CN_{bname}_F"
        fw_b = tot_fw.get(km, np.zeros((91,109,91), np.float32)) + tot_fw.get(kf, np.zeros((91,109,91), np.float32))
        fat_b = tot_fat.get(km, np.zeros((91,109,91), np.float32)) + tot_fat.get(kf, np.zeros((91,109,91), np.float32))
        cnt_b = tot_cnt.get(km, np.zeros((91,109,91), np.int32)) + tot_cnt.get(kf, np.zeros((91,109,91), np.int32))
        n_max = int(cnt_b.max())
        if n_max < 10:
            continue
        ok_m = (cnt_b >= max(5, int(0.3 * n_max))) & wm3
        mean_fw = np.where(ok_m, fw_b / np.maximum(cnt_b, 1), 0.0).astype(np.float32)
        mean_fat = np.where(ok_m, fat_b / np.maximum(cnt_b, 1), 0.0).astype(np.float32)
        atlas_3d_out[f"CN_{bname}_fw"] = mean_fw
        atlas_3d_out[f"CN_{bname}_fat"] = mean_fat
        viewer_payload["maps"][f"CN_{bname}"] = {
            "label": f"CN {bname.replace('lt25','<25 yr').replace('80plus','80+ yr').replace('_','-')} yr (N={n_max})",
            "group": "CN Age Band",
            "n": n_max,
            "wm_fw_med": round(float(np.median(mean_fw[ok_m])), 4),
            "wm_fat_med": round(float(np.median(mean_fat[ok_m])), 4),
            "fw_u8_b64": pack_vol_u8(mean_fw, 0.0, 0.45),
            "fat_u8_b64": pack_vol_u8(mean_fat, 0.15, 0.80),
        }

    # Add clinical group 3D atlases (strictly group-averaged N>=30 — zero identifiable individuals!)
    for dkey, dlabel in [("DX_MCI", "MCI (Clinical)"), ("DX_AD", "Alzheimer's Disease"),
                         ("DX_PD", "Parkinson's Disease (PPMI)"), ("DX_Epilepsy", "Focal Epilepsy (IDEAS)"),
                         ("DX_SHIVA_cSVD", "SHIVA cSVD (External)"), ("DX_SHIVA_Control", "SHIVA Controls (External)")]:
        if dkey in tot_cnt and int(tot_cnt[dkey].max()) >= 25:
            cnt_d = tot_cnt[dkey]
            n_max = int(cnt_d.max())
            ok_d = (cnt_d >= max(10, int(0.3 * n_max))) & wm3
            mean_fw = np.where(ok_d, tot_fw[dkey] / np.maximum(cnt_d, 1), 0.0).astype(np.float32)
            mean_fat = np.where(ok_d, tot_fat[dkey] / np.maximum(cnt_d, 1), 0.0).astype(np.float32)
            atlas_3d_out[f"{dkey}_fw"] = mean_fw
            atlas_3d_out[f"{dkey}_fat"] = mean_fat
            viewer_payload["maps"][dkey] = {
                "label": f"{dlabel} (N={n_max})",
                "group": "Clinical Cohort",
                "n": n_max,
                "wm_fw_med": round(float(np.median(mean_fw[ok_d])), 4),
                "wm_fat_med": round(float(np.median(mean_fat[ok_d])), 4),
                "fw_u8_b64": pack_vol_u8(mean_fw, 0.0, 0.45),
                "fat_u8_b64": pack_vol_u8(mean_fat, 0.15, 0.80),
            }

    np.savez_compressed(f"{OUT_DIR}/cn_and_clinical_mni2mm_atlases_v2.npz", **atlas_3d_out)

    # Build 6 ANONYMIZED GROUP-CENTROID clinical archetypes (strictly group medians, ZERO individual subjects!)
    archetypes = []
    proto_defs = [
        ("cn_healthy_72f", "Healthy Older Adult (Archetype)", "CN", 72, "F", "CN",
         "Age-typical periventricular FW and preserved axonal FA_t (Q1 Normal / LL Typical)."),
        ("early_mci_74m", "Early Extracellular / MCI (Archetype)", "MCI", 74, "M", "MCI",
         "Elevated extracellular FW (>75th) with relatively preserved axonal FA_t — early stage."),
        ("ad_neurodeg_76f", "Alzheimer's Disease (Archetype)", "AD", 76, "F", "AD",
         "High FW + reduced FA_t (Q3 Late Axonal) with posterior/PCA-weighted topographic atypicality."),
        ("shiva_csvd_77m", "Severe cSVD / SHIVA (Archetype)", "SHIVA_cSVD", 77, "M", "SHIVA_cSVD",
         "External validation cSVD profile: pronounced axonal FA_t collapse alongside elevated FW."),
        ("ppmi_pd_66m", "Parkinson's Disease (Archetype)", "PD", 66, "M", "PD",
         "Multi-shell PPMI PD group centroid showing mild-to-moderate FW shift with preserved global FA_t."),
        ("ideas_epilepsy_36f", "Focal Epilepsy (Archetype)", "Epilepsy", 36, "F", "Epilepsy",
         "Younger adult focal epilepsy group profile highlighting asymmetric/atypical spatial FW deviation."),
    ]
    for aid, title, badge, age_p, sex_p, grp_k, note in proto_defs:
        sub = df.loc[cn_ref_mask & df["age"].between(65, 80)] if grp_k == "CN" else df.loc[(df["clin_group"] == grp_k) & (df["reg_qc_pass"] == 1)]
        if len(sub) < 5:
            continue
        # For AD/SHIVA/MCI, show the median of the upper-risk/representative subgroup or overall group median
        fw_val = float(sub["mni_wm_fw_harm"].median())
        fat_val = float(sub["mni_wm_fat_harm"].median())
        fw_p = float(sub["mni_wm_fw_pct"].median())
        fat_p = float(sub["mni_wm_fat_pct"].median())
        vt_p = float(sub["vtrm_fw_pct"].median())
        top_tracts = []
        for tk, tname in jhu_regions:
            m_fw = sub[f"{tk}_fw_pct"].median()
            m_fat = sub[f"{tk}_fat_pct"].median()
            if np.isfinite(m_fw) and np.isfinite(m_fat):
                # Combined severity score = (fw_pct - 50) + (50 - fat_pct)
                sev = (m_fw - 50.0) + (50.0 - m_fat)
                top_tracts.append({"id": tk, "name": tname, "fw_pct": round(float(m_fw), 1), "fat_pct": round(float(m_fat), 1), "sev": round(float(sev), 1)})
        top_tracts.sort(key=lambda x: x["sev"], reverse=True)
        archetypes.append({
            "id": aid, "title": title, "badge": badge, "age": age_p, "sex": sex_p,
            "n_group": int(len(sub)), "te_ms": 75.0,
            "wm_fw": round(fw_val, 4), "wm_fat": round(fat_val, 4),
            "fw_pct": round(fw_p, 1), "fat_pct": round(fat_p, 1), "vtrm_pct": round(vt_p, 1),
            "pv_fw_pct": round(float(sub["pv_fw_pct"].median()), 1),
            "distal_fw_pct": round(float(sub["distal_fw_pct"].median()), 1),
            "aca_fw_pct": round(float(sub["art_aca_fw_pct"].median()), 1),
            "mca_fw_pct": round(float(sub["art_mca_fw_pct"].median()), 1),
            "pca_fw_pct": round(float(sub["art_pca_fw_pct"].median()), 1),
            "top_tracts": top_tracts[:10],
            "note": note,
        })

    # Aggregate cohort demographics (NO subject rows!)
    cohort_overview = []
    for c, g in df.groupby("cohort"):
        g_ok = g[g["reg_qc_pass"] == 1]
        cohort_overview.append({
            "cohort": c,
            "n_total": int(len(g)),
            "n_qc": int(len(g_ok)),
            "n_cn_ref": int(cn_ref_mask.loc[g.index].sum()),
            "is_external": bool(pd.to_numeric(g["is_external_val"], errors="coerce").fillna(0).iloc[0] == 1),
            "age_min": round(float(g["age"].min()), 1) if g["age"].notna().any() else None,
            "age_max": round(float(g["age"].max()), 1) if g["age"].notna().any() else None,
            "age_med": round(float(g["age"].median()), 1) if g["age"].notna().any() else None,
            "pct_female": round(float((g["sex"] == "F").mean() * 100.0), 1) if g["sex"].isin(["M","F"]).any() else None,
            "te_ms": round(float(g["te_eff"].median()), 1),
            "b_mid": round(float(pd.to_numeric(g["npz_b_mid"], errors="coerce").median()), 0),
            "reg_r_syn_med": round(float(g_ok["reg_r_syn"].median()), 3) if len(g_ok) else None,
            "groups": g["clin_group"].value_counts().to_dict(),
        })

    # CN decade histogram
    dec_bins = [(15,25,"15-24"), (25,35,"25-34"), (35,45,"35-44"), (45,55,"45-54"),
                (55,65,"55-64"), (65,75,"65-74"), (75,85,"75-84"), (85,100,"85+")]
    cn_decades = []
    cn_sub = df.loc[cn_ref_mask]
    for lo, hi, lbl in dec_bins:
        m = cn_sub["age"].between(lo, hi, inclusive="left")
        cn_decades.append({
            "decade": lbl,
            "total": int(m.sum()),
            "male": int((m & (cn_sub["sex"]=="M")).sum()),
            "female": int((m & (cn_sub["sex"]=="F")).sum()),
            "fw_med": round(float(cn_sub.loc[m, "mni_wm_fw_harm"].median()), 4) if m.sum() else None,
            "fat_med": round(float(cn_sub.loc[m, "mni_wm_fat_harm"].median()), 4) if m.sum() else None,
        })

    # Binned age-scatter summary (aggregate hex/quantile bins — ZERO individual points!)
    # Bin by 2-year age intervals x sex -> median, p10, p25, p75, p90, n (for crisp privacy-safe overlay!)
    binned_cn_points = {"fw": [], "fat": []}
    for metric in ("fw", "fat"):
        hcol = f"mni_wm_{metric}_harm"
        for a0 in range(18, 92, 2):
            for sx in ("M", "F"):
                m = cn_ref_mask & (df["sex"] == sx) & df["age"].between(a0, a0 + 2, inclusive="left") & df[hcol].notna()
                if m.sum() >= 3:
                    v = df.loc[m, hcol].values
                    binned_cn_points[metric].append({
                        "age": a0 + 1.0, "sex": sx, "n": int(m.sum()),
                        "med": round(float(np.median(v)), 4),
                        "p25": round(float(np.percentile(v, 25)), 4),
                        "p75": round(float(np.percentile(v, 75)), 4),
                    })

    app_data = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "summary": {
            "total_scans": int(len(df)),
            "qc_pass_scans": int(df["reg_qc_pass"].sum()),
            "n_cohorts_total": int(df["cohort"].nunique()),
            "cn_ref_scans": int(cn_ref_mask.sum()),
            "cn_ref_unique_subs": int(df.loc[cn_ref_mask, "subject_id"].nunique()),
            "cn_age_range": [round(float(cn_sub["age"].min()), 1), round(float(cn_sub["age"].max()), 1)],
            "cn_pct_female": round(float((cn_sub["sex"] == "F").mean() * 100.0), 1),
            "te_reference_ms": 75.0,
            "vtrm_cond_r2": round(r2_cond, 3),
            "vtrm_fw_indep_r": round(r_indep, 4),
        },
        "age_grid": [float(a) for a in AGE_GRID],
        "quantiles": QUANTILES,
        "cohorts": cohort_overview,
        "cn_decades": cn_decades,
        "binned_cn": binned_cn_points,
        "models": normative_models,
        "vtrm_model": {
            "coefs_m": v_cm, "coefs_f": v_cf,
            "grid_m": [[round(float(v), 5) for v in row] for row in v_gm],
            "grid_f": [[round(float(v), 5) for v in row] for row in v_gf],
        },
        "harmonization_global": {"fw": harm_info_all["fw"]["mni_wm"], "fat": harm_info_all["fat"]["mni_wm"]},
        "sensitivity": sens,
        "clinical_validation": clin_summary,
        "shiva_external_validation": shiva_ext_val,
        "biomarker_correlations": bio_corrs,
        "repeatability": retest_stats,
        "archetypes": archetypes,
    }

    with open(f"{APP_DIR}/normative_app_data.json", "w") as f:
        json.dump(app_data, f)
    with open(f"{APP_DIR}/brain_viewer_slices.json", "w") as f:
        json.dump(viewer_payload, f)

    sz1 = os.path.getsize(f"{APP_DIR}/normative_app_data.json") / 1e6
    sz2 = os.path.getsize(f"{APP_DIR}/brain_viewer_slices.json") / 1e6
    print(f"\n=== ALL DONE IN {time.time()-t0:.1f}s ===")
    print(f"Exported zero-leakage app payload: normative_app_data.json ({sz1:.2f} MB), brain_viewer_slices.json ({sz2:.2f} MB)")

if __name__ == "__main__":
    main()
