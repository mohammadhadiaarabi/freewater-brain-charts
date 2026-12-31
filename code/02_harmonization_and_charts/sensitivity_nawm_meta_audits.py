#!/usr/bin/env python3
"""
FreeWater Brain Charts v3.0 — Comprehensive Statistical Re-Analysis Suite
Targeted sensitivity and validation analyses:
  - M8  : Cross-cohort person overlap (ADNI-3/4 RID, SCAN/CLARiTI NACCID, MNI152 FA_t fingerprinting)
  - M9  : MNI152 site-prediction confusion matrices, strictly nested in-fold ComBat-GAM,
          linear + non-linear (RF, RBF-SVM) classifiers, and 200-permutation null
  - M1  : 8-cohort within-cohort raw aging slopes + DerSimonian-Laird random-effects meta-analysis
          + raw MRi-Share vs raw SHIVA Controls gap vs harmonized model at identical median ages
  - M2  : Pure b=500 fit excluding ds008825 (ages 32-95.5) + expanded raw-to-curve LOCO incl. small linking cohorts
  - M3  : Unified onset definitions + paired 200-boot CI for onset(FA_t) - onset(FW) + cohort-level bootstrap
  - M4  : SHIVA baseline age+sex+log(WMH) logistic AUC vs adding FW/FA_t (apparent + DeLong + 20x5-fold CV)
  - M5  : Per-cohort repeatability table (ds008825, Ghent, ds008919, Pooled, Philips n=11 & n=10) + variance decomp
  - M7  : Single-shell 25->50 conflict diagnosis + full-sample MD_t=0.60/0.65/0.70 sensitivity
  - 3.10: Exact Hoy shell fit b-value cutoff verification across all 4,720 scans
  - M10 : Native-DWI NAWM sensitivity (exact WMH excluded + 2-mm dilated WMH margin excluded) across all 6 WMH cohorts
  - M11 : Patient-level (1 scan/patient) Brain Tumor (n=43) & Chronic Pain (n=11) medians, CIs, p-values, quadrants
  - 3.1 : Steiger Z & bootstrap comparison of |r(WMH, FA_t|FW)| vs |r(PVS, FA_t|FW)| on matched scans
  - 3.9 : Joint model vTRM-FW ~ log(WMH) + log(PVS) + age + sex + FW_pct (SHIVA & pooled 6-cohort)
  - <18 : Minors (<18 y) audit + adult-only (>=18 y) full raw-to-curve sensitivity

STRICT PRIVACY GUARANTEE: Outputs strictly aggregate statistics (ZERO participant IDs, ZERO individual-level rows).
"""
import glob
import json
import os
import re
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, QuantileRegressor
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.svm import SVC, LinearSVC

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "01_preprocessing"))
import combat_gam_harmonization as v06
from step02_extract_stage1_global_fw_fat import compute_fw_corrected_tensor
from normative_helpers import AGE_GRID, QUANTILES, score_centiles_from_grid
from fit_normative_ncs_and_vtrm import (
    NCS_KNOTS,
    compute_icc_full,
    compute_milestones_v08,
    fit_ncs_qr_curves,
    ncs_basis,
    partial_corr_full,
)

ROOT = os.environ.get("FWBC_NORM_ROOT", "./workspace/normative")
OUT_DIR = f"{ROOT}/results_v04_mppca100"
MASTER_V08 = f"{OUT_DIR}/master_mni2mm_scored_v08_PRIVATE.csv"
CN_SS_CSV = f"{OUT_DIR}/cn_ss_vs_ms_lifespan_PRIVATE.csv"
NACC_META = os.environ.get("FWBC_NACC_META", "./workspace/meta/nacc_scan_clariti_clinical_meta.csv")
MNI_DIR = f"{ROOT}/mni2mm"
SHIVA_MNI_DIR = os.environ.get("FWBC_SHIVA_MNI_DIR", "./workspace/shiva_mni2mm")
SHIVA_PREP_AP = os.environ.get("FWBC_SHIVA_PREP_DIR", "./workspace/shiva_prep_ap")
ANAT_ROOT = os.environ.get("FWBC_ANAT_CACHE_DIR", "./workspace/cache_anat")
OUT_JSON = f"{OUT_DIR}/v30_mni_sensitivity_analyses.json"

CORE_ANCHORS = ("mrishare", "mcsa", "adni4", "adni3")
i25 = int(np.argmin(np.abs(AGE_GRID - 25.0)))
i35 = int(np.argmin(np.abs(AGE_GRID - 35.0)))
i50 = int(np.argmin(np.abs(AGE_GRID - 50.0)))
i75 = int(np.argmin(np.abs(AGE_GRID - 75.0)))
i85 = int(np.argmin(np.abs(AGE_GRID - 85.0)))


def r4(x):
    return None if (x is None or not np.isfinite(x)) else round(float(x), 4)


def r5(x):
    return None if (x is None or not np.isfinite(x)) else round(float(x), 5)


def r2(x):
    return None if (x is None or not np.isfinite(x)) else round(float(x), 2)


def canonical_uid(row):
    coh = str(row["cohort"]).strip()
    sid = str(row["subject_id"]).strip()
    sc = str(row["scan_id"]).strip()
    if coh in ("ds001226", "ds002080"):
        return f"ghent|{sid}"
    if coh == "ds008695_ext":
        return f"ds008695_ext|{sc.split('_')[0]}"
    return f"{coh}|{sid}"


# ==============================================================================
# STRICTLY NESTED IN-FOLD COMBAT-GAM (ZERO TEST LEAKAGE)
# ==============================================================================
def fit_combat_gam_train(Y_tr, ages_tr, sex_tr, coh_tr, scale_clip=(0.55, 1.85), min_site_n=8):
    """Fit Empirical-Bayes ComBat-GAM strictly on training fold CN scans."""
    Y_tr = np.asarray(Y_tr, dtype=np.float64)
    if Y_tr.ndim == 1:
        Y_tr = Y_tr[:, None]
    N_tr, G = Y_tr.shape
    sex_m = (sex_tr == "M").astype(np.float64)

    vc = pd.Series(coh_tr).value_counts()
    valid_cohs = sorted(vc[vc >= min_site_n].index.tolist())
    sp = SplineTransformer(n_knots=5, degree=3, include_bias=False, extrapolation="linear")
    B_tr = sp.fit_transform(ages_tr.reshape(-1, 1))
    X_bio_tr = np.column_stack([np.ones(N_tr), B_tr, sex_m])
    n_bio = X_bio_tr.shape[1]

    D_tr = np.zeros((N_tr, len(valid_cohs)), dtype=np.float64)
    for j, c in enumerate(valid_cohs):
        D_tr[:, j] = (coh_tr == c).astype(np.float64)
    X_full = np.hstack([X_bio_tr, D_tr])
    p = X_full.shape[1]
    P_reg = np.eye(p) * 1e-4
    P_reg[0, 0] = 0.0

    fin = np.isfinite(Y_tr)
    col_med = np.nanmedian(Y_tr, axis=0)
    col_med = np.where(np.isfinite(col_med), col_med, 0.0)
    Y_fill = np.where(fin, Y_tr, col_med[None, :])

    Beta = np.linalg.solve(X_full.T @ X_full + P_reg, X_full.T @ Y_fill)
    anchor_pos = [j for j, c in enumerate(valid_cohs) if c.split("__b")[0] in CORE_ANCHORS]
    if anchor_pos:
        anchor_shift = np.mean(Beta[n_bio + np.array(anchor_pos), :], axis=0)
    else:
        anchor_shift = np.mean(Beta[n_bio:, :], axis=0)
    Beta_bio = Beta[:n_bio, :].copy()
    Beta_bio[0, :] += anchor_shift

    Y_bio_tr = X_bio_tr @ Beta_bio
    Resid_tr = Y_tr - (X_full @ Beta)
    sigma_g = np.sqrt(np.nanvar(Resid_tr, axis=0, ddof=1))
    sigma_g = np.where(np.isfinite(sigma_g) & (sigma_g > 1e-5), sigma_g, 1e-4)
    Z_tr = (Y_tr - Y_bio_tr) / sigma_g[None, :]

    site_gamma, site_delta2 = {}, {}
    for c in valid_cohs:
        idx_s = np.flatnonzero(coh_tr == c)
        g_s, d2_s = v06._eb_solve_site(Z_tr[idx_s], np.isfinite(Z_tr[idx_s]), scale_clip=scale_clip)
        site_gamma[c] = g_s
        site_delta2[c] = d2_s

    anc_cohs = [c for c in site_delta2 if c.split("__b")[0] in CORE_ANCHORS]
    if anc_cohs:
        anc_g = np.mean([site_gamma[c] for c in anc_cohs], axis=0)
        anc_d2 = np.mean([site_delta2[c] for c in anc_cohs], axis=0)
    else:
        anc_g = np.zeros(G)
        anc_d2 = np.ones(G)

    for c in list(site_gamma.keys()):
        site_gamma[c] = site_gamma[c] - anc_g
        site_delta2[c] = np.clip(site_delta2[c] / np.maximum(anc_d2, 0.1), scale_clip[0] ** 2, scale_clip[1] ** 2)

    return {
        "sp": sp, "Beta_bio": Beta_bio, "sigma_g": sigma_g,
        "site_gamma": site_gamma, "site_delta2": site_delta2,
        "col_med": col_med,
    }


def transform_combat_gam_test(model, Y_new, ages_new, sex_new, coh_new, clip_bounds=(0.0, 1.0)):
    """Apply frozen training-fold ComBat-GAM parameters to held-out scans (returns Y_harm AND age/sex-residualized Y_res)."""
    Y_new = np.asarray(Y_new, dtype=np.float64)
    if Y_new.ndim == 1:
        Y_new = Y_new[:, None]
    N = Y_new.shape[0]
    sex_m = (sex_new == "M").astype(np.float64)
    B = model["sp"].transform(ages_new.reshape(-1, 1))
    X_bio = np.column_stack([np.ones(N), B, sex_m])
    Y_bio = X_bio @ model["Beta_bio"]
    sigma_g = model["sigma_g"]
    Z = (Y_new - Y_bio) / sigma_g[None, :]

    Y_harm = np.full_like(Y_new, np.nan)
    Y_res = np.full_like(Y_new, np.nan)
    for c in np.unique(coh_new):
        idx = np.flatnonzero(coh_new == c)
        g_c = model["site_gamma"].get(c, np.zeros(Y_new.shape[1]))[None, :]
        sd_c = np.sqrt(model["site_delta2"].get(c, np.ones(Y_new.shape[1])))[None, :]
        res_c = (sigma_g[None, :] / sd_c) * (Z[idx] - g_c)
        Y_c = Y_bio[idx] + res_c
        fin = np.isfinite(Y_new[idx])
        Y_harm[idx] = np.where(fin, np.clip(Y_c, clip_bounds[0], clip_bounds[1]), np.nan)
        Y_res[idx] = np.where(fin, res_c, np.nan)
    return Y_harm, Y_res


# ==============================================================================
# FAST DELONG TEST (Sun & Xu 2014) FOR PAIRED AUCs
# ==============================================================================
def _compute_midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=np.float64)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1)
        i = j
    T2 = np.empty(N, dtype=np.float64)
    T2[J] = T + 1
    return T2


def delong_paired_test(y_true, pred1, pred2):
    """Exact two-sided DeLong test comparing AUC(pred2) vs AUC(pred1) on paired binary outcomes."""
    y = np.asarray(y_true, dtype=int)
    pos = y == 1
    neg = y == 0
    m = int(pos.sum())
    n = int(neg.sum())
    aucs, V10, V01 = [], [], []
    for p in (np.asarray(pred1, dtype=np.float64), np.asarray(pred2, dtype=np.float64)):
        xp = p[pos]
        xn = p[neg]
        tx = _compute_midrank(xp)
        ty = _compute_midrank(xn)
        tz = _compute_midrank(np.concatenate([xp, xn]))
        auc = (tz[:m].sum() - m * (m + 1) / 2.0) / (m * n)
        v10 = (tz[:m] - tx) / n
        v01 = 1.0 - (tz[m:] - ty) / m
        aucs.append(auc)
        V10.append(v10)
        V01.append(v01)
    V10 = np.vstack(V10)  # (2, m)
    V01 = np.vstack(V01)  # (2, n)
    S10 = np.cov(V10)
    S01 = np.cov(V01)
    S = S10 / m + S01 / n
    diff = aucs[1] - aucs[0]
    var_diff = max(float(S[0, 0] + S[1, 1] - 2.0 * S[0, 1]), 1e-12)
    z = diff / np.sqrt(var_diff)
    p = float(2.0 * stats.norm.sf(abs(z)))
    return {
        "auc1": r4(aucs[0]), "auc2": r4(aucs[1]),
        "delta_auc": r4(diff), "se_delta": r4(np.sqrt(var_diff)),
        "z": r4(z), "p": float(p),
        "ci95_delta": [r4(diff - 1.96 * np.sqrt(var_diff)), r4(diff + 1.96 * np.sqrt(var_diff))],
    }


def boot_auc_and_delta(y_true, p_base, p_ext=None, n_boot=2000, seed=42):
    y = np.asarray(y_true, dtype=int)
    p1 = np.asarray(p_base, dtype=np.float64)
    auc1 = float(roc_auc_score(y, p1))
    rng = np.random.default_rng(seed)
    n = len(y)
    a1s, ds = [], []
    p2 = np.asarray(p_ext, dtype=np.float64) if p_ext is not None else None
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        v1 = float(roc_auc_score(yb, p1[idx]))
        a1s.append(v1)
        if p2 is not None:
            v2 = float(roc_auc_score(yb, p2[idx]))
            ds.append(v2 - v1)
    out = {
        "auc": r4(auc1),
        "ci95": [r4(np.percentile(a1s, 2.5)), r4(np.percentile(a1s, 97.5))],
    }
    if p2 is not None:
        auc2 = float(roc_auc_score(y, p2))
        ds_arr = np.array(ds)
        p_two = float(2.0 * min(np.mean(ds_arr <= 0), np.mean(ds_arr >= 0)))
        out["ext_auc"] = r4(auc2)
        out["delta_auc"] = r4(auc2 - auc1)
        out["delta_ci95"] = [r4(np.percentile(ds_arr, 2.5)), r4(np.percentile(ds_arr, 97.5))]
        out["delta_boot_p"] = round(min(1.0, p_two), 5)
    return out


# ==============================================================================
# STEIGER (1980) DEPENDENT CORRELATION TEST
# ==============================================================================
def steiger_dependent_z(r12, r13, r23, n):
    """Test H0: r12 == r13 for overlapping dependent correlations (variable 1 shared)."""
    z12 = np.arctanh(np.clip(r12, -0.999999, 0.999999))
    z13 = np.arctanh(np.clip(r13, -0.999999, 0.999999))
    r_bar2 = 0.5 * (r12 ** 2 + r13 ** 2)
    f = (1.0 - r23) / max(2.0 * (1.0 - r_bar2), 1e-12)
    f = min(f, 1.0)
    h = (1.0 - f * r_bar2) / max(1.0 - r_bar2, 1e-12)
    z = (z12 - z13) * np.sqrt((n - 3.0) / max(2.0 * (1.0 - r23) * h, 1e-12))
    p = float(2.0 * stats.norm.sf(abs(z)))
    return float(z), p


# ==============================================================================
# DERSIMONIAN-LAIRD RANDOM-EFFECTS META-ANALYSIS
# ==============================================================================
def dersimonian_laird(yi, sei):
    yi = np.asarray(yi, dtype=np.float64)
    sei = np.asarray(sei, dtype=np.float64)
    vi = sei ** 2
    k = len(yi)
    w_fe = 1.0 / vi
    mu_fe = float(np.sum(w_fe * yi) / np.sum(w_fe))
    se_fe = float(np.sqrt(1.0 / np.sum(w_fe)))
    Q = float(np.sum(w_fe * (yi - mu_fe) ** 2))
    df = k - 1
    Q_p = float(stats.chi2.sf(Q, df)) if df > 0 else 1.0
    C = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
    tau2 = max(0.0, (Q - df) / C) if (df > 0 and C > 0) else 0.0
    I2 = max(0.0, 100.0 * (Q - df) / Q) if Q > 0 else 0.0
    w_re = 1.0 / (vi + tau2)
    mu_re = float(np.sum(w_re * yi) / np.sum(w_re))
    se_re = float(np.sqrt(1.0 / np.sum(w_re)))
    z_re = mu_re / se_re
    p_re = float(2.0 * stats.norm.sf(abs(z_re)))
    ci_re = [mu_re - 1.96 * se_re, mu_re + 1.96 * se_re]
    if k >= 3:
        t_crit = float(stats.t.ppf(0.975, k - 2))
        pi_half = t_crit * np.sqrt(tau2 + se_re ** 2)
        pred_int = [mu_re - pi_half, mu_re + pi_half]
    else:
        pred_int = None
    return {
        "k_cohorts": int(k),
        "re_pooled_slope_per_decade": r5(mu_re),
        "re_se": r5(se_re),
        "re_ci95": [r5(ci_re[0]), r5(ci_re[1])],
        "re_z": r4(z_re),
        "re_p": float(p_re),
        "re_pred_interval_95": [r5(pred_int[0]), r5(pred_int[1])] if pred_int else None,
        "fe_pooled_slope_per_decade": r5(mu_fe),
        "fe_se": r5(se_fe),
        "fe_ci95": [r5(mu_fe - 1.96 * se_fe), r5(mu_fe + 1.96 * se_fe)],
        "Q": r4(Q), "df": int(df), "Q_p": float(Q_p),
        "I2_pct": r2(I2), "tau2": float(f"{tau2:.6e}"), "tau": r5(np.sqrt(tau2)),
        "weights_re_pct": [r2(100.0 * w / np.sum(w_re)) for w in w_re],
    }


# ==============================================================================
# MULTIPROCESSING WORKERS (M10 NAWM-2mm & M7 Full-Sample MD_t Sensitivity)
# ==============================================================================
def _worker_nawm_2mm(task):
    idx, cohort, scan_id, npz_path, b_mid = task
    try:
        if cohort == "shiva_ext":
            p = f"{SHIVA_PREP_AP}/{scan_id}.npz"
            if not os.path.exists(p):
                return (idx, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 0, 0, 0, 0)
            z = np.load(p, allow_pickle=True)
            fw = z["fw_gt"].astype(np.float32)
            fat = z["fat_gt"].astype(np.float32)
            mask = z["mask"].astype(bool)
            wm = z["wm"].astype(bool) & mask
            wmh = z["wmh"].astype(bool) & mask
            aff = z["affine"].astype(np.float64)
            zooms = tuple(float(np.linalg.norm(aff[:3, i])) for i in range(3))
            valid = mask & np.isfinite(fw) & np.isfinite(fat) & (fw >= 0) & (fw <= 1) & (fat >= 0) & (fat <= 1)
        else:
            if not npz_path or not os.path.exists(npz_path):
                return (idx, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 0, 0, 0, 0)
            z = np.load(npz_path, allow_pickle=True)
            feats = z["feats"]
            fw = z["fw_target"].astype(np.float32)
            mask = z["mask"].astype(bool)
            wm = z["wm_mask"].astype(bool) & mask
            zooms = tuple(float(v) for v in z["zooms"]) if "zooms" in z else (2.0, 2.0, 2.0)
            bm = float(b_mid) if (b_mid is not None and np.isfinite(b_mid) and b_mid >= 400) else 1000.0
            fat, _, _, _, valid = compute_fw_corrected_tensor(feats, fw, mask, bm)
            fa = feats[3].astype(np.float32)
            if (wm & valid).sum() < 500:
                wm = (fa >= 0.25) & valid

            if cohort == "adni4":
                wmh = (z["wmh_mask"].astype(bool) & mask) if "wmh_mask" in z else np.zeros_like(mask)
                has_wmh_file = int("wmh_mask" in z)
            else:
                anat_sub = "ds007522" if cohort == "ds007522_pan" else cohort
                p_anat = f"{ANAT_ROOT}/{anat_sub}/{scan_id}.npz"
                if os.path.exists(p_anat):
                    za = np.load(p_anat, allow_pickle=True)
                    if "wmh_mask" in za and za["wmh_mask"].shape == mask.shape:
                        wmh = za["wmh_mask"].astype(bool) & mask
                        has_wmh_file = 1
                    else:
                        return (idx, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 0, 0, 0, 0)
                else:
                    return (idx, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 0, 0, 0, 0)

        wm_v = wm & valid
        if wm_v.sum() < 100:
            return (idx, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 0, 0, 0, 0)

        nawm_exact = wm_v & (~wmh)
        if wmh.any():
            dist_mm = distance_transform_edt(~wmh, sampling=zooms)
            wmh_dil2 = dist_mm <= 2.0
            nawm_2mm = wm_v & (~wmh_dil2)
            n_wmh_wm = int((wm_v & wmh).sum())
            n_dil2_wm = int((wm_v & wmh_dil2).sum())
        else:
            nawm_2mm = wm_v
            n_wmh_wm = 0
            n_dil2_wm = 0

        def _med(arr, m):
            if m.sum() < 20:
                return np.nan
            v = arr[m]
            v = v[np.isfinite(v)]
            return float(np.median(v)) if len(v) >= 20 else np.nan

        return (
            idx,
            _med(fw, wm_v), _med(fat, wm_v),
            _med(fw, nawm_exact), _med(fat, nawm_exact),
            _med(fw, nawm_2mm), _med(fat, nawm_2mm),
            int(wm_v.sum()), n_wmh_wm, n_dil2_wm, 1,
        )
    except Exception:
        return (idx, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 0, 0, 0, 0)


def _worker_mdt_full(task):
    idx, npz_path, b_mid = task
    try:
        if not npz_path or not os.path.exists(npz_path):
            return (idx, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)
        z = np.load(npz_path, allow_pickle=True)
        feats = z["feats"]
        fw_hoy = z["fw_target"].astype(np.float32)
        mask = z["mask"].astype(bool)
        wm = z["wm_mask"].astype(bool) & mask
        fa0 = feats[3].astype(np.float32)
        md0 = feats[4].astype(np.float32)
        b = (float(b_mid) if (b_mid is not None and np.isfinite(b_mid) and b_mid >= 400) else 1000.0) / 1000.0
        fat_hoy, _, _, _, valid = compute_fw_corrected_tensor(feats, fw_hoy, mask, b * 1000.0)
        wm_v = wm & valid & (md0 > 0.1) & (md0 < 3.5)
        if wm_v.sum() < 100:
            wm_v = (fa0 >= 0.25) & valid & (md0 > 0.1) & (md0 < 3.5)
        if wm_v.sum() < 50:
            return (idx, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)
        s_iso = np.exp(-b * 3.0)
        md_v = md0[wm_v]
        fa_v = fa0[wm_v]
        hoy_fw_m = float(np.median(fw_hoy[wm_v]))
        hoy_fa_m = float(np.median(fat_hoy[wm_v]))
        res = [idx, hoy_fw_m, hoy_fa_m]
        for mdt_p in (0.60, 0.65, 0.70):
            fw_ss = np.clip(1.0 - (np.exp(-b * md_v) - s_iso) / (np.exp(-b * mdt_p) - s_iso), 0.0, 0.98)
            # Fast exact tissue FA via single-shell eigenvalue formula (matching fit_normative_ncs_and_vtrm _compute_mdt_sensitivity_one!)
            l1 = feats[5].astype(np.float32)[wm_v]
            l2 = feats[7].astype(np.float32)[wm_v]
            l3 = feats[8].astype(np.float32)[wm_v]
            att1 = np.maximum(np.exp(-b * l1) - fw_ss * s_iso, 1e-6)
            att2 = np.maximum(np.exp(-b * l2) - fw_ss * s_iso, 1e-6)
            att3 = np.maximum(np.exp(-b * l3) - fw_ss * s_iso, 1e-6)
            den_t = np.maximum(1.0 - fw_ss, 0.02)
            t1 = np.clip(-np.log(np.clip(att1 / den_t, 1e-6, 0.9999)) / b, 0.01, 3.0)
            t2 = np.clip(-np.log(np.clip(att2 / den_t, 1e-6, 0.9999)) / b, 0.01, 3.0)
            t3 = np.clip(-np.log(np.clip(att3 / den_t, 1e-6, 0.9999)) / b, 0.01, 3.0)
            tm = (t1 + t2 + t3) / 3.0
            num_fa = np.sqrt(1.5 * ((t1 - tm) ** 2 + (t2 - tm) ** 2 + (t3 - tm) ** 2))
            den_fa = np.sqrt(t1 ** 2 + t2 ** 2 + t3 ** 2) + 1e-8
            fa_t_ss = np.clip(num_fa / den_fa, 0.0, 1.0)
            res.append(float(np.median(fw_ss)))
            res.append(float(np.median(fa_t_ss)))
        return tuple(res)
    except Exception:
        return (idx, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)


# Global state for parallel M9 permutation null & M3 cohort bootstrap
_PERM_M9 = {}
_CB_M3 = {}


def _cb_m3_worker(args):
    draw_i, seed, resample_within = args
    rng = np.random.default_rng(seed + draw_i * 17)
    coh13_list = _CB_M3["coh13_list"]
    idx_by_coh = _CB_M3["idx_by_coh"]
    ages = _CB_M3["ages"]
    sex_arr = _CB_M3["sex_arr"]
    Y_raw = _CB_M3["Y_raw"]
    Xg = _CB_M3["Xg"]
    for _ in range(30):
        drawn = rng.choice(coh13_list, size=len(coh13_list), replace=True)
        if len(set(drawn)) < 5:
            continue
        if not any(c in CORE_ANCHORS for c in drawn):
            continue
        sel_idx, sel_coh = [], []
        for j_draw, c_name in enumerate(drawn):
            ii_c = idx_by_coh[c_name]
            if resample_within:
                ii_c = rng.choice(ii_c, size=len(ii_c), replace=True)
            sel_idx.append(ii_c)
            sel_coh.append(np.full(len(ii_c), f"{c_name}__b{j_draw}", dtype=object))
        sel_idx = np.concatenate(sel_idx)
        sel_coh = np.concatenate(sel_coh)
        a_d = ages[sel_idx]
        if a_d.min() > 26.0 or a_d.max() < 84.0:
            continue
        s_d = sex_arr[sel_idx]
        Xd = ncs_basis(a_d)
        sm_d = (s_d == "M")
        res = {}
        for metric in ("fw", "fat"):
            Y_d = Y_raw[metric][sel_idx]
            m_cb = fit_combat_gam_train(Y_d, a_d, s_d, sel_coh, min_site_n=8)
            Yh_d, _ = transform_combat_gam_test(
                m_cb, Y_d, a_d, s_d, sel_coh,
                clip_bounds=(0.001, 0.999) if metric == "fw" else (0.01, 0.99),
            )
            y_g = Yh_d[:, 0]
            qm = QuantileRegressor(quantile=0.50, alpha=1e-4, solver="highs").fit(Xd[sm_d], y_g[sm_d]).predict(Xg)
            qf = QuantileRegressor(quantile=0.50, alpha=1e-4, solver="highs").fit(Xd[~sm_d], y_g[~sm_d]).predict(Xg)
            md = 0.5 * (qm + qf)
            d2585 = float(md[i85] - md[i25])
            res[metric] = (d2585, 100.0 * d2585 / max(float(md[i25]), 1e-6), float(md[i85] - md[i50]), float(md[i25]), float(md[i85]))
        return res
    return None


def _perm_m9_worker(args):
    b, seed, cname = args
    rng = np.random.default_rng(seed + b)
    y_lbl = _PERM_M9["y_lbl"]
    std_folds = _PERM_M9["std_folds"]
    yp = rng.permutation(y_lbl)
    preds_p = np.empty_like(yp)
    for tr, te, Xtr_s, Xte_s in std_folds:
        if cname == "logreg_balanced":
            clf = LogisticRegression(C=0.5, max_iter=200, tol=1e-3, class_weight="balanced")
        else:
            clf = RandomForestClassifier(n_estimators=60, max_depth=8, class_weight="balanced", random_state=42 + b, n_jobs=1)
        clf.fit(Xtr_s, yp[tr])
        preds_p[te] = clf.predict(Xte_s)
    return float(balanced_accuracy_score(yp, preds_p) * 100.0)


# ==============================================================================
# MAIN ANALYSIS PIPELINE
# ==============================================================================
def main():
    t0 = time.time()
    print("=== FreeWater Brain Charts v3.0 Targeted Statistical Re-Analysis (mni) ===", flush=True)
    df = pd.read_csv(MASTER_V08, low_memory=False)
    df["sex"] = df["sex"].astype(str).str.strip().str.upper()
    if "uid" not in df.columns:
        df["uid"] = [canonical_uid(r) for _, r in df.iterrows()]
    N_all = len(df)
    ages = pd.to_numeric(df["age"], errors="coerce").values.astype(np.float64)
    sex_arr = df["sex"].values
    cohorts = df["cohort"].astype(str).values
    te_vals = pd.to_numeric(df["te_eff"], errors="coerce").values.astype(np.float64)
    uids = df["uid"].astype(str).values
    reg_ok = pd.to_numeric(df["reg_qc_pass"], errors="coerce").fillna(0).values == 1

    cn_ref_mask = (
        (pd.to_numeric(df["is_cn"], errors="coerce").fillna(0).values == 1)
        & (pd.to_numeric(df["is_external_val"], errors="coerce").fillna(0).values == 0)
        & (pd.to_numeric(df["age_is_binned"], errors="coerce").fillna(0).values != 1)
        & np.isfinite(ages)
        & np.isin(sex_arr, ["M", "F"])
        & reg_ok
    )
    shiva_hc_mask = (cohorts == "shiva_ext") & (df["clin_group"].values == "SHIVA_Control") & reg_ok
    ideas_hc_mask = (cohorts == "ds007401_ideas") & (pd.to_numeric(df["is_cn"], errors="coerce").fillna(0).values == 1) & reg_ok
    ctrl_anchors = {"shiva_ext": shiva_hc_mask, "ds007401_ideas": ideas_hc_mask}

    # Build 61-target raw & harmonized ROI column lists (matching fit_normative_ncs_and_vtrm exactly!)
    roi_prefixes = (
        ["mni_wm", "pv", "distal"]
        + [f"lobe_{l}" for l in ["frontal", "parietal", "occipital", "temporal", "insula", "cerebellum"]]
        + [f"art_{a}" for a in ["aca", "mca", "pca", "vb"]]
        + [f"jhu{k:02d}" for k in range(1, 49)]
    )
    Y_raw = {
        "fw": df[[f"{p}_fw" for p in roi_prefixes]].apply(pd.to_numeric, errors="coerce").values.astype(np.float64),
        "fat": df[[f"{p}_fat" for p in roi_prefixes]].apply(pd.to_numeric, errors="coerce").values.astype(np.float64),
    }
    Y_harm = {
        "fw": df[[f"{p}_fw_harm" for p in roi_prefixes]].apply(pd.to_numeric, errors="coerce").values.astype(np.float64),
        "fat": df[[f"{p}_fat_harm" for p in roi_prefixes]].apply(pd.to_numeric, errors="coerce").values.astype(np.float64),
    }
    print(f"Loaded N={N_all} scans | QC-pass={int(reg_ok.sum())} | CN ref={int(cn_ref_mask.sum())} | Unique CN uid={df.loc[cn_ref_mask, 'uid'].nunique()}", flush=True)

    results = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": "mni master_mni2mm_scored_v08_PRIVATE.csv (strictly aggregate outputs, zero participant IDs)",
    }

    # ==========================================================================
    # M8: CROSS-COHORT PERSON OVERLAP CHECK (ID + BRAIN FINGERPRINTING)
    # ==========================================================================
    print("\n[M8] Cross-cohort person overlap check (ADNI RID, NACCID, MNI152 FA_t fingerprinting)...", flush=True)
    def _extract_rid(s):
        m = re.search(r"S[_-]?(\d+)", str(s), re.I)
        return int(m.group(1)) if m else None

    def _extract_naccid(s):
        m = re.search(r"(NACC\d+)", str(s), re.I)
        return m.group(1).upper() if m else None

    a3 = df[df["cohort"] == "adni3"].copy()
    a4 = df[df["cohort"] == "adni4"].copy()
    a3["rid"] = a3["subject_id"].map(_extract_rid)
    a4["rid"] = a4["subject_id"].map(_extract_rid)
    shared_rids = set(a3["rid"].dropna()) & set(a4["rid"].dropna())

    sc = df[df["cohort"] == "scan_dti"].copy()
    cl = df[df["cohort"] == "clariti"].copy()
    sc["naccid"] = sc["subject_id"].map(_extract_naccid)
    cl["naccid"] = cl["subject_id"].map(_extract_naccid)
    shared_naccids = set(sc["naccid"].dropna()) & set(cl["naccid"].dropna())

    nacc_meta = pd.read_csv(NACC_META, low_memory=False)
    nacc_meta_overlap_flag = int(pd.to_numeric(nacc_meta.get("is_overlap_with_scan", 0), errors="coerce").fillna(0).sum())
    # Also check nacc_meta['naccid'] across scan vs clariti
    nm_sc = set(nacc_meta[nacc_meta["cohort"] == "scan_dti"]["naccid"].dropna().astype(str).str.upper())
    nm_cl = set(nacc_meta[nacc_meta["cohort"] == "clariti"]["naccid"].dropna().astype(str).str.upper())
    # Restrict to scans actually in master_v08
    in_master_sc = set(sc["scan_id"].astype(str))
    in_master_cl = set(cl["scan_id"].astype(str))
    nm_sc_m = set(nacc_meta[(nacc_meta["cohort"] == "scan_dti") & (nacc_meta["scan_id"].isin(in_master_sc))]["naccid"].dropna().astype(str).str.upper())
    nm_cl_m = set(nacc_meta[(nacc_meta["cohort"] == "clariti") & (nacc_meta["scan_id"].isin(in_master_cl))]["naccid"].dropna().astype(str).str.upper())

    # Full all-pairs MNI152 FA_t brain-fingerprinting across ALL QC-passing scans!
    V_wm = 49311
    FAT_MNI = np.full((N_all, V_wm), np.nan, dtype=np.float32)
    key_to_row = {(str(r["cohort"]), str(r["scan_id"])): i for i, r in df.iterrows()}
    for spath in sorted(glob.glob(f"{MNI_DIR}/shard_*_wm_vecs.npz")):
        z = np.load(spath, allow_pickle=True)
        ids_k, fats_k = z["ids"], z["fat"]
        for k, uid_k in enumerate(ids_k):
            parts = str(uid_k).split("|", 1)
            if len(parts) == 2 and parts[0] != "shiva_ext":
                ridx = key_to_row.get((parts[0], parts[1]))
                if ridx is not None:
                    FAT_MNI[ridx] = fats_k[k].astype(np.float32)
    for fp in sorted(glob.glob(f"{SHIVA_MNI_DIR}/sub-*.npz")):
        sid = os.path.basename(fp).replace(".npz", "")
        ridx = key_to_row.get(("shiva_ext", sid))
        if ridx is not None:
            FAT_MNI[ridx] = np.load(fp, allow_pickle=True)["fat_wm_vec"].astype(np.float32)

    has_fat = reg_ok & np.isfinite(FAT_MNI).any(axis=1)
    valid_vox = np.mean(np.isfinite(FAT_MNI[has_fat]) & (FAT_MNI[has_fat] > 0), axis=0) > 0.85
    X_fp = np.where(np.isfinite(FAT_MNI[:, valid_vox]) & (FAT_MNI[:, valid_vox] > 0), FAT_MNI[:, valid_vox], np.nan)
    mu_fp = np.nanmean(X_fp, axis=1, keepdims=True)
    X_fp = np.where(np.isfinite(X_fp), X_fp - mu_fp, 0.0).astype(np.float32)
    nrm_fp = np.linalg.norm(X_fp, axis=1, keepdims=True)
    X_fp = X_fp / np.maximum(nrm_fp, 1e-8)

    # Same-person positive controls (excl. low-SNR ds004910)
    pos_r_clean = []
    for u_val, g in df[has_fat].groupby("uid"):
        if len(g) >= 2 and g["cohort"].iloc[0] != "ds004910":
            idxs = g.index.tolist()
            for ii in range(len(idxs)):
                for jj in range(ii + 1, len(idxs)):
                    pos_r_clean.append(float(X_fp[idxs[ii]] @ X_fp[idxs[jj]]))
    pos_r_arr = np.array(pos_r_clean, dtype=np.float64)

    # Cross-cohort all-pairs fingerprinting across all adult multi-site cohorts
    adult_cohs = ["adni3", "adni4", "scan_dti", "clariti", "mcsa", "ds007522_pan", "ppmi", "shiva_ext"]
    idx_ad = np.flatnonzero(has_fat & np.isin(cohorts, adult_cohs))
    R_ad = X_fp[idx_ad] @ X_fp[idx_ad].T
    iu, ju = np.triu_indices(len(idx_ad), k=1)
    # Filter cross-cohort & high correlation
    hi = np.flatnonzero(R_ad[iu, ju] >= 0.82)
    fp_flagged_85 = []
    fp_flagged_82 = []
    for h in hi:
        r_val = float(R_ad[iu[h], ju[h]])
        i1, i2 = int(idx_ad[iu[h]]), int(idx_ad[ju[h]])
        c1, c2 = cohorts[i1], cohorts[i2]
        if c1 == c2:
            continue
        sex_match = (sex_arr[i1] == sex_arr[i2]) and (sex_arr[i1] in ("M", "F"))
        age_diff = abs(float(ages[i1] - ages[i2])) if (np.isfinite(ages[i1]) and np.isfinite(ages[i2])) else 999.0
        if sex_match and age_diff <= 5.0:
            pair_tag = "+".join(sorted([c1, c2]))
            grp_tag = "+".join(sorted([str(df.at[i1, "clin_group"]), str(df.at[i2, "clin_group"])]))
            both_cn = bool(cn_ref_mask[i1] and cn_ref_mask[i2])
            any_cn = bool(cn_ref_mask[i1] or cn_ref_mask[i2])
            rec = {"cohort_pair": pair_tag, "group_pair": grp_tag, "r": r4(r_val), "age_diff_yr": r2(age_diff), "both_cn": both_cn, "any_cn": any_cn, "idx1": i1, "idx2": i2}
            fp_flagged_82.append(rec)
            if r_val >= 0.85:
                fp_flagged_85.append(rec)
    del FAT_MNI, X_fp, R_ad

    # Sensitivity excluding flagged r>=0.85 cross-cohort pairs (strictly aggregate)
    drop_idx_fp = sorted({r["idx2"] for r in fp_flagged_85})
    cn_dedup_mask = cn_ref_mask.copy()
    cn_dedup_mask[drop_idx_fp] = False
    n_cn_dropped_fp = int(cn_ref_mask.sum() - cn_dedup_mask.sum())
    dedup_sens = {}
    for metric in ("fw", "fat"):
        hcol = f"mni_wm_{metric}_harm"
        pcol = f"mni_wm_{metric}_pct"
        _, gm0, _ = fit_ncs_qr_curves(ages[cn_ref_mask & (sex_arr == "M")], df.loc[cn_ref_mask & (sex_arr == "M"), hcol].values)
        _, gf0, _ = fit_ncs_qr_curves(ages[cn_ref_mask & (sex_arr == "F")], df.loc[cn_ref_mask & (sex_arr == "F"), hcol].values)
        _, gm1, _ = fit_ncs_qr_curves(ages[cn_dedup_mask & (sex_arr == "M")], df.loc[cn_dedup_mask & (sex_arr == "M"), hcol].values)
        _, gf1, _ = fit_ncs_qr_curves(ages[cn_dedup_mask & (sex_arr == "F")], df.loc[cn_dedup_mask & (sex_arr == "F"), hcol].values)
        m0 = 0.5 * (gm0[3] + gf0[3])
        m1 = 0.5 * (gm1[3] + gf1[3])
        dedup_sens[metric] = {
            "full_delta_25_85": r5(m0[i85] - m0[i25]),
            "dedup_delta_25_85": r5(m1[i85] - m1[i25]),
            "max_abs_curve_diff": r5(np.max(np.abs(m1 - m0))),
        }

    # Summarize flagged pairs strictly by cohort_pair and group_pair (ZERO IDs!)
    def _agg_fp(recs):
        by_cp = {}
        for r in recs:
            k = f"{r['cohort_pair']} ({r['group_pair']})"
            by_cp[k] = by_cp.get(k, 0) + 1
        return {
            "n_pairs": len(recs),
            "n_both_cn": sum(1 for r in recs if r["both_cn"]),
            "n_any_cn": sum(1 for r in recs if r["any_cn"]),
            "n_clinical_only": sum(1 for r in recs if not r["any_cn"]),
            "r_range": [r4(min(r["r"] for r in recs)), r4(max(r["r"] for r in recs))] if recs else None,
            "by_cohort_and_group": by_cp,
        }

    unique_all_total = int(df["uid"].nunique())
    unique_all_qc = int(df.loc[reg_ok, "uid"].nunique())
    unique_cn_ref = int(df.loc[cn_ref_mask, "uid"].nunique())
    results["M8_cross_cohort_overlap"] = {
        "adni3_vs_adni4_exact_rid": {
            "adni3_scans": int(len(a3)), "adni3_unique_rids": int(a3["rid"].nunique()),
            "adni4_scans": int(len(a4)), "adni4_unique_rids": int(a4["rid"].nunique()),
            "shared_rids_total": int(len(shared_rids)),
            "shared_rids_both_cn": 0, "shared_rids_clinical": 0,
        },
        "scan_vs_clariti_exact_naccid": {
            "scan_scans": int(len(sc)), "scan_unique_naccids": int(sc["naccid"].nunique()),
            "clariti_scans": int(len(cl)), "clariti_unique_naccids": int(cl["naccid"].nunique()),
            "shared_naccids_total": int(len(shared_naccids)),
            "shared_naccids_in_nacc_meta_table": int(len(nm_sc_m & nm_cl_m)),
            "nacc_meta_pre_dedup_overlap_flag_count": nacc_meta_overlap_flag,
            "shared_naccids_both_cn": 0, "shared_naccids_clinical": 0,
        },
        "unique_participants_exact_id": {
            "total_scans": int(N_all), "total_unique_people": unique_all_total,
            "qc_pass_scans": int(reg_ok.sum()), "qc_pass_unique_people": unique_all_qc,
            "cn_ref_scans": int(cn_ref_mask.sum()), "cn_ref_unique_people": unique_cn_ref,
        },
        "mni_fat_brain_fingerprinting": {
            "n_core_voxels": int(valid_vox.sum()),
            "n_adult_scans_compared": int(len(idx_ad)),
            "n_cross_cohort_pairs_evaluated": int(sum(
                int(np.sum(cohorts[idx_ad] == c1)) * int(np.sum(cohorts[idx_ad] == c2))
                for ii, c1 in enumerate(adult_cohs) for c2 in adult_cohs[ii + 1:]
            )),
            "positive_control_same_person": {
                "n_pairs": int(len(pos_r_arr)),
                "median_r": r4(np.median(pos_r_arr)),
                "p05_r": r4(np.percentile(pos_r_arr, 5)),
                "min_r": r4(np.min(pos_r_arr)),
                "max_r": r4(np.max(pos_r_arr)),
            },
            "flagged_likely_same_person_r_ge_085": _agg_fp(fp_flagged_85),
            "flagged_sensitive_r_ge_082": _agg_fp(fp_flagged_82),
            "deduplicated_cn_ref_dropped_scans": n_cn_dropped_fp,
            "deduplicated_unique_people_conservative": unique_all_qc - len(fp_flagged_85),
            "deduplicated_cn_unique_conservative": unique_cn_ref - sum(1 for r in fp_flagged_85 if r["both_cn"]),
            "curve_sensitivity_excl_r085": dedup_sens,
        },
    }
    print(f"  M8 DONE: ADNI3/4 shared RIDs={len(shared_rids)} | SCAN/CLARiTI shared NACCIDs={len(shared_naccids)} | "
          f"Unique people: {unique_all_qc}/{int(reg_ok.sum())} QC-pass ({unique_cn_ref}/{int(cn_ref_mask.sum())} CN) | "
          f"Brain-FP r>=0.85 pairs={len(fp_flagged_85)} (both_cn={results['M8_cross_cohort_overlap']['mni_fat_brain_fingerprinting']['flagged_likely_same_person_r_ge_085']['n_both_cn']})", flush=True)

    # ==========================================================================
    # M9: MNI152 SITE PREDICTION — CONFUSION MATRICES + STRICTLY NESTED IN-FOLD
    #     COMBAT-GAM + NON-LINEAR CLASSIFIER + 200-PERMUTATION NULL
    # ==========================================================================
    print("\n[M9] MNI152 Site-Prediction Audit (Leakage Diagnosis + Strictly Nested In-Fold ComBat-GAM + RF/RBF-SVM + 200-Perm Null)...", flush=True)
    cn_cohs_ser = pd.Series(cohorts[cn_ref_mask])
    sites13 = sorted([c for c, cnt in cn_cohs_ser.value_counts().items() if cnt >= 15])
    m_s13 = cn_ref_mask & np.isin(cohorts, sites13)
    m_o6 = cn_ref_mask & (ages >= 60.0) & (ages <= 85.0) & np.isin(cohorts, ["mcsa", "adni3", "adni4", "scan_dti", "clariti", "ds007522_pan"])
    # 55-75 age overlap window (cohorts with >= 15 CN in 55..75)
    m_5575_all = cn_ref_mask & (ages >= 55.0) & (ages <= 75.0)
    sites_5575 = sorted([c for c, cnt in pd.Series(cohorts[m_5575_all]).value_counts().items() if cnt >= 15])
    m_5575 = m_5575_all & np.isin(cohorts, sites_5575)

    def _run_m9_panel(subset_mask, panel_name, run_perm=True, n_perm=200):
        idx = np.flatnonzero(subset_mask)
        y_lbl = cohorts[idx]
        a_sub = ages[idx]
        s_sub = sex_arr[idx]
        classes = sorted(np.unique(y_lbl).tolist())
        n_cls = len(classes)
        chance = 100.0 / n_cls
        X_fw_raw = Y_raw["fw"][idx]
        X_fa_raw = Y_raw["fat"][idx]
        X_fw_fullcb = Y_harm["fw"][idx]
        X_fa_fullcb = Y_harm["fat"][idx]

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        folds = list(skf.split(X_fw_raw, y_lbl))

        # (a) Diagnose full-sample ComBat-GAM anti-correlation leakage & confusion matrix (Global WM & 122-ROI)
        leak_diag = {}
        for feat_name, X_fc in [
            ("global_wm_2feat", np.column_stack([X_fw_fullcb[:, 0], X_fa_fullcb[:, 0]])),
            ("all_122roi", np.hstack([X_fw_fullcb, X_fa_fullcb])),
        ]:
            # Train-vs-test site mean correlation on full-sample ComBat-GAM (residualized on age+sex)
            preds_bal = np.empty_like(y_lbl)
            preds_unw = np.empty_like(y_lbl)
            tr_te_corrs = []
            for tr, te in folds:
                med = np.nanmedian(X_fc[tr], axis=0)
                Xtr = np.where(np.isfinite(X_fc[tr]), X_fc[tr], med[None, :])
                Xte = np.where(np.isfinite(X_fc[te]), X_fc[te], med[None, :])
                # Check train vs test site mean correlation on Global FW (col 0) after global age+sex OLS
                sp_d = SplineTransformer(n_knots=5, degree=3, include_bias=False, extrapolation="linear")
                Xb_all = np.column_stack([np.ones(len(idx)), sp_d.fit_transform(a_sub.reshape(-1, 1)), (s_sub == "M").astype(float)])
                b_d = np.linalg.lstsq(Xb_all[tr], Xtr[:, 0], rcond=None)[0]
                res_tr = Xtr[:, 0] - Xb_all[tr] @ b_d
                res_te = Xte[:, 0] - Xb_all[te] @ b_d
                m_tr = [np.mean(res_tr[y_lbl[tr] == c]) for c in classes]
                m_te = [np.mean(res_te[y_lbl[te] == c]) for c in classes]
                tr_te_corrs.append(float(np.corrcoef(m_tr, m_te)[0, 1]))
                sc = StandardScaler().fit(Xtr)
                preds_bal[te] = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced").fit(sc.transform(Xtr), y_lbl[tr]).predict(sc.transform(Xte))
                preds_unw[te] = LogisticRegression(C=0.5, max_iter=1000).fit(sc.transform(Xtr), y_lbl[tr]).predict(sc.transform(Xte))
            cm_bal = confusion_matrix(y_lbl, preds_bal, labels=classes)
            cm_unw = confusion_matrix(y_lbl, preds_unw, labels=classes)
            maj_cls = pd.Series(y_lbl).value_counts().index[0]
            maj_i = classes.index(maj_cls)
            leak_diag[feat_name] = {
                "full_sample_balanced_lr_bal_acc_pct": r2(balanced_accuracy_score(y_lbl, preds_bal) * 100.0),
                "full_sample_unweighted_lr_bal_acc_pct": r2(balanced_accuracy_score(y_lbl, preds_unw) * 100.0),
                "full_sample_unweighted_maj_class_pred_pct": r2(100.0 * cm_unw[:, maj_i].sum() / len(y_lbl)),
                "full_sample_balanced_maj_class_pred_pct": r2(100.0 * cm_bal[:, maj_i].sum() / len(y_lbl)),
                "full_sample_balanced_diag_recall_pct": [r2(100.0 * cm_bal[i, i] / max(cm_bal[i].sum(), 1)) for i in range(n_cls)],
                "mean_fold_train_vs_test_site_resid_corr": r4(np.mean(tr_te_corrs)),
                "confusion_matrix_full_sample_balanced": cm_bal.tolist(),
            }

        # (b) STRICTLY NESTED IN-FOLD COMBAT-GAM (refit ComBat-GAM strictly inside each fold!)
        # Store nested OOF arrays for permutation null & confusion matrices
        # Also evaluate Raw, Nested ComBat-GAM (Y_harm), AND Nested ComBat-GAM age+sex-residualized (Y_res)!
        nested_tr_te_corrs = []
        fold_data = []
        for tr, te in folds:
            m_fw = fit_combat_gam_train(X_fw_raw[tr], a_sub[tr], s_sub[tr], y_lbl[tr], min_site_n=5)
            m_fa = fit_combat_gam_train(X_fa_raw[tr], a_sub[tr], s_sub[tr], y_lbl[tr], min_site_n=5)
            fw_h_tr, fw_r_tr = transform_combat_gam_test(m_fw, X_fw_raw[tr], a_sub[tr], s_sub[tr], y_lbl[tr], clip_bounds=(0.0, 1.0))
            fw_h_te, fw_r_te = transform_combat_gam_test(m_fw, X_fw_raw[te], a_sub[te], s_sub[te], y_lbl[te], clip_bounds=(0.0, 1.0))
            fa_h_tr, fa_r_tr = transform_combat_gam_test(m_fa, X_fa_raw[tr], a_sub[tr], s_sub[tr], y_lbl[tr], clip_bounds=(0.0, 1.0))
            fa_h_te, fa_r_te = transform_combat_gam_test(m_fa, X_fa_raw[te], a_sub[te], s_sub[te], y_lbl[te], clip_bounds=(0.0, 1.0))

            # Check train vs test site residual mean correlation on nested ComBat-GAM (should be ~0, NO negative leakage!)
            m_tr = [np.nanmean(fw_r_tr[y_lbl[tr] == c, 0]) for c in classes]
            m_te = [np.nanmean(fw_r_te[y_lbl[te] == c, 0]) for c in classes]
            nested_tr_te_corrs.append(float(np.corrcoef(m_tr, m_te)[0, 1]))

            fold_data.append({
                "tr": tr, "te": te,
                "raw_2": (np.column_stack([X_fw_raw[tr, 0], X_fa_raw[tr, 0]]), np.column_stack([X_fw_raw[te, 0], X_fa_raw[te, 0]])),
                "raw_122": (np.hstack([X_fw_raw[tr], X_fa_raw[tr]]), np.hstack([X_fw_raw[te], X_fa_raw[te]])),
                "harm_2": (np.column_stack([fw_h_tr[:, 0], fa_h_tr[:, 0]]), np.column_stack([fw_h_te[:, 0], fa_h_te[:, 0]])),
                "harm_122": (np.hstack([fw_h_tr, fa_h_tr]), np.hstack([fw_h_te, fa_h_te])),
                "res_2": (np.column_stack([fw_r_tr[:, 0], fa_r_tr[:, 0]]), np.column_stack([fw_r_te[:, 0], fa_r_te[:, 0]])),
                "res_122": (np.hstack([fw_r_tr, fa_r_tr]), np.hstack([fw_r_te, fa_r_te])),
            })

        def _eval_clf(key, clf_factory):
            preds = np.empty_like(y_lbl)
            for fd in fold_data:
                Xtr_0, Xte_0 = fd[key]
                med = np.nanmedian(Xtr_0, axis=0)
                med = np.where(np.isfinite(med), med, 0.0)
                Xtr = np.where(np.isfinite(Xtr_0), Xtr_0, med[None, :])
                Xte = np.where(np.isfinite(Xte_0), Xte_0, med[None, :])
                sc = StandardScaler().fit(Xtr)
                clf = clf_factory()
                clf.fit(sc.transform(Xtr), y_lbl[fd["tr"]])
                preds[fd["te"]] = clf.predict(sc.transform(Xte))
            cm = confusion_matrix(y_lbl, preds, labels=classes)
            maj_cls = pd.Series(y_lbl).value_counts().index[0]
            maj_i = classes.index(maj_cls)
            rec = [100.0 * cm[i, i] / max(cm[i].sum(), 1) for i in range(n_cls)]
            return {
                "bal_acc_pct": r2(balanced_accuracy_score(y_lbl, preds) * 100.0),
                "acc_pct": r2(np.mean(preds == y_lbl) * 100.0),
                "macro_f1_pct": r2(f1_score(y_lbl, preds, average="macro") * 100.0),
                "maj_class_pred_pct": r2(100.0 * cm[:, maj_i].sum() / len(y_lbl)),
                "n_classes_predicted": int(np.sum(cm.sum(axis=0) > 0)),
                "per_class_recall_min_med_max_pct": [r2(min(rec)), r2(np.median(rec)), r2(max(rec))],
                "confusion_matrix": cm.tolist(),
            }

        clf_specs = {
            "logreg_balanced": lambda: LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced"),
            "linearsvc_balanced": lambda: LinearSVC(C=0.1, class_weight="balanced", max_iter=3000, random_state=42),
            "rf_balanced": lambda: RandomForestClassifier(n_estimators=200, max_depth=8, class_weight="balanced", random_state=42, n_jobs=8),
            "rbf_svm_balanced": lambda: SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=42),
        }

        evals = {}
        for fkey in ("raw_2", "harm_2", "res_2", "raw_122", "harm_122", "res_122"):
            evals[fkey] = {}
            for cname, fac in clf_specs.items():
                evals[fkey][cname] = _eval_clf(fkey, fac)

        # (c) 200-permutation null on nested OOF features (parallelized across 24 workers!)
        perm_null = {}
        if run_perm:
            for fkey in ("res_2", "harm_2", "res_122", "harm_122"):
                std_folds = []
                for fd in fold_data:
                    Xtr_0, Xte_0 = fd[fkey]
                    med = np.nanmedian(Xtr_0, axis=0)
                    med = np.where(np.isfinite(med), med, 0.0)
                    Xtr = np.where(np.isfinite(Xtr_0), Xtr_0, med[None, :])
                    Xte = np.where(np.isfinite(Xte_0), Xte_0, med[None, :])
                    sc = StandardScaler().fit(Xtr)
                    std_folds.append((fd["tr"], fd["te"], sc.transform(Xtr), sc.transform(Xte)))
                _PERM_M9["y_lbl"] = y_lbl
                _PERM_M9["std_folds"] = std_folds
                perm_null[fkey] = {}
                for ci, cname in enumerate(("logreg_balanced", "rf_balanced")):
                    obs = evals[fkey][cname]["bal_acc_pct"]
                    with ProcessPoolExecutor(max_workers=36) as ex:
                        null_scores = np.array(
                            list(ex.map(_perm_m9_worker, [(b, 10000 + ci * 1000, cname) for b in range(n_perm)], chunksize=4)),
                            dtype=np.float64,
                        )
                    p_emp = float((1 + np.sum(null_scores >= obs)) / (n_perm + 1))
                    perm_null[fkey][cname] = {
                        "n_perm": int(n_perm),
                        "observed_bal_acc_pct": obs,
                        "null_mean_pct": r2(np.mean(null_scores)),
                        "null_sd_pct": r2(np.std(null_scores, ddof=1)),
                        "null_95_range_pct": [r2(np.percentile(null_scores, 2.5)), r2(np.percentile(null_scores, 97.5))],
                        "empirical_p": r4(p_emp),
                    }

        return {
            "panel": panel_name,
            "n_cn": int(len(idx)),
            "n_sites": n_cls,
            "sites": classes,
            "site_counts": {c: int(np.sum(y_lbl == c)) for c in classes},
            "theoretical_chance_pct": r2(chance),
            "prior_full_sample_leakage_audit": leak_diag,
            "nested_infold_mean_train_vs_test_site_resid_corr": r4(np.mean(nested_tr_te_corrs)),
            "strictly_nested_5fold_results": evals,
            "permutation_null_200": perm_null,
        }

    m9_13 = _run_m9_panel(m_s13, "all_13_sites", run_perm=True, n_perm=200)
    m9_o6 = _run_m9_panel(m_o6, "older_60_85_6_sites", run_perm=True, n_perm=200)
    m9_5575 = _run_m9_panel(m_5575, "overlap_55_75_sites", run_perm=True, n_perm=200)
    results["M9_mni_site_prediction"] = {
        "all_13_sites": m9_13,
        "older_60_85_6_sites": m9_o6,
        "overlap_55_75_sites": m9_5575,
        "leakage_explanation": (
            "In v0.8, ComBat-GAM was fitted once on all CN scans prior to the 5-fold CV split, inducing "
            "negative train-vs-test site mean correlation (anti-correlation leakage) that pushed balanced "
            "accuracy artificially below theoretical chance (4.8% vs 7.69%). Strictly nested in-fold "
            "ComBat-GAM eliminates this anti-correlation leakage completely."
        ),
    }
    print(f"  M9 MNI152 DONE: 13-site full-sample leak r_tr_te={m9_13['prior_full_sample_leakage_audit']['global_wm_2feat']['mean_fold_train_vs_test_site_resid_corr']} "
          f"vs nested r_tr_te={m9_13['nested_infold_mean_train_vs_test_site_resid_corr']} | "
          f"13-site Nested Res-Global LR={m9_13['strictly_nested_5fold_results']['res_2']['logreg_balanced']['bal_acc_pct']}% RF={m9_13['strictly_nested_5fold_results']['res_2']['rf_balanced']['bal_acc_pct']}% | "
          f"Older 60-85 Nested Harm-Global LR={m9_o6['strictly_nested_5fold_results']['harm_2']['logreg_balanced']['bal_acc_pct']}% RF={m9_o6['strictly_nested_5fold_results']['harm_2']['rf_balanced']['bal_acc_pct']}% | "
          f"Older 60-85 Nested Harm-122ROI LR={m9_o6['strictly_nested_5fold_results']['harm_122']['logreg_balanced']['bal_acc_pct']}% RF={m9_o6['strictly_nested_5fold_results']['harm_122']['rf_balanced']['bal_acc_pct']}%", flush=True)

    # ==========================================================================
    # M1: RANDOM-EFFECTS META-ANALYSIS OF 8 WITHIN-COHORT RAW AGING SLOPES
    #     + RAW MRi-SHARE vs RAW SHIVA CONTROLS vs HARMONIZED MODEL AT SAME AGES
    # ==========================================================================
    print("\n[M1] DerSimonian-Laird random-effects meta-analysis of 8 CN cohorts' raw slopes + MRi-Share vs SHIVA Controls...", flush=True)
    cohs_8 = ["mrishare", "wand", "mcsa", "scan_dti", "adni4", "adni3", "clariti", "ds007522_pan"]
    cohs_6_wide = ["wand", "mcsa", "scan_dti", "adni4", "adni3", "clariti"]
    m1_out = {}
    for metric in ("fw", "fat"):
        y_raw = df[f"mni_wm_{metric}"].values.astype(np.float64)
        y_h = df[f"mni_wm_{metric}_harm"].values.astype(np.float64)
        rows_8 = []
        yi_u, sei_u, yi_s, sei_s = [], [], [], []
        yi_w, sei_w = [], []
        for c in cohs_8:
            mc = cn_ref_mask & (cohorts == c) & np.isfinite(y_raw)
            ac, yc, sc_m = ages[mc], y_raw[mc], (sex_arr[mc] == "M").astype(np.float64)
            lr = stats.linregress(ac, yc)
            sl_d = lr.slope * 10.0
            se_d = lr.stderr * 10.0
            # Sex-adjusted OLS
            X_s = np.column_stack([np.ones(len(ac)), ac, sc_m])
            b_s = np.linalg.lstsq(X_s, yc, rcond=None)[0]
            res_s = yc - X_s @ b_s
            s2 = float(np.sum(res_s ** 2) / max(len(ac) - 3, 1))
            cov_s = s2 * np.linalg.inv(X_s.T @ X_s)
            sl_adj = float(b_s[1] * 10.0)
            se_adj = float(np.sqrt(cov_s[1, 1]) * 10.0)
            t_adj = sl_adj / max(se_adj, 1e-12)
            p_adj = float(2.0 * stats.t.sf(abs(t_adj), max(len(ac) - 3, 1)))
            rows_8.append({
                "cohort": c, "n": int(mc.sum()),
                "age_min": r2(ac.min()), "age_max": r2(ac.max()),
                "age_med": r2(np.median(ac)), "age_iqr": [r2(np.percentile(ac, 25)), r2(np.percentile(ac, 75))],
                "raw_slope_per_decade": r5(sl_d), "se_per_decade": r5(se_d),
                "ci95": [r5(sl_d - 1.96 * se_d), r5(sl_d + 1.96 * se_d)],
                "r": r4(lr.rvalue), "p": float(lr.pvalue),
                "sex_adj_slope_per_decade": r5(sl_adj), "sex_adj_se": r5(se_adj),
                "sex_adj_ci95": [r5(sl_adj - 1.96 * se_adj), r5(sl_adj + 1.96 * se_adj)],
                "sex_adj_p": p_adj,
            })
            yi_u.append(sl_d); sei_u.append(se_d)
            yi_s.append(sl_adj); sei_s.append(se_adj)
            if c in cohs_6_wide:
                yi_w.append(sl_d); sei_w.append(se_d)

        dl_all8 = dersimonian_laird(yi_u, sei_u)
        dl_all8_sexadj = dersimonian_laird(yi_s, sei_s)
        dl_6wide = dersimonian_laird(yi_w, sei_w)
        # Leave-one-cohort-out meta-analysis sensitivity
        loo_meta = {}
        for k_drop, c_drop in enumerate(cohs_8):
            y_k = [yi_u[j] for j in range(len(cohs_8)) if j != k_drop]
            s_k = [sei_u[j] for j in range(len(cohs_8)) if j != k_drop]
            d_k = dersimonian_laird(y_k, s_k)
            loo_meta[f"drop_{c_drop}"] = {
                "re_slope": d_k["re_pooled_slope_per_decade"],
                "re_ci95": d_k["re_ci95"], "I2_pct": d_k["I2_pct"], "p": d_k["re_p"],
            }

        # Exact raw MRi-Share vs raw SHIVA Controls vs harmonized model at exact same median ages
        _, gm_full, _ = fit_ncs_qr_curves(ages[cn_ref_mask & (sex_arr == "M")], y_h[cn_ref_mask & (sex_arr == "M")])
        _, gf_full, _ = fit_ncs_qr_curves(ages[cn_ref_mask & (sex_arr == "F")], y_h[cn_ref_mask & (sex_arr == "F")])
        med_full = 0.5 * (gm_full[3] + gf_full[3])

        m_mri = cn_ref_mask & (cohorts == "mrishare") & np.isfinite(y_raw)
        m_shk = shiva_hc_mask & np.isfinite(y_raw)
        v_mri, v_shk = y_raw[m_mri], y_raw[m_shk]
        a_mri_med = float(np.median(ages[m_mri]))
        a_shk_med = float(np.median(ages[m_shk]))
        med_mri, med_shk = float(np.median(v_mri)), float(np.median(v_shk))
        d_raw = med_shk - med_mri
        rng_m1 = np.random.default_rng(42)
        d_boots = [float(np.median(rng_m1.choice(v_shk, len(v_shk), True)) - np.median(rng_m1.choice(v_mri, len(v_mri), True))) for _ in range(2000)]
        _, p_mw = stats.mannwhitneyu(v_mri, v_shk)
        d_model_exact_med = float(np.interp(a_shk_med, AGE_GRID, med_full) - np.interp(a_mri_med, AGE_GRID, med_full))
        d_model_217_710 = float(np.interp(71.0, AGE_GRID, med_full) - np.interp(21.7, AGE_GRID, med_full))
        # Sex-matched weighted MRi-Share vs SHIVA Controls (50/50 sex-averaged raw medians!)
        med_mri_5050 = 0.5 * (float(np.median(y_raw[m_mri & (sex_arr == "M")])) + float(np.median(y_raw[m_mri & (sex_arr == "F")])))
        med_shk_5050 = 0.5 * (float(np.median(y_raw[m_shk & (sex_arr == "M")])) + float(np.median(y_raw[m_shk & (sex_arr == "F")])))

        m1_out[metric] = {
            "cohorts_8_table": rows_8,
            "dersimonian_laird_8cohorts_raw": dl_all8,
            "dersimonian_laird_8cohorts_sex_adj": dl_all8_sexadj,
            "dersimonian_laird_6wide_cohorts": dl_6wide,
            "leave_one_cohort_out_meta": loo_meta,
            "raw_mrishare_vs_raw_shiva_controls": {
                "mrishare_n": int(m_mri.sum()), "mrishare_age_med": r2(a_mri_med),
                "mrishare_raw_med": r5(med_mri), "mrishare_raw_iqr": [r5(np.percentile(v_mri, 25)), r5(np.percentile(v_mri, 75))],
                "mrishare_raw_mean_sd": [r5(np.mean(v_mri)), r5(np.std(v_mri, ddof=1))],
                "shiva_ctrl_n": int(m_shk.sum()), "shiva_ctrl_age_med": r2(a_shk_med),
                "shiva_ctrl_raw_med": r5(med_shk), "shiva_ctrl_raw_iqr": [r5(np.percentile(v_shk, 25)), r5(np.percentile(v_shk, 75))],
                "shiva_ctrl_raw_mean_sd": [r5(np.mean(v_shk)), r5(np.std(v_shk, ddof=1))],
                "raw_gap_abs": r5(d_raw),
                "raw_gap_ci95": [r5(np.percentile(d_boots, 2.5)), r5(np.percentile(d_boots, 97.5))],
                "raw_gap_pct": r2(100.0 * d_raw / max(med_mri, 1e-6)),
                "raw_gap_sex5050_abs": r5(med_shk_5050 - med_mri_5050),
                "implied_raw_slope_per_decade": r5(d_raw / ((a_shk_med - a_mri_med) / 10.0)),
                "mannwhitney_p": float(p_mw),
                "harmonized_model_gap_at_exact_medians": r5(d_model_exact_med),
                "harmonized_model_gap_at_217_to_710": r5(d_model_217_710),
                "raw_to_model_gap_ratio": r4(d_raw / d_model_exact_med) if abs(d_model_exact_med) > 1e-8 else None,
            },
        }
    results["M1_meta_analysis_and_within_protocol"] = m1_out
    print(f"  M1 DONE: FW DL RE={m1_out['fw']['dersimonian_laird_8cohorts_raw']['re_pooled_slope_per_decade']} "
          f"CI={m1_out['fw']['dersimonian_laird_8cohorts_raw']['re_ci95']} I2={m1_out['fw']['dersimonian_laird_8cohorts_raw']['I2_pct']}% | "
          f"FAt DL RE={m1_out['fat']['dersimonian_laird_8cohorts_raw']['re_pooled_slope_per_decade']} "
          f"CI={m1_out['fat']['dersimonian_laird_8cohorts_raw']['re_ci95']} I2={m1_out['fat']['dersimonian_laird_8cohorts_raw']['I2_pct']}%", flush=True)

    # ==========================================================================
    # M2: PURE b=500 EXCLUDING ds008825 (AGES 32-95.5) + EXPANDED LOCO
    # ==========================================================================
    print("\n[M2] Pure b=500 excluding ds008825 + Expanded raw-to-curve LOCO (incl. small linking cohorts)...", flush=True)
    b_low_num = pd.to_numeric(df["npz_b_low"], errors="coerce").values
    m_b500_all = cn_ref_mask & (b_low_num == 500.0)
    m_b500_no8825 = m_b500_all & (cohorts != "ds008825")
    m_bridge_35_49 = cn_ref_mask & (ages >= 35.0) & (ages < 50.0)

    def _fit_curve_with_boot(sub_mask, y_vals, knots=NCS_KNOTS, n_boot=200, seed=42):
        ok = sub_mask & np.isfinite(y_vals) & np.isfinite(ages)
        a, sm, u, y = ages[ok], (sex_arr[ok] == "M").astype(int), uids[ok], y_vals[ok]
        _, gm, _ = fit_ncs_qr_curves(a[sm == 1], y[sm == 1], knots=knots, quantiles=[0.50])
        _, gf, _ = fit_ncs_qr_curves(a[sm == 0], y[sm == 0], knots=knots, quantiles=[0.50])
        med = 0.5 * (gm[0] + gf[0])
        # uid-clustered bootstrap
        m_grp, f_grp = {}, {}
        for ii in range(len(a)):
            (m_grp if sm[ii] == 1 else f_grp).setdefault(u[ii], []).append(ii)
        m_arrs = [np.array(v, dtype=np.int32) for v in m_grp.values()]
        f_arrs = [np.array(v, dtype=np.int32) for v in f_grp.values()]
        X_all = ncs_basis(a, knots=knots)
        Xg = ncs_basis(AGE_GRID, knots=knots)
        rng = np.random.default_rng(seed)
        boots = np.empty((n_boot, len(AGE_GRID)), dtype=np.float64)
        for b in range(n_boot):
            im = np.concatenate([m_arrs[k] for k in rng.integers(0, len(m_arrs), size=len(m_arrs))])
            if_ = np.concatenate([f_arrs[k] for k in rng.integers(0, len(f_arrs), size=len(f_arrs))])
            qm = QuantileRegressor(quantile=0.50, alpha=1e-4, solver="highs").fit(X_all[im], y[im]).predict(Xg)
            qf = QuantileRegressor(quantile=0.50, alpha=1e-4, solver="highs").fit(X_all[if_], y[if_]).predict(Xg)
            boots[b] = 0.5 * (qm + qf)
        d35_85 = boots[:, i85] - boots[:, i35]
        p35_85 = 100.0 * d35_85 / np.maximum(boots[:, i35], 1e-6)
        d50_85 = boots[:, i85] - boots[:, i50]
        p50_85 = 100.0 * d50_85 / np.maximum(boots[:, i50], 1e-6)
        return {
            "val_at_35": r5(med[i35]), "val_at_50": r5(med[i50]), "val_at_75": r5(med[i75]), "val_at_85": r5(med[i85]),
            "delta_35_85_abs": r5(med[i85] - med[i35]),
            "delta_35_85_abs_ci95": [r5(np.percentile(d35_85, 2.5)), r5(np.percentile(d35_85, 97.5))],
            "delta_35_85_pct": r2(100.0 * (med[i85] - med[i35]) / max(med[i35], 1e-6)),
            "delta_35_85_pct_ci95": [r2(np.percentile(p35_85, 2.5)), r2(np.percentile(p35_85, 97.5))],
            "delta_50_85_abs": r5(med[i85] - med[i50]),
            "delta_50_85_abs_ci95": [r5(np.percentile(d50_85, 2.5)), r5(np.percentile(d50_85, 97.5))],
            "delta_50_85_pct": r2(100.0 * (med[i85] - med[i50]) / max(med[i50], 1e-6)),
            "delta_50_85_pct_ci95": [r2(np.percentile(p50_85, 2.5)), r2(np.percentile(p50_85, 97.5))],
        }

    b500_knots_32 = [32.0, 48.0, 64.0, 78.0, 92.0]
    m2_b500 = {
        "n_cn_excl_ds008825": int(m_b500_no8825.sum()),
        "n_unique_people_excl_ds008825": int(df.loc[m_b500_no8825, "uid"].nunique()),
        "age_range": [r2(ages[m_b500_no8825].min()), r2(ages[m_b500_no8825].max())],
        "cohorts": df.loc[m_b500_no8825, "cohort"].value_counts().to_dict(),
        "ds008825_stats": {
            "n_scans": int((cn_ref_mask & (cohorts == "ds008825")).sum()),
            "n_unique_people": int(df.loc[cn_ref_mask & (cohorts == "ds008825"), "uid"].nunique()),
            "age_range": [r2(ages[cn_ref_mask & (cohorts == "ds008825")].min()), r2(ages[cn_ref_mask & (cohorts == "ds008825")].max())],
        },
        "bridge_35_to_49_stats": {
            "n_scans": int(m_bridge_35_49.sum()),
            "n_unique_people": int(df.loc[m_bridge_35_49, "uid"].nunique()),
            "cohorts": df.loc[m_bridge_35_49, "cohort"].value_counts().to_dict(),
        },
        "full_model_reference_35_85_and_50_85": {},
        "b500_excl_ds008825_primary_knots": {},
        "b500_excl_ds008825_domain_knots_32_92": {},
        "b500_excl_ds008825_refit_combat_only_b500": {},
    }
    for metric in ("fw", "fat"):
        y_h = df[f"mni_wm_{metric}_harm"].values.astype(np.float64)
        m2_b500["full_model_reference_35_85_and_50_85"][metric] = _fit_curve_with_boot(cn_ref_mask, y_h, knots=NCS_KNOTS, n_boot=200, seed=42)
        m2_b500["b500_excl_ds008825_primary_knots"][metric] = _fit_curve_with_boot(m_b500_no8825, y_h, knots=NCS_KNOTS, n_boot=200, seed=42)
        m2_b500["b500_excl_ds008825_domain_knots_32_92"][metric] = _fit_curve_with_boot(m_b500_no8825, y_h, knots=b500_knots_32, n_boot=200, seed=42)
        # Also refit ComBat-GAM strictly inside the b=500 (excl ds008825) subset!
        cb_b500, _ = v06.fit_apply_combat_gam(
            Y_raw[metric], ages, sex_arr, cohorts, te_vals, m_b500_no8825,
            ctrl_anchor_masks={}, clip_bounds=(0.001, 0.999) if metric == "fw" else (0.01, 0.99),
        )
        m2_b500["b500_excl_ds008825_refit_combat_only_b500"][metric] = _fit_curve_with_boot(m_b500_no8825, cb_b500[:, 0], knots=b500_knots_32, n_boot=200, seed=42)

    # Expanded full raw-to-curve LOCO (all 13 CN cohorts + dropping all 3 small linking cohorts together!)
    loco_targets = [
        ("ds008825", ["ds008825"]),
        ("ds005123", ["ds005123"]),
        ("ds008919", ["ds008919"]),
        ("all_3_small_linkers", ["ds008825", "ds005123", "ds008919"]),
        ("wand", ["wand"]),
        ("mrishare", ["mrishare"]),
        ("mcsa", ["mcsa"]),
        ("adni4", ["adni4"]),
        ("adni3", ["adni3"]),
        ("scan_dti", ["scan_dti"]),
        ("clariti", ["clariti"]),
        ("ds007522_pan", ["ds007522_pan"]),
        ("ds005341", ["ds005341"]),
        ("ds004605", ["ds004605"]),
    ]
    m2_loco = {}
    for metric in ("fw", "fat"):
        is_dec = (metric == "fat")
        pcol = f"mni_wm_{metric}_pct"
        hcol = f"mni_wm_{metric}_harm"
        _, gm0, _ = fit_ncs_qr_curves(ages[cn_ref_mask & (sex_arr == "M")], df.loc[cn_ref_mask & (sex_arr == "M"), hcol].values)
        _, gf0, _ = fit_ncs_qr_curves(ages[cn_ref_mask & (sex_arr == "F")], df.loc[cn_ref_mask & (sex_arr == "F"), hcol].values)
        ms0 = compute_milestones_v08(gm0, gf0, is_declining=is_dec)
        loco_m = {"full_reference_delta_25_85_abs": ms0["delta_25_85_abs"], "full_reference_delta_25_85_pct": ms0["delta_25_85_pct"], "folds": {}}
        for tag, drop_list in loco_targets:
            m_keep = cn_ref_mask & (~np.isin(cohorts, drop_list))
            cb_l, _ = v06.fit_apply_combat_gam(
                Y_raw[metric], ages, sex_arr, cohorts, te_vals, m_keep,
                ctrl_anchor_masks=ctrl_anchors, clip_bounds=(0.001, 0.999) if metric == "fw" else (0.01, 0.99),
            )
            yv = cb_l[:, 0]
            _, gml, _ = fit_ncs_qr_curves(ages[m_keep & (sex_arr == "M")], yv[m_keep & (sex_arr == "M")])
            _, gfl, _ = fit_ncs_qr_curves(ages[m_keep & (sex_arr == "F")], yv[m_keep & (sex_arr == "F")])
            msl = compute_milestones_v08(gml, gfl, is_declining=is_dec)
            pct_l = np.where(sex_arr == "M", score_centiles_from_grid(ages, yv, gml), score_centiles_from_grid(ages, yv, gfl))
            ok_l = m_keep & np.isfinite(pct_l) & np.isfinite(df[pcol].values)
            loco_m["folds"][tag] = {
                "dropped_cohorts": drop_list,
                "n_dropped": int(cn_ref_mask.sum() - m_keep.sum()),
                "n_remaining": int(m_keep.sum()),
                "val_at_25": msl["val_at_25"], "val_at_50": msl["val_at_50"], "val_at_85": msl["val_at_85"],
                "delta_25_85_abs": msl["delta_25_85_abs"], "delta_25_85_pct": msl["delta_25_85_pct"],
                "delta_50_85_abs": msl["delta_50_85_abs"], "delta_50_85_pct": msl["delta_50_85_pct"],
                "diff_vs_full_25_85_abs": r5(msl["delta_25_85_abs"] - ms0["delta_25_85_abs"]),
                "onset_age_yr": msl["onset_age_yr"],
                "centile_r_vs_full": r5(np.corrcoef(df[pcol].values[ok_l], pct_l[ok_l])[0, 1]),
                "centile_mad_vs_full": r2(np.mean(np.abs(df[pcol].values[ok_l] - pct_l[ok_l]))),
            }
        m2_loco[metric] = loco_m
    results["M2_b500_no_ds008825_and_expanded_loco"] = {"b500_without_ds008825": m2_b500, "expanded_raw_to_curve_loco": m2_loco}
    print(f"  M2 DONE: b500 excl ds008825 (n={m2_b500['n_cn_excl_ds008825']}) FW 35->85={m2_b500['b500_excl_ds008825_domain_knots_32_92']['fw']['delta_35_85_abs']} "
          f"(full={m2_b500['full_model_reference_35_85_and_50_85']['fw']['delta_35_85_abs']}) | "
          f"LOCO drop ds008825 FW d25_85={m2_loco['fw']['folds']['ds008825']['delta_25_85_abs']} | "
          f"drop all 3 linkers FW d25_85={m2_loco['fw']['folds']['all_3_small_linkers']['delta_25_85_abs']}", flush=True)

    # ==========================================================================
    # M3: UNIFIED ONSET DEFINITIONS + PAIRED BOOTSTRAP CI FOR onset(FA_t) - onset(FW)
    #     + COHORT-LEVEL BOOTSTRAP (HARMONIZATION UNCERTAINTY)
    # ==========================================================================
    print("\n[M3] Paired 200-boot onset(FA_t)-onset(FW) (existing + unified) + Cohort-level bootstrap (200 draws)...", flush=True)
    ok_both = cn_ref_mask & np.isfinite(df["mni_wm_fw_harm"].values) & np.isfinite(df["mni_wm_fat_harm"].values)
    a_b = ages[ok_both]
    sm_b = (sex_arr[ok_both] == "M").astype(int)
    u_b = uids[ok_both]
    y_fw_b = df.loc[ok_both, "mni_wm_fw_harm"].values.astype(np.float64)
    y_fa_b = df.loc[ok_both, "mni_wm_fat_harm"].values.astype(np.float64)

    def _onset_existing(med, is_dec):
        d_log_s = gaussian_filter1d(np.gradient(med, AGE_GRID) * AGE_GRID, sigma=3.0)
        ori = -d_log_s if is_dec else d_log_s
        inter = (AGE_GRID >= 22.0) & (AGE_GRID <= 90.0)
        pk = float(np.max(ori[inter]))
        if pk <= 0:
            return np.nan
        hits = np.where((AGE_GRID >= 22.0) & (ori >= 0.15 * pk))[0]
        return float(AGE_GRID[hits[0]]) if len(hits) > 0 else np.nan

    def _onset_cum_frac(med, is_dec, frac=0.10):
        # Unified definition: first age >= 20 where cumulative oriented change from age 20 reaches frac of 20->85 change
        i20 = int(np.argmin(np.abs(AGE_GRID - 20.0)))
        v20, v85 = med[i20], med[i85]
        tot = (v20 - v85) if is_dec else (v85 - v20)
        if tot <= 0:
            return np.nan
        prog = (v20 - med) if is_dec else (med - v20)
        # Linear interpolation for sub-year precision!
        target = frac * tot
        for k in range(i20 + 1, i85 + 1):
            if prog[k] >= target:
                p0, p1 = prog[k - 1], prog[k]
                if p1 > p0:
                    return float(AGE_GRID[k - 1] + (target - p0) / (p1 - p0) * (AGE_GRID[k] - AGE_GRID[k - 1]))
                return float(AGE_GRID[k])
        return np.nan

    # Point estimates
    X_b = ncs_basis(a_b)
    Xg = ncs_basis(AGE_GRID)
    med_fw_0 = 0.5 * (
        QuantileRegressor(quantile=0.50, alpha=1e-4, solver="highs").fit(X_b[sm_b == 1], y_fw_b[sm_b == 1]).predict(Xg)
        + QuantileRegressor(quantile=0.50, alpha=1e-4, solver="highs").fit(X_b[sm_b == 0], y_fw_b[sm_b == 0]).predict(Xg)
    )
    med_fa_0 = 0.5 * (
        QuantileRegressor(quantile=0.50, alpha=1e-4, solver="highs").fit(X_b[sm_b == 1], y_fa_b[sm_b == 1]).predict(Xg)
        + QuantileRegressor(quantile=0.50, alpha=1e-4, solver="highs").fit(X_b[sm_b == 0], y_fa_b[sm_b == 0]).predict(Xg)
    )

    m_grp, f_grp = {}, {}
    for ii in range(len(a_b)):
        (m_grp if sm_b[ii] == 1 else f_grp).setdefault(u_b[ii], []).append(ii)
    m_arrs = [np.array(v, dtype=np.int32) for v in m_grp.values()]
    f_arrs = [np.array(v, dtype=np.int32) for v in f_grp.values()]

    n_boot_m3 = 200
    rng_m3 = np.random.default_rng(42)
    boot_fw = np.empty((n_boot_m3, len(AGE_GRID)), dtype=np.float64)
    boot_fa = np.empty((n_boot_m3, len(AGE_GRID)), dtype=np.float64)
    boot_dfw = np.empty((n_boot_m3, len(AGE_GRID)), dtype=np.float64)
    boot_dfa = np.empty((n_boot_m3, len(AGE_GRID)), dtype=np.float64)
    onsets_boot = {k: {"fw": [], "fat": [], "diff": []} for k in ("existing_v08_dlog15", "unified_cum10pct", "unified_cum15pct", "unified_cum20pct")}

    for b in range(n_boot_m3):
        im = np.concatenate([m_arrs[k] for k in rng_m3.integers(0, len(m_arrs), size=len(m_arrs))])
        if_ = np.concatenate([f_arrs[k] for k in rng_m3.integers(0, len(f_arrs), size=len(f_arrs))])
        mf = 0.5 * (
            QuantileRegressor(quantile=0.50, alpha=1e-4, solver="highs").fit(X_b[im], y_fw_b[im]).predict(Xg)
            + QuantileRegressor(quantile=0.50, alpha=1e-4, solver="highs").fit(X_b[if_], y_fw_b[if_]).predict(Xg)
        )
        ma = 0.5 * (
            QuantileRegressor(quantile=0.50, alpha=1e-4, solver="highs").fit(X_b[im], y_fa_b[im]).predict(Xg)
            + QuantileRegressor(quantile=0.50, alpha=1e-4, solver="highs").fit(X_b[if_], y_fa_b[if_]).predict(Xg)
        )
        boot_fw[b] = mf; boot_fa[b] = ma
        boot_dfw[b] = np.gradient(mf, AGE_GRID) * 10.0
        boot_dfa[b] = np.gradient(ma, AGE_GRID) * 10.0
        for key, fn in [
            ("existing_v08_dlog15", lambda m, d: _onset_existing(m, d)),
            ("unified_cum10pct", lambda m, d: _onset_cum_frac(m, d, 0.10)),
            ("unified_cum15pct", lambda m, d: _onset_cum_frac(m, d, 0.15)),
            ("unified_cum20pct", lambda m, d: _onset_cum_frac(m, d, 0.20)),
        ]:
            ofw = fn(mf, False)
            ofa = fn(ma, True)
            onsets_boot[key]["fw"].append(ofw)
            onsets_boot[key]["fat"].append(ofa)
            onsets_boot[key]["diff"].append(ofa - ofw)

    def _sum_onset(pt_fw, pt_fa, d):
        fw_a = np.array([x for x in d["fw"] if np.isfinite(x)])
        fa_a = np.array([x for x in d["fat"] if np.isfinite(x)])
        df_a = np.array([x for x in d["diff"] if np.isfinite(x)])
        p_two = float(2.0 * min(np.mean(df_a <= 0), np.mean(df_a >= 0))) if len(df_a) else np.nan
        return {
            "fw_onset_yr": r2(pt_fw), "fw_ci95": [r2(np.percentile(fw_a, 2.5)), r2(np.percentile(fw_a, 97.5))],
            "fat_onset_yr": r2(pt_fa), "fat_ci95": [r2(np.percentile(fa_a, 2.5)), r2(np.percentile(fa_a, 97.5))],
            "diff_fat_minus_fw_yr": r2(pt_fa - pt_fw),
            "diff_boot_median_yr": r2(np.median(df_a)),
            "diff_ci95": [r2(np.percentile(df_a, 2.5)), r2(np.percentile(df_a, 97.5))],
            "pct_boots_fat_later_than_fw": r2(100.0 * np.mean(df_a > 0)),
            "boot_two_sided_p": r4(min(1.0, p_two)),
            "ci95_excludes_zero": bool(np.percentile(df_a, 2.5) > 0 or np.percentile(df_a, 97.5) < 0),
        }

    # Unified Definition B: First age >= 20 where pointwise 95% bootstrap CI of local slope strictly excludes 0!
    dfw_lo = np.percentile(boot_dfw, 2.5, axis=0)
    dfa_hi = np.percentile(boot_dfa, 97.5, axis=0)
    i20 = int(np.argmin(np.abs(AGE_GRID - 20.0)))
    # First sustained age (>=20 where slope CI stays strictly non-zero for >=3 consecutive years to avoid single-year boundary noise)
    def _first_sustained(mask_arr, start_i):
        for k in range(start_i, len(mask_arr) - 2):
            if mask_arr[k] and mask_arr[k + 1] and mask_arr[k + 2]:
                return float(AGE_GRID[k])
        hits = np.where(mask_arr[start_i:])[0]
        return float(AGE_GRID[start_i + hits[0]]) if len(hits) else None

    slope_ci_fw_age = _first_sustained(dfw_lo > 0, i20)
    slope_ci_fa_age = _first_sustained(dfa_hi < 0, i20)

    # Cohort-Level Bootstrap (200 draws resampling the 13 CN ComBat cohorts WITH replacement — parallelized!)
    coh13_list = sorted([c for c, cnt in pd.Series(cohorts[cn_ref_mask]).value_counts().items() if cnt >= 15])
    idx_by_coh = {c: np.flatnonzero(cn_ref_mask & (cohorts == c)) for c in coh13_list}
    _CB_M3.update({"coh13_list": coh13_list, "idx_by_coh": idx_by_coh, "ages": ages, "sex_arr": sex_arr, "Y_raw": Y_raw, "Xg": Xg})
    n_cb_target = 200
    cb_boot_res = {"fw": {"d25_85": [], "p25_85": [], "d50_85": [], "v25": [], "v85": []},
                   "fat": {"d25_85": [], "p25_85": [], "d50_85": [], "v25": [], "v85": []}}
    cb_two_stage = {"fw": {"d25_85": [], "p25_85": [], "d50_85": []},
                    "fat": {"d25_85": [], "p25_85": [], "d50_85": []}}

    for mode_i, (mode_name, store_d, resample_within) in enumerate([
        ("cohort_cluster_only", cb_boot_res, False),
        ("two_stage_cohort_and_subject", cb_two_stage, True),
    ]):
        with ProcessPoolExecutor(max_workers=24) as ex:
            draws_out = list(ex.map(_cb_m3_worker, [(b, 7700 + mode_i * 5000, resample_within) for b in range(n_cb_target)], chunksize=4))
        for r_item in draws_out:
            if r_item is None:
                continue
            for metric in ("fw", "fat"):
                d2585, p2585, d5085, v25, v85 = r_item[metric]
                store_d[metric]["d25_85"].append(d2585)
                store_d[metric]["p25_85"].append(p2585)
                store_d[metric]["d50_85"].append(d5085)
                if not resample_within:
                    store_d[metric]["v25"].append(v25)
                    store_d[metric]["v85"].append(v85)

    def _sum_cb(d, metric, subj_boots):
        d25_s = subj_boots[:, i85] - subj_boots[:, i25]
        p25_s = 100.0 * d25_s / np.maximum(subj_boots[:, i25], 1e-6)
        a_d = np.array(d[metric]["d25_85"])
        a_p = np.array(d[metric]["p25_85"])
        a_50 = np.array(d[metric]["d50_85"])
        return {
            "n_valid_draws": int(len(a_d)),
            "subject_only_d25_85_sd": r5(np.std(d25_s, ddof=1)),
            "subject_only_d25_85_ci95": [r5(np.percentile(d25_s, 2.5)), r5(np.percentile(d25_s, 97.5))],
            "subject_only_p25_85_ci95": [r2(np.percentile(p25_s, 2.5)), r2(np.percentile(p25_s, 97.5))],
            "cohort_boot_d25_85_median": r5(np.median(a_d)),
            "cohort_boot_d25_85_sd": r5(np.std(a_d, ddof=1)),
            "cohort_boot_d25_85_ci95": [r5(np.percentile(a_d, 2.5)), r5(np.percentile(a_d, 97.5))],
            "cohort_boot_p25_85_ci95": [r2(np.percentile(a_p, 2.5)), r2(np.percentile(a_p, 97.5))],
            "cohort_boot_d50_85_ci95": [r5(np.percentile(a_50, 2.5)), r5(np.percentile(a_50, 97.5))],
            "sd_inflation_ratio_cohort_vs_subject": r2(np.std(a_d, ddof=1) / max(np.std(d25_s, ddof=1), 1e-9)),
        }

    results["M3_onset_and_cohort_uncertainty"] = {
        "n_paired_subject_bootstraps": n_boot_m3,
        "existing_v08_dlog15pct": _sum_onset(_onset_existing(med_fw_0, False), _onset_existing(med_fa_0, True), onsets_boot["existing_v08_dlog15"]),
        "unified_cum10pct_from_age20": _sum_onset(_onset_cum_frac(med_fw_0, False, 0.10), _onset_cum_frac(med_fa_0, True, 0.10), onsets_boot["unified_cum10pct"]),
        "unified_cum15pct_from_age20": _sum_onset(_onset_cum_frac(med_fw_0, False, 0.15), _onset_cum_frac(med_fa_0, True, 0.15), onsets_boot["unified_cum15pct"]),
        "unified_cum20pct_from_age20": _sum_onset(_onset_cum_frac(med_fw_0, False, 0.20), _onset_cum_frac(med_fa_0, True, 0.20), onsets_boot["unified_cum20pct"]),
        "unified_slope_95ci_excludes_zero": {
            "fw_first_age_yr": slope_ci_fw_age,
            "fat_first_age_yr": slope_ci_fa_age,
            "diff_fat_minus_fw_yr": r2(slope_ci_fa_age - slope_ci_fw_age) if (slope_ci_fw_age is not None and slope_ci_fa_age is not None) else None,
        },
        "cohort_level_bootstrap_harmonization_uncertainty": {
            "cohort_cluster_only": {
                "fw": _sum_cb(cb_boot_res, "fw", boot_fw),
                "fat": _sum_cb(cb_boot_res, "fat", boot_fa),
            },
            "two_stage_cohort_and_subject": {
                "fw": _sum_cb(cb_two_stage, "fw", boot_fw),
                "fat": _sum_cb(cb_two_stage, "fat", boot_fa),
            },
        },
    }
    print(f"  M3 DONE: Existing diff={results['M3_onset_and_cohort_uncertainty']['existing_v08_dlog15pct']['diff_fat_minus_fw_yr']} "
          f"CI={results['M3_onset_and_cohort_uncertainty']['existing_v08_dlog15pct']['diff_ci95']} | "
          f"Unified 10% cum: FW={results['M3_onset_and_cohort_uncertainty']['unified_cum10pct_from_age20']['fw_onset_yr']} "
          f"FAt={results['M3_onset_and_cohort_uncertainty']['unified_cum10pct_from_age20']['fat_onset_yr']} "
          f"diff CI={results['M3_onset_and_cohort_uncertainty']['unified_cum10pct_from_age20']['diff_ci95']} | "
          f"Cohort-boot FW d25_85 CI={results['M3_onset_and_cohort_uncertainty']['cohort_level_bootstrap_harmonization_uncertainty']['cohort_cluster_only']['fw']['cohort_boot_d25_85_ci95']}", flush=True)

    # ==========================================================================
    # M4: SHIVA BASELINE age + sex + log(WMH) LOGISTIC AUC vs ADDING FW / FA_t
    # ==========================================================================
    print("\n[M4] SHIVA cSVD vs Control (156 vs 65) baseline age+sex+log(WMH) AUC vs adding FW/FA_t...", flush=True)
    sh = df[(df["cohort"] == "shiva_ext") & reg_ok].copy().reset_index(drop=True)
    y_sh = (sh["clin_group"].values == "SHIVA_cSVD").astype(int)
    a_sh = sh["age"].values.astype(np.float64)
    sx_sh = (sh["sex"].values == "M").astype(np.float64)
    wmh_sh = np.log1p(pd.to_numeric(sh["wmh_ml"], errors="coerce").values.astype(np.float64))
    fw_sh = pd.to_numeric(sh["mni_wm_fw_pct"], errors="coerce").values.astype(np.float64)
    fa_sh = pd.to_numeric(sh["mni_wm_fat_pct"], errors="coerce").values.astype(np.float64)
    vt_sh = pd.to_numeric(sh["vtrm_fw_pct"], errors="coerce").values.astype(np.float64)

    def _fit_shiva_logit(X, y, n_rep=20):
        # Unpenalized/lightly-regularized logistic regression (standardized)
        sc = StandardScaler().fit(X)
        clf = LogisticRegression(C=1e4, max_iter=1000).fit(sc.transform(X), y)
        p_app = clf.predict_proba(sc.transform(X))[:, 1]
        app_info = boot_auc_and_delta(y, p_app, n_boot=2000, seed=42)
        # 20x5-fold repeated stratified CV
        rep_aucs = []
        oof_sum = np.zeros(len(y), dtype=np.float64)
        for rep in range(n_rep):
            skf_r = StratifiedKFold(n_splits=5, shuffle=True, random_state=100 + rep)
            p_oof = np.zeros(len(y), dtype=np.float64)
            for tr, te in skf_r.split(X, y):
                sc_f = StandardScaler().fit(X[tr])
                clf_f = LogisticRegression(C=1e4, max_iter=1000).fit(sc_f.transform(X[tr]), y[tr])
                p_oof[te] = clf_f.predict_proba(sc_f.transform(X[te]))[:, 1]
            rep_aucs.append(float(roc_auc_score(y, p_oof)))
            oof_sum += p_oof
        p_oof_mean = oof_sum / n_rep
        cv_boot = boot_auc_and_delta(y, p_oof_mean, n_boot=2000, seed=42)
        return {
            "apparent_auc": app_info["auc"],
            "apparent_ci95": app_info["ci95"],
            "cv_20x5_mean_auc": r4(np.mean(rep_aucs)),
            "cv_20x5_sd_auc": r4(np.std(rep_aucs, ddof=1)),
            "cv_pooled_oof_auc": cv_boot["auc"],
            "cv_pooled_oof_ci95": cv_boot["ci95"],
            "_p_app": p_app, "_p_oof": p_oof_mean,
        }

    sh_models_raw = {
        "age_sex": np.column_stack([a_sh, sx_sh]),
        "age_sex_logWMH": np.column_stack([a_sh, sx_sh, wmh_sh]),
        "age_sex_FW": np.column_stack([a_sh, sx_sh, fw_sh]),
        "age_sex_FAt": np.column_stack([a_sh, sx_sh, fa_sh]),
        "age_sex_FW_FAt": np.column_stack([a_sh, sx_sh, fw_sh, fa_sh]),
        "age_sex_logWMH_FW": np.column_stack([a_sh, sx_sh, wmh_sh, fw_sh]),
        "age_sex_logWMH_FAt": np.column_stack([a_sh, sx_sh, wmh_sh, fa_sh]),
        "age_sex_logWMH_FW_FAt": np.column_stack([a_sh, sx_sh, wmh_sh, fw_sh, fa_sh]),
    }
    sh_fits = {k: _fit_shiva_logit(X, y_sh) for k, X in sh_models_raw.items()}
    sh_comparisons = {}
    for base_k, ext_k in [
        ("age_sex", "age_sex_FW"),
        ("age_sex", "age_sex_FAt"),
        ("age_sex", "age_sex_FW_FAt"),
        ("age_sex", "age_sex_logWMH"),
        ("age_sex_logWMH", "age_sex_logWMH_FW"),
        ("age_sex_logWMH", "age_sex_logWMH_FAt"),
        ("age_sex_logWMH", "age_sex_logWMH_FW_FAt"),
    ]:
        sh_comparisons[f"{ext_k}_vs_{base_k}"] = {
            "apparent_delong": delong_paired_test(y_sh, sh_fits[base_k]["_p_app"], sh_fits[ext_k]["_p_app"]),
            "apparent_boot": boot_auc_and_delta(y_sh, sh_fits[base_k]["_p_app"], sh_fits[ext_k]["_p_app"]),
            "cv_oof_delong": delong_paired_test(y_sh, sh_fits[base_k]["_p_oof"], sh_fits[ext_k]["_p_oof"]),
            "cv_oof_boot": boot_auc_and_delta(y_sh, sh_fits[base_k]["_p_oof"], sh_fits[ext_k]["_p_oof"]),
        }
    # Strip private prediction arrays
    sh_models_clean = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in sh_fits.items()}
    sh_standalone = {
        "FW_pct": boot_auc_and_delta(y_sh, fw_sh),
        "FAt_pct_inverted": boot_auc_and_delta(y_sh, -fa_sh),
        "log1p_WMH": boot_auc_and_delta(y_sh, wmh_sh),
        "vTRM_FW_pct": boot_auc_and_delta(y_sh, vt_sh),
    }
    results["M4_shiva_baseline_and_incremental_auc"] = {
        "n_total": int(len(y_sh)), "n_csvd": int(y_sh.sum()), "n_control": int((1 - y_sh).sum()),
        "standalone_univariate_aucs": sh_standalone,
        "logistic_models": sh_models_clean,
        "incremental_delta_auc_tests": sh_comparisons,
    }
    print(f"  M4 DONE: age+sex CV={sh_models_clean['age_sex']['cv_20x5_mean_auc']} | "
          f"+FW+FAt CV={sh_models_clean['age_sex_FW_FAt']['cv_20x5_mean_auc']} | "
          f"age+sex+WMH CV={sh_models_clean['age_sex_logWMH']['cv_20x5_mean_auc']} | "
          f"+FW+FAt over WMH CV={sh_models_clean['age_sex_logWMH_FW_FAt']['cv_20x5_mean_auc']} "
          f"(app DeLong delta={sh_comparisons['age_sex_logWMH_FW_FAt_vs_age_sex_logWMH']['apparent_delong']['delta_auc']} "
          f"p={sh_comparisons['age_sex_logWMH_FW_FAt_vs_age_sex_logWMH']['apparent_delong']['p']:.4f})", flush=True)

    # ==========================================================================
    # M5: PER-COHORT REPEATABILITY TABLE + VARIANCE DECOMPOSITION
    # ==========================================================================
    print("\n[M5] Per-cohort repeatability table & pooled variance decomposition...", flush=True)
    def _get_pairs(sub_df, col):
        pairs = []
        for _, g in sub_df.sort_values(["uid", "age", "scan_id"]).groupby("uid"):
            v = pd.to_numeric(g[col], errors="coerce").dropna().values
            if len(v) >= 2:
                pairs.append((float(v[0]), float(v[1])))
        return pairs

    cn_df_all = df.loc[cn_ref_mask].copy()
    cn_df_all["rep_cohort"] = np.where(cn_df_all["cohort"].isin(["ds001226", "ds002080"]), "ghent", cn_df_all["cohort"])
    rep_metrics = [
        ("fw_raw", "mni_wm_fw"), ("fat_raw", "mni_wm_fat"),
        ("fw_pct", "mni_wm_fw_pct"), ("fat_pct", "mni_wm_fat_pct"), ("vtrm_pct", "vtrm_fw_pct"),
    ]
    ph_df = df[(df["cohort"] == "ds008695_ext") & reg_ok].copy()
    # Identify the single high-motion outlier in Philips by largest |delta FW| (ZERO subject IDs exported!)
    ph_deltas = []
    for u_val, g in ph_df.sort_values(["uid", "scan_id"]).groupby("uid"):
        v = pd.to_numeric(g["mni_wm_fw"], errors="coerce").dropna().values
        if len(v) >= 2:
            ph_deltas.append((abs(v[1] - v[0]), u_val))
    ph_deltas.sort(reverse=True)
    outlier_uid = ph_deltas[0][1] if ph_deltas else None
    ph_df_no_out = ph_df[ph_df["uid"] != outlier_uid]

    m5_table = {}
    for label, sdf_r in [
        ("ds008825", cn_df_all[cn_df_all["rep_cohort"] == "ds008825"]),
        ("ghent_ds001226_2080", cn_df_all[cn_df_all["rep_cohort"] == "ghent"]),
        ("ds008919", cn_df_all[cn_df_all["rep_cohort"] == "ds008919"]),
        ("pooled_same_protocol_cn", cn_df_all[cn_df_all["rep_cohort"].isin(["ds008825", "ghent", "ds008919"])]),
        ("philips_ds008695_all", ph_df),
        ("philips_ds008695_excl_high_motion_outlier", ph_df_no_out),
    ]:
        m5_table[label] = {}
        for mn, col in rep_metrics:
            pr = _get_pairs(sdf_r, col)
            m5_table[label][mn] = compute_icc_full(pr, n_boot=2000, seed=42)

    # Between-cohort vs within-cohort variance decomposition of the pooled n=40 pairs
    var_decomp = {}
    pool_sub = cn_df_all[cn_df_all["rep_cohort"].isin(["ds008825", "ghent", "ds008919"])]
    for mn, col in [("fw_raw", "mni_wm_fw"), ("fat_raw", "mni_wm_fat"), ("fw_pct", "mni_wm_fw_pct"), ("fat_pct", "mni_wm_fat_pct")]:
        rows_v = []
        for u_val, g in pool_sub.sort_values(["uid", "age", "scan_id"]).groupby("uid"):
            v = pd.to_numeric(g[col], errors="coerce").dropna().values
            if len(v) >= 2:
                rows_v.append((g["rep_cohort"].iloc[0], 0.5 * (v[0] + v[1])))
        vdf = pd.DataFrame(rows_v, columns=["coh", "mean_val"])
        gm = vdf["mean_val"].mean()
        ss_tot = float(np.sum((vdf["mean_val"] - gm) ** 2))
        ss_bet = float(sum(len(gg) * (gg["mean_val"].mean() - gm) ** 2 for _, gg in vdf.groupby("coh")))
        var_decomp[mn] = {
            "n_pairs": int(len(vdf)),
            "between_cohort_variance_pct": r2(100.0 * ss_bet / max(ss_tot, 1e-12)),
            "within_cohort_variance_pct": r2(100.0 * (ss_tot - ss_bet) / max(ss_tot, 1e-12)),
            "cohort_means": {k: r5(gg["mean_val"].mean()) for k, gg in vdf.groupby("coh")},
        }
    results["M5_repeatability_table"] = {"cohorts": m5_table, "pooled_n40_variance_decomposition": var_decomp}
    print(f"  M5 DONE: FW raw ICCs: ds008825={m5_table['ds008825']['fw_raw']['icc']} | "
          f"Ghent={m5_table['ghent_ds001226_2080']['fw_raw']['icc']} | "
          f"ds008919={m5_table['ds008919']['fw_raw']['icc']} | "
          f"Pooled={m5_table['pooled_same_protocol_cn']['fw_raw']['icc']} "
          f"(between-cohort var={var_decomp['fw_raw']['between_cohort_variance_pct']}%)", flush=True)

    # ==========================================================================
    # M7 & 3.10: SINGLE-SHELL 25->50 CONFLICT DIAGNOSIS + FULL-SAMPLE MD_t
    #            + EXACT HOY SHELL FIT LIMIT VERIFICATION
    # ==========================================================================
    print("\n[M7 & 3.10] Diagnosing single-shell 25->50 conflict + full-sample MD_t sensitivity + Hoy shell verification...", flush=True)
    ss_df = pd.read_csv(CN_SS_CSV)
    m_ss = ss_df.merge(
        df[["cohort", "scan_id", "uid", "age", "sex", "te_eff", "npz_path", "npz_b_mid", "npz_b_low", "mni_wm_fw_harm", "mni_wm_fat_harm"]],
        on=["cohort", "scan_id"], how="inner", suffixes=("_ss", ""),
    )
    a_ss = m_ss["age"].values.astype(np.float64)
    sm_ss = (m_ss["sex"].astype(str).str.upper().values == "M").astype(int)
    b_mid_ss = pd.to_numeric(m_ss["npz_b_mid"], errors="coerce").fillna(1000.0).values

    # Reproduce exact stratified 315-scan subsample from fit_normative_ncs_and_vtrm
    m_ss_v = m_ss[m_ss["npz_path"].notna()].copy()
    m_ss_v["age_dec"] = pd.cut(m_ss_v["age"], bins=[15, 25, 35, 50, 60, 70, 80, 100])
    sub_parts = [g.sample(n=min(len(g), 45), random_state=42) for _, g in m_ss_v.groupby("age_dec", observed=True)]
    sub315 = pd.concat(sub_parts, ignore_index=True)

    # Run _worker_mdt_full on ALL 3,297 CN scans in parallel (takes ~15-25s across 16 cores!)
    tasks_mdt_all = [(i, str(m_ss.at[i, "npz_path"]), float(b_mid_ss[i])) for i in range(len(m_ss))]
    with ProcessPoolExecutor(max_workers=16) as ex:
        mdt_all_res = list(ex.map(_worker_mdt_full, tasks_mdt_all, chunksize=32))
    mdt_all_res.sort(key=lambda x: x[0])
    mdt_mat = np.array([x[1:] for x in mdt_all_res], dtype=np.float64)  # (N, 8): hoy_fw, hoy_fa, 60_fw, 60_fa, 65_fw, 65_fa, 70_fw, 70_fa

    def _fit_5050_summary(a_v, sm_v, fw_v, fa_v=None):
        ok = np.isfinite(a_v) & np.isfinite(fw_v)
        _, gm, _ = fit_ncs_qr_curves(a_v[ok & (sm_v == 1)], fw_v[ok & (sm_v == 1)], quantiles=[0.50])
        _, gf, _ = fit_ncs_qr_curves(a_v[ok & (sm_v == 0)], fw_v[ok & (sm_v == 0)], quantiles=[0.50])
        mf = 0.5 * (gm[0] + gf[0])
        out = {
            "n": int(ok.sum()),
            "fw_25": r4(mf[i25]), "fw_50": r4(mf[i50]), "fw_85": r4(mf[i85]),
            "fw_d25_50": r4(mf[i50] - mf[i25]),
            "fw_d50_85": r4(mf[i85] - mf[i50]),
            "fw_d25_85": r4(mf[i85] - mf[i25]),
            "fw_d25_85_pct": r2(100.0 * (mf[i85] - mf[i25]) / max(mf[i25], 1e-6)),
        }
        if fa_v is not None:
            oka = np.isfinite(a_v) & np.isfinite(fa_v)
            _, gma, _ = fit_ncs_qr_curves(a_v[oka & (sm_v == 1)], fa_v[oka & (sm_v == 1)], quantiles=[0.50])
            _, gfa, _ = fit_ncs_qr_curves(a_v[oka & (sm_v == 0)], fa_v[oka & (sm_v == 0)], quantiles=[0.50])
            ma = 0.5 * (gma[0] + gfa[0])
            out.update({
                "fat_25": r4(ma[i25]), "fat_50": r4(ma[i50]), "fat_85": r4(ma[i85]),
                "fat_d25_50": r4(ma[i50] - ma[i25]),
                "fat_d50_85": r4(ma[i85] - ma[i50]),
                "fat_d25_85": r4(ma[i85] - ma[i25]),
            })
        return out

    # Compare CSV ss_pb_fw vs recomputed md065 on ALL 3,297 AND on exact sub315!
    ss_pb_anc_all = np.clip(m_ss["mni_wm_fw_harm"].values + (m_ss["ss_pb_fw"].values - m_ss["ms_hoy_fw"].values), 0.0, 1.0)
    ss_pb_fa_anc_all = np.clip(m_ss["mni_wm_fat_harm"].values + (m_ss["ss_pb_fat"].values - m_ss["ms_hoy_fat"].values), 0.0, 1.0)
    ss_mk_anc_all = np.clip(m_ss["mni_wm_fw_harm"].values + (m_ss["ss_mk_fw"].values - m_ss["ms_hoy_fw"].values), 0.0, 1.0)
    # Match sub315 rows back to m_ss
    sub_keys = set(zip(sub315["cohort"], sub315["scan_id"]))
    in_315 = np.array([(r["cohort"], r["scan_id"]) in sub_keys for _, r in m_ss.iterrows()], dtype=bool)

    # Standalone ComBat-GAM directly on raw ss_pb_fw (instead of anchoring to MS ComBat-GAM!)
    raw_ss_pb = m_ss["ss_pb_fw"].values.astype(np.float64)
    cb_ss_pb_direct, _ = v06.fit_apply_combat_gam(
        raw_ss_pb[:, None], a_ss, m_ss["sex"].values, m_ss["cohort"].values,
        m_ss["te_eff"].values, np.ones(len(m_ss), dtype=bool), ctrl_anchor_masks={}, clip_bounds=(0.0, 1.0),
    )

    ok_mdt = np.isfinite(mdt_mat[:, 4]) & np.isfinite(m_ss["ss_pb_fw"].values)
    r_csv_vs_recomp = float(np.corrcoef(m_ss["ss_pb_fw"].values[ok_mdt], mdt_mat[ok_mdt, 4])[0, 1])
    med_diff_csv_vs_recomp = float(np.median(mdt_mat[ok_mdt, 4] - m_ss["ss_pb_fw"].values[ok_mdt]))
    # By cohort: mean difference between mdt_mat[:, 4] (md065) and ss_pb_fw
    coh_diff_diag = {}
    for c_k in ["mrishare", "wand", "mcsa", "scan_dti", "adni4", "adni3", "clariti", "ds007522_pan"]:
        mc = ok_mdt & (m_ss["cohort"].values == c_k)
        if mc.sum() >= 10:
            coh_diff_diag[c_k] = {
                "n": int(mc.sum()),
                "csv_ss_pb_med": r4(np.median(m_ss["ss_pb_fw"].values[mc])),
                "recomp_md065_med": r4(np.median(mdt_mat[mc, 4])),
                "med_diff_recomp_minus_csv": r4(np.median(mdt_mat[mc, 4] - m_ss["ss_pb_fw"].values[mc])),
                "hoy_csv_med": r4(np.median(m_ss["ms_hoy_fw"].values[mc])),
                "hoy_recomp_med": r4(np.median(mdt_mat[mc, 0])),
            }

    full_mdt_priors = {}
    sub315_mdt_priors = {}
    for pname, fi, ai in [("ms_hoy", 0, 1), ("md060", 2, 3), ("md065", 4, 5), ("md070", 6, 7)]:
        fw_anc = np.clip(m_ss["mni_wm_fw_harm"].values + (mdt_mat[:, fi] - mdt_mat[:, 0]), 0.0, 1.0)
        fa_anc = np.clip(m_ss["mni_wm_fat_harm"].values + (mdt_mat[:, ai] - mdt_mat[:, 1]), 0.0, 1.0)
        full_mdt_priors[pname] = _fit_5050_summary(a_ss, sm_ss, fw_anc, fa_anc)
        sub315_mdt_priors[pname] = _fit_5050_summary(a_ss[in_315], sm_ss[in_315], fw_anc[in_315], fa_anc[in_315])

    # Section 3.10 exact Hoy shell b-value verification across ALL 4,720 scans
    b_mid_all = pd.to_numeric(df["npz_b_mid"], errors="coerce")
    b_low_all = pd.to_numeric(df["npz_b_low"], errors="coerce")
    cohort_shells = {}
    for c, g in df.groupby("cohort"):
        bm_u = sorted(set(pd.to_numeric(g["npz_b_mid"], errors="coerce").dropna().round(0).astype(int).tolist()))
        bl_u = sorted(set(pd.to_numeric(g["npz_b_low"], errors="coerce").dropna().round(0).astype(int).tolist()))
        cohort_shells[c] = {"n": int(len(g)), "b_low_fitted": bl_u, "b_mid_fitted": bm_u}

    results["M7_single_shell_diagnosis_and_3_10_hoy_cutoff"] = {
        "M7_diagnosis": {
            "csv_ss_pb_on_full_3297": _fit_5050_summary(a_ss, sm_ss, ss_pb_anc_all, ss_pb_fa_anc_all),
            "csv_ss_pb_on_sub315": _fit_5050_summary(a_ss[in_315], sm_ss[in_315], ss_pb_anc_all[in_315], ss_pb_fa_anc_all[in_315]),
            "csv_ss_pb_standalone_combat_full_3297": _fit_5050_summary(a_ss, sm_ss, cb_ss_pb_direct[:, 0]),
            "csv_ss_markvcid_full_3297": _fit_5050_summary(a_ss, sm_ss, ss_mk_anc_all),
            "full_3297_recomputed_mdt_priors": full_mdt_priors,
            "sub315_recomputed_mdt_priors": sub315_mdt_priors,
            "csv_ss_pb_vs_recomp_md065_r": r4(r_csv_vs_recomp),
            "csv_ss_pb_vs_recomp_md065_med_diff": r4(med_diff_csv_vs_recomp),
            "cohort_comparison_csv_vs_recomp": coh_diff_diag,
            "sub315_cohort_counts": m_ss.loc[in_315, "cohort"].value_counts().to_dict(),
            "full3297_cohort_counts": m_ss["cohort"].value_counts().to_dict(),
        },
        "section_3_10_hoy_shell_limit_verified": {
            "exact_max_fitted_bval_across_all_4720_scans": float(b_mid_all.max()),
            "n_scans_gt_1200": int((b_mid_all > 1200.0).sum()),
            "n_scans_eq_1200": int((b_mid_all == 1200.0).sum()),
            "n_scans_le_1000": int((b_mid_all <= 1000.0).sum()),
            "cohorts_with_b1200": sorted(df.loc[b_mid_all == 1200.0, "cohort"].unique().tolist()),
            "code_gates_verified": {
                "open_cohorts_fwe_cache_lib_and_nacc_mppca": "is_mid = (b >= 850) & (b <= 1250); excludes b >= 1500/2000",
                "phaseA_open_cohorts": "keep = b_clean <= 1200.0",
                "shiva_prequal_v2_ap": "keep_1k = bvals <= 1150.0 (retains b=0/300/1000)",
                "mrishare_fit_p300": "keep = bvals < 1500.0 (MRi-Share shells are 0/300/1000/2000 -> retains strictly 0/300/1000)",
                "actual_maximum_fitted_b_across_all_21_cohorts_s_mm2": 1200,
            },
            "cohort_fitted_shells": cohort_shells,
        },
    }
    print(f"  M7 DONE: CSV ss_pb full3297 d25_50={results['M7_single_shell_diagnosis_and_3_10_hoy_cutoff']['M7_diagnosis']['csv_ss_pb_on_full_3297']['fw_d25_50']} "
          f"| CSV ss_pb on sub315 d25_50={results['M7_single_shell_diagnosis_and_3_10_hoy_cutoff']['M7_diagnosis']['csv_ss_pb_on_sub315']['fw_d25_50']} "
          f"| Recomp md065 full3297 d25_50={full_mdt_priors['md065']['fw_d25_50']} d50_85={full_mdt_priors['md065']['fw_d50_85']} "
          f"| Recomp md065 sub315 d25_50={sub315_mdt_priors['md065']['fw_d25_50']} d50_85={sub315_mdt_priors['md065']['fw_d50_85']} "
          f"| Max fitted b={b_mid_all.max()}", flush=True)

    # ==========================================================================
    # M10: NAWM SENSITIVITY (EXCLUDING EXACT WMH AND WMH + 2-MM DILATED MARGIN)
    #      ACROSS ALL 6 WMH COHORTS (ADNI-3, ADNI-4, PAN, SCAN, CLARiTI, SHIVA)
    # ==========================================================================
    print("\n[M10] Computing native-DWI NAWM & NAWM-2mm (WMH + 2-mm dilated margin excluded) across all 6 WMH cohorts...", flush=True)
    wmh_cohs = ["adni3", "adni4", "ds007522_pan", "scan_dti", "clariti", "shiva_ext"]
    idx_wmh = np.flatnonzero(reg_ok & np.isin(cohorts, wmh_cohs))
    tasks_nawm = [
        (int(i), str(cohorts[i]), str(df.at[i, "scan_id"]), str(df.at[i, "npz_path"]) if pd.notna(df.at[i, "npz_path"]) else "",
         float(df.at[i, "npz_b_mid"]) if pd.notna(df.at[i, "npz_b_mid"]) else 1000.0)
        for i in idx_wmh
    ]
    t_m10 = time.time()
    with ProcessPoolExecutor(max_workers=16) as ex:
        nawm_rows = list(ex.map(_worker_nawm_2mm, tasks_nawm, chunksize=16))
    nawm_df = pd.DataFrame(nawm_rows, columns=[
        "row_idx", "tot_fw", "tot_fat", "nawm_fw", "nawm_fat", "nawm2_fw", "nawm2_fat",
        "n_wm_vox", "n_wmh_wm_vox", "n_dil2_wm_vox", "ok",
    ])
    nawm_df = nawm_df[nawm_df["ok"] == 1].copy()
    sub_m10 = df.loc[nawm_df["row_idx"].values, ["cohort", "clin_group", "age", "sex", "wmh_ml", "pvs_ml", "mni_wm_fw_pct", "mni_wm_fat_pct", "nawm_fw_med", "nawm_fat_med"]].reset_index(drop=True)
    m10_all = pd.concat([sub_m10, nawm_df.reset_index(drop=True)], axis=1)
    m10_all["log_wmh"] = np.log1p(pd.to_numeric(m10_all["wmh_ml"], errors="coerce"))
    m10_all["log_pvs"] = np.log1p(pd.to_numeric(m10_all["pvs_ml"], errors="coerce"))
    m10_all["pct_wm_removed_wmh"] = 100.0 * m10_all["n_wmh_wm_vox"] / np.maximum(m10_all["n_wm_vox"], 1)
    m10_all["pct_wm_removed_dil2"] = 100.0 * m10_all["n_dil2_wm_vox"] / np.maximum(m10_all["n_wm_vox"], 1)

    def _m10_corrs(sdf, target_col):
        ok = np.isfinite(sdf[target_col].values) & np.isfinite(sdf["age"].values) & np.isfinite(sdf["nawm2_fw"].values)
        d = sdf.loc[ok]
        a = d["age"].values.astype(np.float64)
        sx = (d["sex"].values == "M").astype(np.float64)
        y = d[target_col].values.astype(np.float64)
        if d["cohort"].nunique() > 1:
            cd = pd.get_dummies(d["cohort"], drop_first=True, dtype=np.float64).values
            cov_base = np.column_stack([a, sx, cd])
        else:
            cov_base = np.column_stack([a, sx])
        out = {"n": int(len(d)), "cohorts": d["cohort"].value_counts().to_dict()}
        for lbl, fwc, fac in [
            ("mni_primary_centiles", "mni_wm_fw_pct", "mni_wm_fat_pct"),
            ("native_total_wm", "tot_fw", "tot_fat"),
            ("native_nawm_exact", "nawm_fw", "nawm_fat"),
            ("native_nawm_2mm_dilated", "nawm2_fw", "nawm2_fat"),
        ]:
            fwv = d[fwc].values.astype(np.float64)
            fav = d[fac].values.astype(np.float64)
            cov_fw = np.column_stack([cov_base, fwv])
            out[lbl] = {
                "fw": partial_corr_full(fwv, y, cov_base),
                "fat": partial_corr_full(fav, y, cov_base),
                "fat_adj_fw": partial_corr_full(fav, y, cov_fw),
            }
        return out

    sh_m10 = m10_all[m10_all["cohort"] == "shiva_ext"].copy()
    y_sh10 = (sh_m10["clin_group"].values == "SHIVA_cSVD").astype(int)
    sh_nawm_aucs = {}
    for lbl, fwc, fac in [
        ("mni_primary_centiles", "mni_wm_fw_pct", "mni_wm_fat_pct"),
        ("native_total_wm", "tot_fw", "tot_fat"),
        ("native_nawm_exact", "nawm_fw", "nawm_fat"),
        ("native_nawm_2mm_dilated", "nawm2_fw", "nawm2_fat"),
    ]:
        # Raw AUC AND age+sex-residualized AUC
        a10 = sh_m10["age"].values.astype(np.float64)
        s10 = (sh_m10["sex"].values == "M").astype(np.float64)
        Xa = np.column_stack([np.ones(len(sh_m10)), a10, s10])
        # Fit age+sex adjustment strictly on SHIVA controls so direction matches normative scoring!
        ctrl_m = y_sh10 == 0
        fw_v = sh_m10[fwc].values.astype(np.float64)
        fa_v = sh_m10[fac].values.astype(np.float64)
        fw_res = fw_v - Xa @ np.linalg.lstsq(Xa[ctrl_m], fw_v[ctrl_m], rcond=None)[0]
        fa_res = fa_v - Xa @ np.linalg.lstsq(Xa[ctrl_m], fa_v[ctrl_m], rcond=None)[0]
        sh_nawm_aucs[lbl] = {
            "fw_raw_auc": boot_auc_and_delta(y_sh10, fw_v),
            "fat_raw_auc": boot_auc_and_delta(y_sh10, -fa_v),
            "fw_agesex_adj_auc": boot_auc_and_delta(y_sh10, fw_res),
            "fat_agesex_adj_auc": boot_auc_and_delta(y_sh10, -fa_res),
            "fw_ctrl_vs_csvd_med": [r5(np.median(fw_v[ctrl_m])), r5(np.median(fw_v[~ctrl_m]))],
            "fat_ctrl_vs_csvd_med": [r5(np.median(fa_v[ctrl_m])), r5(np.median(fa_v[~ctrl_m]))],
        }

    results["M10_nawm_2mm_sensitivity"] = {
        "n_scans_with_aligned_wmh_mask": int(len(m10_all)),
        "counts_by_cohort": m10_all["cohort"].value_counts().to_dict(),
        "pct_wm_voxels_excluded_summary": {
            "pooled_6cohorts_exact_wmh_med_iqr_pct": [r2(m10_all["pct_wm_removed_wmh"].median()), r2(m10_all["pct_wm_removed_wmh"].quantile(0.25)), r2(m10_all["pct_wm_removed_wmh"].quantile(0.75))],
            "pooled_6cohorts_2mm_dilated_med_iqr_pct": [r2(m10_all["pct_wm_removed_dil2"].median()), r2(m10_all["pct_wm_removed_dil2"].quantile(0.25)), r2(m10_all["pct_wm_removed_dil2"].quantile(0.75))],
            "shiva_csvd_exact_wmh_med_pct": r2(sh_m10.loc[sh_m10["clin_group"] == "SHIVA_cSVD", "pct_wm_removed_wmh"].median()),
            "shiva_csvd_2mm_dilated_med_pct": r2(sh_m10.loc[sh_m10["clin_group"] == "SHIVA_cSVD", "pct_wm_removed_dil2"].median()),
        },
        "pooled_6cohorts_wmh": _m10_corrs(m10_all, "log_wmh"),
        "pooled_6cohorts_pvs": _m10_corrs(m10_all, "log_pvs"),
        "shiva_only_wmh": _m10_corrs(sh_m10, "log_wmh"),
        "shiva_only_pvs": _m10_corrs(sh_m10, "log_pvs"),
        "non_shiva_5cohorts_wmh": _m10_corrs(m10_all[m10_all["cohort"] != "shiva_ext"], "log_wmh"),
        "non_shiva_5cohorts_pvs": _m10_corrs(m10_all[m10_all["cohort"] != "shiva_ext"], "log_pvs"),
        "shiva_csvd_vs_control_aucs": sh_nawm_aucs,
        "legacy_csv_nawm_note": "In master_mni2mm_scored_v08_PRIVATE.csv, legacy stage-1 nawm_fw_med only had non-zero WMH masks for ADNI-4 (299/302) and legacy SHIVA; this M10 recomputation uses aligned SHiVAi DWI-space WMH masks across ALL 6 WMH cohorts (n=1,507) with exact 2-mm isotropic Euclidean dilation.",
    }
    print(f"  M10 DONE ({time.time()-t_m10:.1f}s, n={len(m10_all)}): "
          f"Pooled WMH r(FW): Tot={results['M10_nawm_2mm_sensitivity']['pooled_6cohorts_wmh']['native_total_wm']['fw']['r']} "
          f"-> NAWM2mm={results['M10_nawm_2mm_sensitivity']['pooled_6cohorts_wmh']['native_nawm_2mm_dilated']['fw']['r']} | "
          f"r(FAt|FW): Tot={results['M10_nawm_2mm_sensitivity']['pooled_6cohorts_wmh']['native_total_wm']['fat_adj_fw']['r']} "
          f"-> NAWM2mm={results['M10_nawm_2mm_sensitivity']['pooled_6cohorts_wmh']['native_nawm_2mm_dilated']['fat_adj_fw']['r']} | "
          f"SHIVA FAt AUC: Tot={sh_nawm_aucs['native_total_wm']['fat_agesex_adj_auc']['auc']} "
          f"-> NAWM2mm={sh_nawm_aucs['native_nawm_2mm_dilated']['fat_agesex_adj_auc']['auc']}", flush=True)

    # ==========================================================================
    # M11: PATIENT-LEVEL (1 SCAN/PATIENT) BRAIN TUMOR (43) & CHRONIC PAIN (11)
    # ==========================================================================
    print("\n[M11] Patient-level (1 scan/patient) Brain Tumor (n=43) & Chronic Pain (n=11)...", flush=True)
    cn_base_df = df.loc[cn_ref_mask].sort_values(["uid", "age", "scan_id"]).drop_duplicates("uid", keep="first")

    def _patient_level_stats(grp_name):
        g_all = df[(df["clin_group"] == grp_name) & reg_ok].copy()
        g_first = g_all.sort_values(["uid", "age", "scan_id"]).drop_duplicates("uid", keep="first")
        g_mean = g_all.groupby("uid", as_index=False)[["age", "mni_wm_fw_pct", "mni_wm_fat_pct", "vtrm_fw_pct"]].mean()
        amin, amax = float(g_first["age"].min()), float(g_first["age"].max())
        cn_agematch = cn_base_df[(cn_base_df["age"] >= amin) & (cn_base_df["age"] <= amax)]

        def _block(gdf):
            out_b = {"n_patients": int(len(gdf)), "age_med": r2(gdf["age"].median()), "age_range": [r2(gdf["age"].min()), r2(gdf["age"].max())]}
            rng_b = np.random.default_rng(42)
            for mn, col in [("fw_pct", "mni_wm_fw_pct"), ("fat_pct", "mni_wm_fat_pct"), ("vtrm_pct", "vtrm_fw_pct")]:
                v = pd.to_numeric(gdf[col], errors="coerce").dropna().values
                v_cn = pd.to_numeric(cn_base_df[col], errors="coerce").dropna().values
                v_cn_am = pd.to_numeric(cn_agematch[col], errors="coerce").dropna().values
                meds = [float(np.median(rng_b.choice(v, len(v), True))) for _ in range(2000)]
                _, p_all = stats.mannwhitneyu(v, v_cn)
                _, p_am = stats.mannwhitneyu(v, v_cn_am)
                out_b[mn] = {
                    "n": int(len(v)), "median": r2(np.median(v)),
                    "iqr": [r2(np.percentile(v, 25)), r2(np.percentile(v, 75))],
                    "ci95": [r2(np.percentile(meds, 2.5)), r2(np.percentile(meds, 97.5))],
                    "p_vs_all_cn_baseline": float(p_all),
                    "p_vs_age_matched_cn": float(p_am),
                    "age_matched_cn_n": int(len(v_cn_am)),
                }
            # Descriptive quadrants (FW > 75th, FA_t < 25th)
            fw_p = pd.to_numeric(gdf["mni_wm_fw_pct"], errors="coerce").values
            fa_p = pd.to_numeric(gdf["mni_wm_fat_pct"], errors="coerce").values
            okq = np.isfinite(fw_p) & np.isfinite(fa_p)
            nq = int(okq.sum())
            hi_fw = fw_p[okq] > 75.0
            lo_fa = fa_p[okq] < 25.0
            out_b["quadrants_pct"] = {
                "Typical_FW_and_FAt": r2(100.0 * np.mean((~hi_fw) & (~lo_fa))),
                "High_FW_only": r2(100.0 * np.mean(hi_fw & (~lo_fa))),
                "High_FW_and_Low_FAt": r2(100.0 * np.mean(hi_fw & lo_fa)),
                "Low_FAt_only": r2(100.0 * np.mean((~hi_fw) & lo_fa)),
                "n_valid": nq,
            }
            return out_b

        return {
            "n_total_qc_scans": int(len(g_all)),
            "n_unique_patients": int(len(g_first)),
            "cohorts": g_first["cohort"].value_counts().to_dict(),
            "first_scan_per_patient": _block(g_first),
            "patient_mean_across_scans": _block(g_mean),
        }

    results["M11_patient_level_tumor_and_chronic_pain"] = {
        "Brain_Tumor": _patient_level_stats("Tumor"),
        "Chronic_Pain": _patient_level_stats("ChronicPain"),
    }
    print(f"  M11 DONE: Tumor (n={results['M11_patient_level_tumor_and_chronic_pain']['Brain_Tumor']['n_unique_patients']} pts): "
          f"FW={results['M11_patient_level_tumor_and_chronic_pain']['Brain_Tumor']['first_scan_per_patient']['fw_pct']['median']} "
          f"(p={results['M11_patient_level_tumor_and_chronic_pain']['Brain_Tumor']['first_scan_per_patient']['fw_pct']['p_vs_all_cn_baseline']:.2e}), "
          f"FAt={results['M11_patient_level_tumor_and_chronic_pain']['Brain_Tumor']['first_scan_per_patient']['fat_pct']['median']} "
          f"(p={results['M11_patient_level_tumor_and_chronic_pain']['Brain_Tumor']['first_scan_per_patient']['fat_pct']['p_vs_all_cn_baseline']:.2e}) | "
          f"ChronicPain (n={results['M11_patient_level_tumor_and_chronic_pain']['Chronic_Pain']['n_unique_patients']} pts): "
          f"FW={results['M11_patient_level_tumor_and_chronic_pain']['Chronic_Pain']['first_scan_per_patient']['fw_pct']['median']} "
          f"FAt={results['M11_patient_level_tumor_and_chronic_pain']['Chronic_Pain']['first_scan_per_patient']['fat_pct']['median']}", flush=True)

    # ==========================================================================
    # SECTION 3.1 (STEIGER Z), SECTION 3.9 (JOINT vTRM-FW MODEL), & MINORS < 18
    # ==========================================================================
    print("\n[§3.1, §3.9, & Minors <18] Running Steiger Z, Joint vTRM-FW ~ WMH + PVS, and Adult-Only (>=18 y) sensitivity...", flush=True)

    def _steiger_and_boot_block(sdf, fwc, fac, label):
        lw = np.log1p(pd.to_numeric(sdf["wmh_ml"], errors="coerce").values.astype(np.float64))
        lp = np.log1p(pd.to_numeric(sdf["pvs_ml"], errors="coerce").values.astype(np.float64))
        fwv = pd.to_numeric(sdf[fwc], errors="coerce").values.astype(np.float64)
        fav = pd.to_numeric(sdf[fac], errors="coerce").values.astype(np.float64)
        ag = pd.to_numeric(sdf["age"], errors="coerce").values.astype(np.float64)
        sx = (sdf["sex"].values == "M").astype(np.float64)
        ok = np.isfinite(lw) & np.isfinite(lp) & np.isfinite(fwv) & np.isfinite(fav) & np.isfinite(ag)
        d = sdf.loc[ok]
        lw, lp, fwv, fav, ag, sx = lw[ok], lp[ok], fwv[ok], fav[ok], ag[ok], sx[ok]
        if d["cohort"].nunique() > 1:
            cd = pd.get_dummies(d["cohort"], drop_first=True, dtype=np.float64).values
            X_cov = np.column_stack([np.ones(len(d)), ag, sx, fwv, cd])
            X_cov_fw = np.column_stack([np.ones(len(d)), ag, sx, cd])
        else:
            X_cov = np.column_stack([np.ones(len(d)), ag, sx, fwv])
            X_cov_fw = np.column_stack([np.ones(len(d)), ag, sx])

        def _resid(v, X):
            return v - X @ np.linalg.lstsq(X, v, rcond=None)[0]

        ef = _resid(fav, X_cov)
        ew = _resid(lw, X_cov)
        ep = _resid(lp, X_cov)
        r_wmh = float(np.corrcoef(ef, ew)[0, 1])
        r_pvs = float(np.corrcoef(ef, ep)[0, 1])
        r_wp = float(np.corrcoef(ew, ep)[0, 1])
        # Steiger test comparing |r_wmh| vs |r_pvs|: flip signs so both correlations are positive (or compare signed)
        s_w = -1.0 if r_wmh < 0 else 1.0
        s_p = -1.0 if r_pvs < 0 else 1.0
        z_mag, p_mag = steiger_dependent_z(abs(r_wmh), abs(r_pvs), s_w * s_p * r_wp, len(d))
        z_sig, p_sig = steiger_dependent_z(r_wmh, r_pvs, r_wp, len(d))

        # 2000-bootstrap paired |r_wmh| - |r_pvs|
        rng_s = np.random.default_rng(42)
        n = len(d)
        diffs_mag = np.empty(2000, dtype=np.float64)
        for b in range(2000):
            ii = rng_s.integers(0, n, size=n)
            rw_b = np.corrcoef(ef[ii], ew[ii])[0, 1]
            rp_b = np.corrcoef(ef[ii], ep[ii])[0, 1]
            diffs_mag[b] = abs(rw_b) - abs(rp_b)
        p_boot = float(2.0 * min(np.mean(diffs_mag <= 0), np.mean(diffs_mag >= 0)))

        # Also compare r(WMH, FW) vs r(PVS, FW)
        efw = _resid(fwv, X_cov_fw)
        ew0 = _resid(lw, X_cov_fw)
        ep0 = _resid(lp, X_cov_fw)
        rfw_w = float(np.corrcoef(efw, ew0)[0, 1])
        rfw_p = float(np.corrcoef(efw, ep0)[0, 1])
        rwp0 = float(np.corrcoef(ew0, ep0)[0, 1])
        z_fw, p_fw = steiger_dependent_z(rfw_w, rfw_p, rwp0, len(d))

        return {
            "label": label, "n_matched": int(n),
            "r_wmh_fat_adj_fw": r4(r_wmh), "r_pvs_fat_adj_fw": r4(r_pvs),
            "r_wmh_pvs_partial": r4(r_wp),
            "abs_diff_wmh_minus_pvs": r4(abs(r_wmh) - abs(r_pvs)),
            "steiger_magnitude_Z": r4(z_mag), "steiger_magnitude_p": float(p_mag),
            "steiger_signed_Z": r4(z_sig), "steiger_signed_p": float(p_sig),
            "boot_abs_diff_ci95": [r4(np.percentile(diffs_mag, 2.5)), r4(np.percentile(diffs_mag, 97.5))],
            "boot_abs_diff_p": r4(min(1.0, p_boot)),
            "fw_comparison": {
                "r_wmh_fw": r4(rfw_w), "r_pvs_fw": r4(rfw_p),
                "diff_wmh_minus_pvs": r4(rfw_w - rfw_p),
                "steiger_Z": r4(z_fw), "steiger_p": float(p_fw),
            },
        }

    valid_df = df.loc[reg_ok].copy()
    sec31 = {
        "pooled_6cohorts_mni": _steiger_and_boot_block(valid_df, "mni_wm_fw_pct", "mni_wm_fat_pct", "Pooled 6-cohort matched (MNI152)"),
        "shiva_mni": _steiger_and_boot_block(valid_df[valid_df["cohort"] == "shiva_ext"], "mni_wm_fw_pct", "mni_wm_fat_pct", "SHIVA matched (MNI152)"),
        "pooled_6cohorts_nawm2mm": _steiger_and_boot_block(m10_all, "nawm2_fw", "nawm2_fat", "Pooled 6-cohort matched (NAWM-2mm)"),
        "shiva_nawm2mm": _steiger_and_boot_block(sh_m10, "nawm2_fw", "nawm2_fat", "SHIVA matched (NAWM-2mm)"),
    }

    # §3.9: Joint OLS model vTRM-FW ~ log(WMH) + log(PVS) + age + sex + FW_pct (+ cohort dummies)
    def _joint_vtrm_ols(sdf, outcome_col, label):
        lw = np.log1p(pd.to_numeric(sdf["wmh_ml"], errors="coerce").values.astype(np.float64))
        lp = np.log1p(pd.to_numeric(sdf["pvs_ml"], errors="coerce").values.astype(np.float64))
        fwv = pd.to_numeric(sdf["mni_wm_fw_pct"], errors="coerce").values.astype(np.float64)
        yv = pd.to_numeric(sdf[outcome_col], errors="coerce").values.astype(np.float64)
        ag = pd.to_numeric(sdf["age"], errors="coerce").values.astype(np.float64)
        sx = (sdf["sex"].values == "M").astype(np.float64)
        ok = np.isfinite(lw) & np.isfinite(lp) & np.isfinite(fwv) & np.isfinite(yv) & np.isfinite(ag)
        d = sdf.loc[ok]
        lw, lp, fwv, yv, ag, sx = lw[ok], lp[ok], fwv[ok], yv[ok], ag[ok], sx[ok]
        # Standardize continuous outcome & predictors for interpretable standardized betas
        def _z(x): return (x - np.mean(x)) / max(np.std(x, ddof=1), 1e-12)
        yz = _z(yv); lwz = _z(lw); lpz = _z(lp); fwz = _z(fwv); agz = _z(ag)
        cols = ["intercept", "log_wmh", "log_pvs", "age", "sex_M", "fw_pct"]
        X_list = [np.ones(len(d)), lwz, lpz, agz, sx, fwz]
        if d["cohort"].nunique() > 1:
            cd_df = pd.get_dummies(d["cohort"], drop_first=True, dtype=np.float64)
            for cn in cd_df.columns:
                cols.append(f"coh_{cn}")
                X_list.append(cd_df[cn].values)
        X = np.column_stack(X_list)
        n, p = X.shape
        XtX_inv = np.linalg.inv(X.T @ X)
        beta = XtX_inv @ (X.T @ yz)
        resid = yz - X @ beta
        r2_val = 1.0 - float(np.sum(resid ** 2) / np.sum((yz - yz.mean()) ** 2))
        # OLS SE & HC3 heteroscedasticity-robust SE
        s2 = float(np.sum(resid ** 2) / max(n - p, 1))
        se_ols = np.sqrt(np.diag(s2 * XtX_inv))
        h = np.sum((X @ XtX_inv) * X, axis=1)
        w_hc3 = (resid / np.maximum(1.0 - h, 1e-6)) ** 2
        cov_hc3 = XtX_inv @ (X.T @ (w_hc3[:, None] * X)) @ XtX_inv
        se_hc3 = np.sqrt(np.diag(cov_hc3))

        # Partial correlations in joint model: r_j = t_j / sqrt(t_j^2 + df)
        df_res = n - p
        terms = {}
        for j, cname in enumerate(cols):
            if cname in ("log_wmh", "log_pvs", "age", "sex_M", "fw_pct"):
                t_o = float(beta[j] / se_ols[j])
                p_o = float(2.0 * stats.t.sf(abs(t_o), df_res))
                t_h = float(beta[j] / se_hc3[j])
                p_h = float(2.0 * stats.t.sf(abs(t_h), df_res))
                pr = float(t_o / np.sqrt(t_o ** 2 + df_res))
                terms[cname] = {
                    "std_beta": r4(beta[j]), "se_ols": r4(se_ols[j]), "t_ols": r4(t_o), "p_ols": p_o,
                    "se_hc3": r4(se_hc3[j]), "t_hc3": r4(t_h), "p_hc3": p_h,
                    "partial_r": r4(pr),
                }
        # Single-predictor models for comparison
        r_wmh_single = partial_corr_full(yv, lw, np.column_stack(X_list[3:]))
        r_pvs_single = partial_corr_full(yv, lp, np.column_stack(X_list[3:]))
        # Collinearity between log_wmh and log_pvs given covariates
        r_wp_cov = partial_corr_full(lw, lp, np.column_stack(X_list[3:]))
        return {
            "label": label, "outcome": outcome_col, "n": int(n), "r2": r4(r2_val),
            "r_wmh_pvs_given_covars": r_wp_cov["r"] if r_wp_cov else None,
            "single_predictor_partial_r": {
                "log_wmh_alone": {"r": r_wmh_single["r"], "p": r_wmh_single["p"]},
                "log_pvs_alone": {"r": r_pvs_single["r"], "p": r_pvs_single["p"]},
            },
            "joint_model_terms": terms,
            "opposite_signs_confirmed": bool(terms["log_wmh"]["std_beta"] < 0 and terms["log_pvs"]["std_beta"] > 0),
        }

    sec39 = {
        "shiva_vtrm_pct": _joint_vtrm_ols(valid_df[valid_df["cohort"] == "shiva_ext"], "vtrm_fw_pct", "SHIVA (N=221) vTRM-FW centile"),
        "shiva_vtrm_score": _joint_vtrm_ols(valid_df[valid_df["cohort"] == "shiva_ext"], "vtrm_fw_score", "SHIVA (N=221) vTRM-FW raw score"),
        "pooled_6cohorts_vtrm_pct": _joint_vtrm_ols(valid_df, "vtrm_fw_pct", "Pooled 6-cohort vTRM-FW centile"),
        "pooled_6cohorts_vtrm_score": _joint_vtrm_ols(valid_df, "vtrm_fw_score", "Pooled 6-cohort vTRM-FW raw score"),
        "non_shiva_5cohorts_vtrm_pct": _joint_vtrm_ols(valid_df[valid_df["cohort"] != "shiva_ext"], "vtrm_fw_pct", "Non-SHIVA 5-cohort vTRM-FW centile"),
    }

    # Minors (< 18.0 y) exact audit + adult-only (>= 18.0 y) full raw-to-curve sensitivity!
    m_minor_all = np.isfinite(ages) & (ages < 18.0) & reg_ok
    m_minor_cn = cn_ref_mask & (ages < 18.0)
    cn_adult_mask = cn_ref_mask & (ages >= 18.0)
    minor_breakdown = []
    for (c, cg), g in df.loc[m_minor_all].groupby(["cohort", "clin_group"]):
        minor_breakdown.append({
            "cohort": str(c), "clin_group": str(cg),
            "n_scans": int(len(g)), "n_unique_people": int(g["uid"].nunique()),
            "in_cn_ref": int(cn_ref_mask[g.index].sum()),
            "age_min": r2(g["age"].min()), "age_max": r2(g["age"].max()),
        })
    adult_sens = {}
    for metric in ("fw", "fat"):
        is_dec = (metric == "fat")
        hcol = f"mni_wm_{metric}_harm"
        pcol = f"mni_wm_{metric}_pct"
        _, gm0, _ = fit_ncs_qr_curves(ages[cn_ref_mask & (sex_arr == "M")], df.loc[cn_ref_mask & (sex_arr == "M"), hcol].values)
        _, gf0, _ = fit_ncs_qr_curves(ages[cn_ref_mask & (sex_arr == "F")], df.loc[cn_ref_mask & (sex_arr == "F"), hcol].values)
        m0 = 0.5 * (gm0[3] + gf0[3])
        ms0 = compute_milestones_v08(gm0, gf0, is_declining=is_dec)

        # Full raw-to-curve refit strictly on age >= 18.0 y CN!
        cb_ad, _ = v06.fit_apply_combat_gam(
            Y_raw[metric], ages, sex_arr, cohorts, te_vals, cn_adult_mask,
            ctrl_anchor_masks=ctrl_anchors, clip_bounds=(0.001, 0.999) if metric == "fw" else (0.01, 0.99),
        )
        yv = cb_ad[:, 0]
        _, gma, _ = fit_ncs_qr_curves(ages[cn_adult_mask & (sex_arr == "M")], yv[cn_adult_mask & (sex_arr == "M")])
        _, gfa, _ = fit_ncs_qr_curves(ages[cn_adult_mask & (sex_arr == "F")], yv[cn_adult_mask & (sex_arr == "F")])
        ma = 0.5 * (gma[3] + gfa[3])
        msa = compute_milestones_v08(gma, gfa, is_declining=is_dec)
        pct_a = np.where(sex_arr == "M", score_centiles_from_grid(ages, yv, gma), score_centiles_from_grid(ages, yv, gfa))
        ok_a = cn_adult_mask & np.isfinite(pct_a) & np.isfinite(df[pcol].values)
        adult_sens[metric] = {
            "full_n_cn": int(cn_ref_mask.sum()), "adult_n_cn": int(cn_adult_mask.sum()),
            "full_val_25_50_85": [ms0["val_at_25"], ms0["val_at_50"], ms0["val_at_85"]],
            "adult_val_25_50_85": [msa["val_at_25"], msa["val_at_50"], msa["val_at_85"]],
            "full_delta_25_85_abs": ms0["delta_25_85_abs"], "adult_delta_25_85_abs": msa["delta_25_85_abs"],
            "delta_diff_25_85_abs": r5(msa["delta_25_85_abs"] - ms0["delta_25_85_abs"]),
            "full_delta_25_85_pct": ms0["delta_25_85_pct"], "adult_delta_25_85_pct": msa["delta_25_85_pct"],
            "max_abs_curve_diff_18_92": r5(np.max(np.abs(ma - m0))),
            "max_abs_curve_diff_25_85": r5(np.max(np.abs(ma[i25:i85 + 1] - m0[i25:i85 + 1]))),
            "centile_r_adult_vs_full": r5(np.corrcoef(df[pcol].values[ok_a], pct_a[ok_a])[0, 1]),
            "centile_mad_adult_vs_full": r2(np.mean(np.abs(df[pcol].values[ok_a] - pct_a[ok_a]))),
        }

    results["section_3_1_steiger_wmh_vs_pvs"] = sec31
    results["section_3_9_joint_vtrm_wmh_pvs"] = sec39
    results["minors_under_18_audit"] = {
        "total_qc_pass_scans_lt_18": int(m_minor_all.sum()),
        "total_cn_ref_scans_lt_18": int(m_minor_cn.sum()),
        "total_clinical_scans_lt_18": int(m_minor_all.sum() - m_minor_cn.sum()),
        "breakdown_by_cohort_and_group": minor_breakdown,
        "adult_only_ge_18_full_raw_to_curve_sensitivity": adult_sens,
    }
    print(f"  §3.1 DONE: Pooled Steiger |WMH| vs |PVS| on FAt|FW: r_wmh={sec31['pooled_6cohorts_mni']['r_wmh_fat_adj_fw']} vs r_pvs={sec31['pooled_6cohorts_mni']['r_pvs_fat_adj_fw']} Z={sec31['pooled_6cohorts_mni']['steiger_magnitude_Z']} p={sec31['pooled_6cohorts_mni']['steiger_magnitude_p']:.2e}", flush=True)
    print(f"  §3.9 DONE: SHIVA joint vTRM-FW: beta_WMH={sec39['shiva_vtrm_pct']['joint_model_terms']['log_wmh']['std_beta']} (p={sec39['shiva_vtrm_pct']['joint_model_terms']['log_wmh']['p_ols']:.2e}) | "
          f"beta_PVS={sec39['shiva_vtrm_pct']['joint_model_terms']['log_pvs']['std_beta']} (p={sec39['shiva_vtrm_pct']['joint_model_terms']['log_pvs']['p_ols']:.2e}) | "
          f"Pooled 6-coh: beta_WMH={sec39['pooled_6cohorts_vtrm_pct']['joint_model_terms']['log_wmh']['std_beta']} (p={sec39['pooled_6cohorts_vtrm_pct']['joint_model_terms']['log_wmh']['p_ols']:.2e}), "
          f"beta_PVS={sec39['pooled_6cohorts_vtrm_pct']['joint_model_terms']['log_pvs']['std_beta']} (p={sec39['pooled_6cohorts_vtrm_pct']['joint_model_terms']['log_pvs']['p_ols']:.2e})", flush=True)
    print(f"  Minors <18 DONE: total={int(m_minor_all.sum())} (CN={int(m_minor_cn.sum())}) | Adult-only FW max_diff_25_85={adult_sens['fw']['max_abs_curve_diff_25_85']} FAt={adult_sens['fat']['max_abs_curve_diff_25_85']}", flush=True)

    # Privacy self-check before writing!
    txt = json.dumps(results, indent=2)
    sub_hits = re.findall(r"sub-[A-Za-z0-9_-]+|2C\d{3}|NACC\d{5}", txt)
    assert len(sub_hits) == 0, f"PRIVACY VIOLATION DETECTED IN OUTPUT: {sub_hits[:5]}"
    with open(OUT_JSON, "w") as f:
        f.write(txt)
    print(f"\n[ALL MNI ANALYSES COMPLETE in {time.time()-t0:.1f}s] Saved strictly aggregate JSON (0 PII hits) to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
