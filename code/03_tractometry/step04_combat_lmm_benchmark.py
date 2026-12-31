#!/usr/bin/env python3
"""
Step 3c (Phase 3): Nonlinear ComBat-GAM (fitted strictly on CN) + Chandio 2024
4-Method Benchmark (OLS, LMM, ComBat-GAM->OLS, ComBat-GAM->LMM) + Cumulative
Protocol QQ-Plots + Export gamlss_input_table.csv for R gamlss benchmark.

Also saves ComBat-GAM harmonized 72 x 6 x 100 node tensor (for L and R tracts
harmonized strictly separately before computing along-tract AI_s in Step 4!).
"""
import os
import json
import time
import warnings
import numpy as np
import pandas as pd
import h5py
from scipy import stats
from sklearn.preprocessing import SplineTransformer
from sklearn.model_selection import StratifiedKFold
import statsmodels.api as sm
from statsmodels.regression.mixed_linear_model import MixedLM

warnings.filterwarnings("ignore")

BASE = os.environ.get("FWBC_DATA_DIR", "./workspace")
OUT = f"{BASE}/tractometry/analysis_v3"


def make_model_protocol_id(df):
    return df["protocol_id"].astype(str).replace({
        "adni3_Siemens_Skyra_500_1000": "adni_Siemens_Skyra_500_1000",
        "adni4_Siemens_Skyra_500_1000": "adni_Siemens_Skyra_500_1000",
    })


def fit_apply_combat_gam(Y_tr, B_tr, batch_tr, Y_all, B_all, batch_all, ridge=1.0):
    """
    Vectorized Empirical-Bayes ComBat-GAM (Johnson et al. 2007; Pomponio et al. 2020):
      Y_tr: (N_tr, F) CN reference data (F = 100 nodes of one tract+metric)
      B_tr: (N_tr, P) biological design matrix (age B-spline + sex, NO intercept)
      batch_tr: (N_tr,) integer protocol indices in 0..K-1
      Y_all, B_all, batch_all: full dataset; batch_all == -1 for unseen protocols (left unshifted)
    Returns Y_harm_all (N_all, F) and dict of EB parameters.
    """
    N_tr, F = Y_tr.shape
    N_all = Y_all.shape[0]
    batches = np.unique(batch_tr[batch_tr >= 0])
    K = len(batches)
    b2i = {b: i for i, b in enumerate(batches)}

    # Impute occasional NaN in Y_tr with column median for matrix algebra
    col_med = np.nanmedian(Y_tr, axis=0)
    col_med = np.where(np.isfinite(col_med), col_med, 0.0)
    Y = np.where(np.isfinite(Y_tr), Y_tr, col_med[None, :]).astype(np.float64)

    # Batch indicator matrix D (N_tr, K)
    D = np.zeros((N_tr, K), dtype=np.float64)
    n_k = np.zeros(K, dtype=np.float64)
    for j, b in enumerate(batches):
        m = (batch_tr == b)
        D[m, j] = 1.0
        n_k[j] = m.sum()

    X = np.hstack([D, B_tr])  # (N_tr, K + P)
    # Ridge only on B_tr (not batch indicators)
    pen = np.zeros((X.shape[1], X.shape[1]), dtype=np.float64)
    pen[K:, K:] = ridge * np.eye(B_tr.shape[1])
    B_hat = np.linalg.solve(X.T @ X + pen, X.T @ Y)  # (K+P, F)

    alpha_k = B_hat[:K]       # (K, F)
    beta_bio = B_hat[K:]      # (P, F)
    grand_mean = (n_k[:, None] * alpha_k).sum(axis=0) / n_k.sum()  # (F,)

    resid = Y - X @ B_hat
    var_pooled = np.maximum(np.mean(resid ** 2, axis=0), 1e-10)
    sd_pooled = np.sqrt(var_pooled)

    stand_mean_tr = grand_mean[None, :] + B_tr @ beta_bio
    Z = (Y - stand_mean_tr) / sd_pooled[None, :]  # standardized residuals

    # Batch-wise naive location (gamma_hat) & scale (delta_hat)
    gamma_hat = np.zeros((K, F))
    delta_hat = np.ones((K, F))
    for j, b in enumerate(batches):
        m = (batch_tr == b)
        if m.sum() >= 2:
            gamma_hat[j] = np.mean(Z[m], axis=0)
            delta_hat[j] = np.maximum(np.var(Z[m], axis=0, ddof=1), 1e-4)

    # Empirical-Bayes hyperpriors across features F (parametric)
    gamma_bar = np.mean(gamma_hat, axis=1)           # (K,)
    t2 = np.maximum(np.var(gamma_hat, axis=1, ddof=1), 1e-4)
    m_d = np.mean(delta_hat, axis=1)
    s2_d = np.maximum(np.var(delta_hat, axis=1, ddof=1), 1e-4)
    a_prior = (2.0 * s2_d + m_d ** 2) / s2_d
    b_prior = (m_d * s2_d + m_d ** 3) / s2_d

    # Iterative EB posterior (gamma_star, delta_star)
    gamma_star = gamma_hat.copy()
    delta_star = delta_hat.copy()
    for j in range(K):
        if n_k[j] < 3:
            gamma_star[j] = 0.0
            delta_star[j] = 1.0
            continue
        m = (batch_tr == batches[j])
        Zj = Z[m]
        g_old = gamma_hat[j].copy()
        d_old = delta_hat[j].copy()
        for _ in range(30):
            g_new = (n_k[j] * t2[j] * gamma_hat[j] + d_old * gamma_bar[j]) / (n_k[j] * t2[j] + d_old)
            sum2 = np.sum((Zj - g_new[None, :]) ** 2, axis=0)
            d_new = (0.5 * sum2 + b_prior[j]) / (0.5 * n_k[j] + a_prior[j] - 1.0)
            d_new = np.clip(d_new, 0.1, 10.0)
            if max(np.max(np.abs(g_new - g_old)), np.max(np.abs(d_new - d_old))) < 1e-5:
                g_old, d_old = g_new, d_new
                break
            g_old, d_old = g_new, d_new
        gamma_star[j] = g_old
        delta_star[j] = d_old

    # Apply out-of-sample to all rows (preserving exact NaN positions)
    nan_mask = ~np.isfinite(Y_all)
    stand_mean_all = grand_mean[None, :] + B_all @ beta_bio
    Y_out = Y_all.astype(np.float64).copy()
    for j, b in enumerate(batches):
        m = (batch_all == b)
        if np.any(m):
            Z_sub = (Y_out[m] - stand_mean_all[m]) / sd_pooled[None, :]
            Z_adj = (Z_sub - gamma_star[j][None, :]) / np.sqrt(delta_star[j][None, :])
            Y_out[m] = stand_mean_all[m] + Z_adj * sd_pooled[None, :]
    Y_out[nan_mask] = np.nan
    return Y_out


def ols_pval_beta(y, x_interest, X_cov):
    ok = np.isfinite(y) & np.isfinite(x_interest) & np.all(np.isfinite(X_cov), axis=1)
    if ok.sum() < 25:
        return np.nan, np.nan
    yv = y[ok]; xi = x_interest[ok]; Xc = X_cov[ok]
    if np.std(yv) < 1e-10 or np.std(xi) < 1e-10:
        return np.nan, np.nan
    ys = (yv - yv.mean()) / yv.std()
    xis = (xi - xi.mean()) / xi.std()
    X = np.column_stack([np.ones(len(ys)), xis, Xc])
    beta, _, _, _ = np.linalg.lstsq(X, ys, rcond=None)
    resid = ys - X @ beta
    dof = len(ys) - X.shape[1]
    if dof <= 5:
        return np.nan, np.nan
    s2 = np.dot(resid, resid) / dof
    cov = s2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(max(cov[1, 1], 1e-16))
    tval = beta[1] / se
    pval = 2.0 * stats.t.sf(abs(tval), dof)
    return float(beta[1]), float(max(pval, 1e-300))


def lmm_pval_beta(y, x_interest, X_cov, groups):
    """Fast random-intercept LMM via statsmodels MixedLM (REML) with OLS fallback if singular."""
    ok = np.isfinite(y) & np.isfinite(x_interest) & np.all(np.isfinite(X_cov), axis=1) & (groups >= 0)
    if ok.sum() < 25 or len(np.unique(groups[ok])) < 2:
        return ols_pval_beta(y, x_interest, X_cov)
    yv = y[ok]; xi = x_interest[ok]; Xc = X_cov[ok]; gr = groups[ok]
    if np.std(yv) < 1e-10 or np.std(xi) < 1e-10:
        return np.nan, np.nan
    ys = (yv - yv.mean()) / yv.std()
    xis = (xi - xi.mean()) / xi.std()
    X = np.column_stack([np.ones(len(ys)), xis, Xc])
    try:
        md = MixedLM(ys, X, groups=gr)
        res = md.fit(reml=True, method="lbfgs", disp=False, maxiter=80)
        b = float(res.fe_params[1])
        se = float(res.bse_fe[1])
        if not np.isfinite(se) or se <= 1e-12:
            return ols_pval_beta(y, x_interest, X_cov)
        tval = b / se
        pval = 2.0 * stats.norm.sf(abs(tval))
        return b, float(max(pval, 1e-300))
    except Exception:
        return ols_pval_beta(y, x_interest, X_cov)


def main():
    t0 = time.time()
    print("[1/5] Loading data...", flush=True)
    df = pd.read_csv(f"{OUT}/master_phenotypes_v2_4211_enriched.csv", low_memory=False)
    df = df.sort_values("h5_row_idx").reset_index(drop=True)
    df["model_protocol_id"] = make_model_protocol_id(df)
    N = len(df)

    with h5py.File(f"{OUT}/tractometry_v2_4211.h5", "r") as hf:
        tract_names = [t.decode() if isinstance(t, bytes) else str(t) for t in hf["tract_names"][:]]
        metric_names = [m.decode() if isinstance(m, bytes) else str(m) for m in hf["metric_names"][:]]
        WMEAN = hf["wmean"][:]

    cn_base = (
        (df["is_cn"] == 1.0) &
        (df["is_baseline_scan"] == 1) &
        (df["qc_pass_all"] == 1) &
        df["age"].notna() & (df["age"] >= 18.0) & (df["age"] <= 96.0) &
        df["sex_num"].notna() &
        (df["age_is_binned"].fillna(0) == 0)
    )
    p_counts = df.loc[cn_base, "model_protocol_id"].value_counts()
    train_protocols = sorted(p_counts[p_counts >= 10].index.tolist())
    p2i = {p: i for i, p in enumerate(train_protocols)}
    ref_mask = (cn_base & df["model_protocol_id"].isin(train_protocols)).values
    df["in_hbr_train_cn"] = ref_mask.astype(int)
    pi_all = np.array([p2i.get(p, -1) for p in df["model_protocol_id"]], dtype=np.int32)

    age = df["age"].values.astype(np.float64)
    age_safe = np.where(np.isfinite(age), np.clip(age, 15.0, 96.0), 50.0)
    sex = np.where(np.isfinite(df["sex_num"].values), df["sex_num"].values, 0.5).astype(np.float64)
    # Biological smooth design matrix (centered, no intercept)
    knots = np.array([[18.0], [26.0], [42.0], [60.0], [74.0], [95.5]])
    sp = SplineTransformer(knots=knots, degree=3, include_bias=False, extrapolation="linear")
    B_age = sp.fit_transform(age_safe[:, None])
    B_all = np.column_stack([B_age, sex])
    B_mean = B_all[ref_mask].mean(axis=0)
    B_all = B_all - B_mean[None, :]

    # ------------------------------------------------------------------
    # Export gamlss_input_table.csv (for exact R gamlss benchmark 03b)
    # ------------------------------------------------------------------
    print("[2/5] Exporting gamlss_input_table.csv for R gamlss SHASHo benchmark...", flush=True)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_arr = np.full(N, -1, dtype=int)
    idx_ref = np.where(ref_mask)[0]
    for fk, (_, va) in enumerate(skf.split(np.zeros(len(idx_ref)), pi_all[ref_mask])):
        fold_arr[idx_ref[va]] = fk
    gdf = df[["h5_row_idx", "cohort", "scan_id", "in_hbr_train_cn", "model_protocol_id", "age", "sex_num"]].copy()
    gdf["fold"] = fold_arr
    for col in ["wm_fw_p95", "wm_fw_mean", "wm_fat_p05", "wm_fat_mean", "wm_md_dti_w95_05",
                "tract_global_fw_wmean", "tract_global_fat_wmean", "tract_fw_p95", "tract_fat_p05"]:
        gdf[f"scalar__{col}"] = df[col].values
    tmean = np.nanmean(WMEAN[:, :, :, 5:95], axis=3)
    for ti, tname in enumerate(tract_names):
        gdf[f"fw__{tname}"] = tmean[:, ti, 0]
        gdf[f"fat__{tname}"] = tmean[:, ti, 1]
    gdf.to_csv(f"{OUT}/gamlss_input_table.csv", index=False)

    # ------------------------------------------------------------------
    # 3. Bundle-wise, hemisphere-separate ComBat-GAM on all 72 x 6 x 100
    # ------------------------------------------------------------------
    print("[3/5] Running bundle-wise ComBat-GAM (72 tracts x 6 metrics x 100 nodes)...", flush=True)
    WMEAN_CB = np.empty_like(WMEAN, dtype=np.float32)
    for ti in range(72):
        for mi in range(6):
            Y_all = WMEAN[:, ti, mi, :]
            Y_tr = Y_all[ref_mask]
            Y_h = fit_apply_combat_gam(Y_tr, B_all[ref_mask], pi_all[ref_mask], Y_all, B_all, pi_all, ridge=2.0)
            WMEAN_CB[:, ti, mi, :] = Y_h.astype(np.float32)
    with h5py.File(f"{OUT}/combat_gam_wmean_4211.h5", "w") as hf:
        dt_str = h5py.string_dtype(encoding="utf-8")
        hf.create_dataset("tract_names", data=np.array(tract_names, dtype=object), dtype=dt_str)
        hf.create_dataset("metric_names", data=np.array(metric_names, dtype=object), dtype=dt_str)
        hf.create_dataset("wmean_combat", data=WMEAN_CB, compression="gzip", compression_opts=1, chunks=(64, 72, 6, 100))
    print(f"  Saved combat_gam_wmean_4211.h5 ({time.time()-t0:.1f}s)", flush=True)

    # Also harmonize tract-means and compute 55-75y overlapping protocol density stats
    tmean_cb = np.nanmean(WMEAN_CB[:, :, :, 5:95], axis=3)
    ov_mask = ref_mask & (age >= 55.0) & (age <= 75.0)
    ov_df = df.loc[ov_mask, ["model_protocol_id", "age", "sex"]].copy()
    ov_df["fw_raw"] = np.nanmean(tmean[ov_mask, :, 0], axis=1)
    ov_df["fw_combat"] = np.nanmean(tmean_cb[ov_mask, :, 0], axis=1)
    ov_df["fat_raw"] = np.nanmean(tmean[ov_mask, :, 1], axis=1)
    ov_df["fat_combat"] = np.nanmean(tmean_cb[ov_mask, :, 1], axis=1)
    ov_df["fadti_raw"] = np.nanmean(tmean[ov_mask, :, 5], axis=1)
    ov_df["fadti_combat"] = np.nanmean(tmean_cb[ov_mask, :, 5], axis=1)
    # Only keep protocols with >= 10 subjects in 55-75y
    vc_ov = ov_df["model_protocol_id"].value_counts()
    ov_df = ov_df[ov_df["model_protocol_id"].isin(vc_ov[vc_ov >= 10].index)]
    ov_df.to_csv(f"{OUT}/overlap_55_75_protocol_density.csv", index=False)
    print(f"  55-75y overlap protocols: {ov_df['model_protocol_id'].value_counts().to_dict()}", flush=True)

    # ------------------------------------------------------------------
    # 4. Chandio 2024 4-Method Benchmark (72 tract-means x 4 metrics)
    #    Contrasts: (a) CN Aging (age), (b) Dementia vs CN, (c) MCI vs CN
    # ------------------------------------------------------------------
    print("[4/5] Running 4-method benchmark (OLS, LMM, ComBat->OLS, ComBat->LMM)...", flush=True)
    # Standardize covariates
    age_z = (age_safe - 50.0) / 20.0
    age2_z = age_z ** 2
    mot = df["mean_abs_rms_mm"].values.astype(np.float64)
    mot_fill = np.where(np.isfinite(mot), mot, np.nanmedian(mot))
    mot_z = (mot_fill - np.mean(mot_fill)) / (np.std(mot_fill) + 1e-8)

    bench_rows = []
    # (a) CN Aging
    sel_cn = ref_mask
    # (b) AD/Dementia vs CN (within overlapping ADNI+MCSA protocols that have >= 1 Dementia and >= 1 CN)
    dem_prots = set(df.loc[(df["dx_category"] == "Dementia") & (df["qc_pass_all"] == 1), "model_protocol_id"]) & set(train_protocols)
    sel_dem = (df["qc_pass_all"] == 1) & (df["is_baseline_scan"] == 1) & df["model_protocol_id"].isin(dem_prots) & df["dx_category"].isin(["CN", "Dementia"])
    sel_dem = sel_dem.values
    # (c) MCI vs CN (within overlapping protocols)
    mci_prots = set(df.loc[(df["dx_category"] == "MCI") & (df["qc_pass_all"] == 1), "model_protocol_id"]) & set(train_protocols)
    sel_mci = (df["qc_pass_all"] == 1) & (df["is_baseline_scan"] == 1) & df["model_protocol_id"].isin(mci_prots) & df["dx_category"].isin(["CN", "MCI"])
    sel_mci = sel_mci.values

    for contrast, sel, x_vec, cov_mat in [
        ("CN_Age", sel_cn, age_z, np.column_stack([age2_z, sex, mot_z])),
        ("Dementia_vs_CN", sel_dem, (df["dx_category"] == "Dementia").astype(float).values, np.column_stack([age_z, sex, mot_z])),
        ("MCI_vs_CN", sel_mci, (df["dx_category"] == "MCI").astype(float).values, np.column_stack([age_z, sex, mot_z])),
    ]:
        gr = pi_all[sel]
        for mi, mname in enumerate(["fw", "fat", "mdt", "rdt", "adt", "fa_dti"]):
            for ti, tname in enumerate(tract_names):
                yr = tmean[sel, ti, mi]
                yc = tmean_cb[sel, ti, mi]
                b1, p1 = ols_pval_beta(yr, x_vec[sel], cov_mat[sel])
                b2, p2 = lmm_pval_beta(yr, x_vec[sel], cov_mat[sel], gr)
                b3, p3 = ols_pval_beta(yc, x_vec[sel], cov_mat[sel])
                b4, p4 = lmm_pval_beta(yc, x_vec[sel], cov_mat[sel], gr)
                for meth, bv, pv in [("OLS", b1, p1), ("LMM", b2, p2), ("ComBat_OLS", b3, p3), ("ComBat_LMM", b4, p4)]:
                    bench_rows.append({
                        "contrast": contrast, "metric": mname, "tract": tname, "method": meth,
                        "n": int(sel.sum()), "beta": bv, "p": pv,
                        "neglog10p": float(-np.log10(pv)) if np.isfinite(pv) else np.nan,
                    })
        print(f"  4-method benchmark done for {contrast} (n={int(sel.sum())}, {time.time()-t0:.1f}s)", flush=True)

    bdf = pd.DataFrame(bench_rows)
    # Add BH-FDR within each (contrast, metric, method) across 72 tracts
    from statsmodels.stats.multitest import multipletests
    bdf["q_fdr"] = np.nan
    for (ct, mn, me), g in bdf.groupby(["contrast", "metric", "method"]):
        ok = g["p"].notna()
        if ok.sum() > 0:
            _, q, _, _ = multipletests(g.loc[ok, "p"].values, method="fdr_bh")
            bdf.loc[g.index[ok], "q_fdr"] = q
    bdf.to_csv(f"{OUT}/benchmark_4method_72tracts.csv", index=False)

    # ------------------------------------------------------------------
    # 5. Cumulative Protocol QQ-Plots (stacking protocols 1..K)
    #    on 72 tracts x 100 nodes (using fast vectorized OLS on ComBat-GAM)
    #    for CN Aging (excluding mrishare-only tiny age range by starting with mcsa/wand/adni)
    # ------------------------------------------------------------------
    print("[5/5] Computing Cumulative Protocol QQ-Plot data...", flush=True)
    # Order CN protocols by age span * sqrt(n) descending so first protocol is wide-span MCSA, then WAND, ADNI4, etc.
    p_info = []
    for p in train_protocols:
        m = ref_mask & (df["model_protocol_id"] == p)
        ages_p = age[m]
        p_info.append((p, int(m.sum()), float(ages_p.max() - ages_p.min())))
    p_info.sort(key=lambda x: -(x[2] * np.sqrt(x[1])))
    ordered_p = [x[0] for x in p_info]
    steps = [1, 3, 6, 10, len(ordered_p)]
    steps = sorted(list(set(s for s in steps if s <= len(ordered_p))))

    # Also Dementia vs CN cumulative protocols
    dem_order = sorted(list(dem_prots), key=lambda p: -int(((df["model_protocol_id"] == p) & (df["dx_category"] == "Dementia")).sum()))
    qq_data = {"CN_Age": {"ordered_protocols": ordered_p, "steps": {}},
               "Dementia_vs_CN": {"ordered_protocols": dem_order, "steps": {}}}

    # Fast vectorized OLS p-values across 7,200 nodes (72 x 100)
    def vec_ols_pvals(Y, x, cov):
        X = np.column_stack([np.ones(len(x)), x, cov])
        XtX_inv = np.linalg.pinv(X.T @ X)
        # Drop columns with too many NaNs
        col_med = np.nanmedian(Y, axis=0)
        Yf = np.where(np.isfinite(Y), Y, col_med[None, :])
        B = XtX_inv @ (X.T @ Yf)
        R = Yf - X @ B
        dof = len(x) - X.shape[1]
        s2 = np.sum(R ** 2, axis=0) / max(dof, 1)
        se = np.sqrt(np.maximum(s2 * XtX_inv[1, 1], 1e-30))
        t = B[1] / se
        p = np.maximum(2.0 * stats.t.sf(np.abs(t), max(dof, 1)), 1e-300)
        return np.sort(-np.log10(p))

    M_flat = WMEAN_CB[:, :, :, 5:95].reshape(N, 72 * 90, 6)  # core 6,480 nodes
    # Subsample 300 evenly spaced quantile points of the sorted -log10(p) for crisp compact QQ plots
    q_idx = np.unique(np.round(np.linspace(0, 72 * 90 - 1, 300)).astype(int))
    exp_neglogp = -np.log10((np.arange(1, 72 * 90 + 1) - 0.5) / (72 * 90))
    exp_sorted = np.sort(exp_neglogp)[q_idx]
    qq_data["expected_neglog10p"] = np.round(exp_sorted, 4).tolist()

    for s in steps:
        ps = set(ordered_p[:s])
        sel = ref_mask & df["model_protocol_id"].isin(ps).values
        # Add protocol dummies for ComBat->OLS+batch sanity
        qq_data["CN_Age"]["steps"][str(s)] = {"n": int(sel.sum()), "protocols": ordered_p[:s]}
        for mi, mname in enumerate(["fw", "fat", "mdt", "rdt", "adt", "fa_dti"]):
            obs = vec_ols_pvals(WMEAN_CB[sel, :, mi, 5:95].reshape(sel.sum(), -1), age_z[sel], np.column_stack([sex[sel], mot_z[sel]]))
            qq_data["CN_Age"]["steps"][str(s)][mname] = np.round(obs[q_idx], 3).tolist()

    for s in range(1, len(dem_order) + 1):
        ps = set(dem_order[:s])
        sel = sel_dem & df["model_protocol_id"].isin(ps).values
        if sel.sum() < 20 or (df.loc[sel, "dx_category"] == "Dementia").sum() < 5:
            continue
        qq_data["Dementia_vs_CN"]["steps"][str(s)] = {"n": int(sel.sum()), "n_dem": int((df.loc[sel, "dx_category"] == "Dementia").sum()), "protocols": dem_order[:s]}
        for mi, mname in enumerate(["fw", "fat", "mdt", "rdt", "adt", "fa_dti"]):
            obs = vec_ols_pvals(WMEAN_CB[sel, :, mi, 5:95].reshape(sel.sum(), -1), (df["dx_category"] == "Dementia").astype(float).values[sel], np.column_stack([age_z[sel], sex[sel], mot_z[sel]]))
            qq_data["Dementia_vs_CN"]["steps"][str(s)][mname] = np.round(obs[q_idx], 3).tolist()

    with open(f"{OUT}/cumulative_protocol_qq.json", "w") as f:
        json.dump(qq_data, f)

    print("\n--- 4-Method Benchmark Summary (n tracts q_FDR < 0.05 / median -log10p) ---")
    bdf["sig"] = (bdf["q_fdr"] < 0.05).astype(int)
    piv = bdf.pivot_table(index=["contrast", "metric"], columns="method", values=["sig", "neglog10p"], aggfunc={"sig": "sum", "neglog10p": "median"})
    print(piv.round(2).to_string())
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
