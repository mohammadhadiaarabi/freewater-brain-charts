#!/usr/bin/env python3
"""
Step 4 (Phase 3): Clinical Validation, 31-Pair Along-Tract Asymmetry (AI_s),
Diffuse-Disease Tract-Wise Clustering (excluding focal lesions), and
Free-Water Paradox / Biomarker / Framingham Vascular Risk Correlations.

Re-runnable once Step 2b TBSS PSMD completes (automatically picks up psmd_baykara_e3).
"""
import os
import json
import time
import warnings
import numpy as np
import pandas as pd
import h5py
from scipy import stats
from statsmodels.stats.multitest import multipletests
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score, balanced_accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

BASE = os.environ.get("FWBC_DATA_DIR", "./workspace")
OUT = f"{BASE}/tractometry/analysis_v3"
os.makedirs(f"{OUT}/step4", exist_ok=True)


def partial_spearman(x, y, Z):
    """Partial Spearman r between x and y adjusting for covariate matrix Z (N, p)."""
    ok = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(Z), axis=1)
    n = int(ok.sum())
    if n < 20:
        return n, np.nan, np.nan
    rx = stats.rankdata(x[ok])
    ry = stats.rankdata(y[ok])
    if np.std(rx) < 1e-8 or np.std(ry) < 1e-8:
        return n, np.nan, np.nan
    X = np.column_stack([np.ones(n), Z[ok]])
    bx, _, _, _ = np.linalg.lstsq(X, rx, rcond=None)
    by, _, _, _ = np.linalg.lstsq(X, ry, rcond=None)
    ex = rx - X @ bx
    ey = ry - X @ by
    r = float(np.dot(ex, ey) / (np.linalg.norm(ex) * np.linalg.norm(ey) + 1e-12))
    dof = n - X.shape[1] - 1
    if dof <= 3 or abs(r) >= 0.999999:
        return n, r, np.nan
    t = r * np.sqrt(dof / (1.0 - r * r))
    p = float(max(2.0 * stats.t.sf(abs(t), dof), 1e-300))
    return n, r, p


def vec_ols_node(Y, x, cov):
    """Vectorized standardized beta and p-value across columns of Y (N, M)."""
    ok = np.isfinite(x) & np.all(np.isfinite(cov), axis=1)
    if ok.sum() < 20:
        return np.full(Y.shape[1], np.nan), np.full(Y.shape[1], np.nan)
    xv = x[ok]; cv = cov[ok]; Yv = Y[ok]
    if np.std(xv) < 1e-10:
        return np.full(Y.shape[1], np.nan), np.full(Y.shape[1], np.nan)
    xs = (xv - xv.mean()) / xv.std()
    X = np.column_stack([np.ones(len(xs)), xs, cv])
    XtX_inv = np.linalg.pinv(X.T @ X)
    c_mean = np.nanmean(Yv, axis=0)
    c_std = np.nanstd(Yv, axis=0)
    valid_c = np.isfinite(c_std) & (c_std > 1e-10) & (np.sum(np.isfinite(Yv), axis=0) >= max(20, int(0.5 * len(xs))))
    beta = np.full(Y.shape[1], np.nan)
    pval = np.full(Y.shape[1], np.nan)
    if not np.any(valid_c):
        return beta, pval
    Ys = (Yv[:, valid_c] - c_mean[valid_c]) / c_std[valid_c]
    Ys = np.nan_to_num(Ys, nan=0.0)
    B = XtX_inv @ (X.T @ Ys)
    R = Ys - X @ B
    dof = len(xs) - X.shape[1]
    if dof <= 5:
        return beta, pval
    s2 = np.sum(R ** 2, axis=0) / dof
    se = np.sqrt(np.maximum(s2 * XtX_inv[1, 1], 1e-30))
    t = B[1] / se
    beta[valid_c] = B[1]
    pval[valid_c] = np.maximum(2.0 * stats.t.sf(abs(t), dof), 1e-300)
    return beta, pval


def add_local_global_fdr(p_mat):
    """p_mat: (T, 100). Returns q_local (T, 100), q_global (T, 100)."""
    T, S = p_mat.shape
    ql = np.full_like(p_mat, np.nan)
    for t in range(T):
        ok = np.isfinite(p_mat[t])
        if ok.sum() > 0:
            _, ql[t, ok], _, _ = multipletests(p_mat[t, ok], method="fdr_bh")
    qg = np.full_like(p_mat, np.nan)
    ok_g = np.isfinite(p_mat)
    if ok_g.sum() > 0:
        _, qg[ok_g], _, _ = multipletests(p_mat[ok_g], method="fdr_bh")
    return ql, qg


def main():
    t0 = time.time()
    print("[1/5] Loading enriched phenotypes, HBR z-scores, and ComBat-GAM tensors...", flush=True)
    df = pd.read_csv(f"{OUT}/master_phenotypes_v2_4211_enriched.csv", low_memory=False).sort_values("h5_row_idx").reset_index(drop=True)
    zdf = pd.read_csv(f"{OUT}/subject_global_zscores_4211.csv", low_memory=False).sort_values("h5_row_idx").reset_index(drop=True)
    # Merge z-score columns cleanly
    z_only = [c for c in zdf.columns if c not in df.columns]
    df = pd.concat([df, zdf[z_only]], axis=1)
    N = len(df)

    # If TBSS PSMD was computed AFTER 03a, compute fast age/sex/protocol residualized z_psmd here too!
    if "psmd_baykara_e3" in df.columns and "z_psmd_baykara_e3" not in df.columns and df["psmd_baykara_e3"].notna().sum() > 500:
        print("  Found psmd_baykara_e3 without HBR z — computing quick spline+protocol z-scores...", flush=True)
        from sklearn.preprocessing import SplineTransformer
        ref_m = (df["in_hbr_train_cn"] == 1) & df["psmd_baykara_e3"].notna()
        for col in ["psmd_baykara_e3", "psmd_t_baykara_e3", "tbss03_fw_p95", "tbss03_fat_p05"]:
            if col not in df.columns or df.loc[ref_m, col].notna().sum() < 200:
                continue
            y = np.log(np.maximum(df[col].values, 1e-6)) if "psmd" in col else df[col].values
            ok_r = ref_m.values & np.isfinite(y)
            age_s = np.clip(df["age"].fillna(50).values, 18, 96)
            sp = SplineTransformer(n_knots=5, degree=3).fit(age_s[ok_r, None])
            Xr = np.column_stack([sp.transform(age_s[ok_r, None]), df["sex_num"].fillna(0.5).values[ok_r]])
            b, _, _, _ = np.linalg.lstsq(Xr, y[ok_r], rcond=None)
            res_r = y[ok_r] - Xr @ b
            # Protocol offset
            p_off = pd.Series(res_r).groupby(df.loc[ok_r, "model_protocol_id"].values).mean().to_dict()
            res_r_adj = res_r - np.array([p_off[p] for p in df.loc[ok_r, "model_protocol_id"].values])
            sd_r = np.std(res_r_adj)
            Xa = np.column_stack([sp.transform(age_s[:, None]), df["sex_num"].fillna(0.5).values])
            off_a = np.array([p_off.get(p, 0.0) for p in df["model_protocol_id"].values])
            df[f"z_{col}"] = (y - Xa @ b - off_a) / max(sd_r, 1e-6)

    tm = np.load(f"{OUT}/normative_hbr_shasho_tract_means.npz", allow_pickle=True)
    tract_names = [str(t) for t in tm["tract_names"]]
    metric_names = [str(m) for m in tm["metric_names"]]
    train_protocols = [str(p) for p in tm["train_protocols"]]
    TM_Z = tm["tmean_z"]          # (N, 72, 6)
    TM_ZSITE = tm["tmean_z_uninflated"]
    TM_RAW = tm["tmean_raw"]
    TM_HARM = tm["tmean_harm"]
    ref_mask = tm["ref_mask"].astype(bool)

    with h5py.File(f"{OUT}/combat_gam_wmean_4211.h5", "r") as hf:
        WMEAN_CB = hf["wmean_combat"][:]  # (N, 72, 6, 100)
    with h5py.File(f"{OUT}/normative_hbr_shasho_nodes_4211.h5", "r") as hf:
        Z_NODE = hf["z_node"][:]          # (N, 72, 6, 100)
    with h5py.File(f"{OUT}/tractometry_v2_4211.h5", "r") as hf:
        WMEAN_RAW = hf["wmean"][:]

    t2i = {t: i for i, t in enumerate(tract_names)}
    age = df["age"].values.astype(np.float64)
    age_z = (np.where(np.isfinite(age), age, 50.0) - 50.0) / 20.0
    sex = df["sex_num"].fillna(0.5).values.astype(np.float64)
    mot = df["mean_abs_rms_mm"].values.astype(np.float64)
    mot_z = (np.where(np.isfinite(mot), mot, np.nanmedian(mot)) - np.nanmedian(mot)) / (np.nanstd(mot) + 1e-8)

    # One-hot protocol dummies for covariate adjustment (within known protocols)
    p_dummies = pd.get_dummies(df["model_protocol_id"], drop_first=True, dtype=float)
    qcb = (df["qc_pass_all"] == 1) & (df["is_baseline_scan"] == 1)

    # ------------------------------------------------------------------
    # 2. 72-Tract x 100-Node Along-Tract Aging & Clinical Stats
    # ------------------------------------------------------------------
    print("[2/5] Computing 72 x 100 along-tract aging & clinical statistics...", flush=True)
    # Define contrasts
    dem_prots = set(df.loc[qcb & (df["dx_category"] == "Dementia"), "model_protocol_id"]) & set(train_protocols)
    mci_prots = set(df.loc[qcb & (df["dx_category"] == "MCI"), "model_protocol_id"]) & set(train_protocols)

    contrasts = {
        "CN_Age": (ref_mask, age_z, np.column_stack([age_z ** 2, sex, mot_z]), True),
        "Dementia_vs_CN": ((qcb & df["model_protocol_id"].isin(dem_prots) & df["dx_category"].isin(["CN", "Dementia"])).values,
                           (df["dx_category"] == "Dementia").astype(float).values,
                           np.column_stack([age_z, sex, mot_z]), True),
        "MCI_vs_CN": ((qcb & df["model_protocol_id"].isin(mci_prots) & df["dx_category"].isin(["CN", "MCI"])).values,
                      (df["dx_category"] == "MCI").astype(float).values,
                      np.column_stack([age_z, sex, mot_z]), True),
        "SHIVA_ext_vs_min": ((qcb & (df["cohort"] == "shiva") & df["dx_category"].isin(["cSVD_minimal", "cSVD_extensive"])).values,
                             (df["dx_category"] == "cSVD_extensive").astype(float).values,
                             np.column_stack([age_z, sex, (df["shiva_centre"] == 2).astype(float).fillna(0).values]), False),
        "SHIVA_WMH": ((qcb & (df["cohort"] == "shiva") & df["shiva_wmh_total_ml"].notna()).values,
                      np.log1p(df["shiva_wmh_total_ml"].fillna(0).values),
                      np.column_stack([age_z, sex, (df["shiva_centre"] == 2).astype(float).fillna(0).values]), False),
        "PPMI_PD_vs_Prod": ((qcb & (df["cohort"] == "ppmi") & df["dx_category"].isin(["Prodromal", "PD"])).values,
                            (df["dx_category"] == "PD").astype(float).values,
                            np.column_stack([age_z, sex, mot_z]), False),
    }

    node_stats_h5 = f"{OUT}/step4/along_tract_stats_72x100.h5"
    with h5py.File(node_stats_h5, "w") as hf:
        for cname, (sel, xvec, cov, use_cb) in contrasts.items():
            Y_src = WMEAN_CB if use_cb else WMEAN_RAW
            grp = hf.create_group(cname)
            grp.attrs["n"] = int(sel.sum())
            # Also add protocol dummies if >1 protocol
            if use_cb:
                pd_sub = pd.get_dummies(df.loc[sel, "model_protocol_id"], drop_first=True, dtype=float).values
                cov_s = np.hstack([cov[sel], pd_sub]) if pd_sub.shape[1] > 0 else cov[sel]
            else:
                cov_s = cov[sel]
            beta_all = np.full((72, 6, 100), np.nan, dtype=np.float32)
            p_all = np.full((72, 6, 100), np.nan, dtype=np.float32)
            ql_all = np.full((72, 6, 100), np.nan, dtype=np.float32)
            qg_all = np.full((72, 6, 100), np.nan, dtype=np.float32)
            for mi in range(6):
                Ym = Y_src[sel, :, mi, :].reshape(int(sel.sum()), 7200)
                b, p = vec_ols_node(Ym, xvec[sel], cov_s)
                bm = b.reshape(72, 100); pm = p.reshape(72, 100)
                ql, qg = add_local_global_fdr(pm)
                beta_all[:, mi] = bm; p_all[:, mi] = pm; ql_all[:, mi] = ql; qg_all[:, mi] = qg
            grp.create_dataset("beta", data=beta_all, compression="gzip", compression_opts=2)
            grp.create_dataset("p", data=p_all, compression="gzip", compression_opts=2)
            grp.create_dataset("q_local", data=ql_all, compression="gzip", compression_opts=2)
            grp.create_dataset("q_global", data=qg_all, compression="gzip", compression_opts=2)
            n_fw_g = int(np.sum(qg_all[:, 0, 5:95] < 0.05))
            n_fa_g = int(np.sum(qg_all[:, 1, 5:95] < 0.05))
            n_dt_g = int(np.sum(qg_all[:, 5, 5:95] < 0.05))
            print(f"  {cname:18s} (n={int(sel.sum()):4d}): global-FDR sig core nodes: FW={n_fw_g:4d}, FA_t={n_fa_g:4d}, FA_DTI={n_dt_g:4d}", flush=True)

        # Also save lifespan slope (Delta / decade after age 50) & group mean profiles for Fig 1 & Web App
        sel_50 = ref_mask & (age >= 50.0)
        slope_dec = np.full((72, 6, 100), np.nan, dtype=np.float32)
        age50 = (age[sel_50] - 50.0) / 10.0  # decades
        X50 = np.column_stack([np.ones(sel_50.sum()), age50, sex[sel_50]])
        Xinv = np.linalg.pinv(X50.T @ X50)
        for mi in range(6):
            Y50 = WMEAN_CB[sel_50, :, mi, :].reshape(sel_50.sum(), 7200)
            cm = np.nanmean(Y50, axis=0)
            B50 = Xinv @ (X50.T @ np.where(np.isfinite(Y50), Y50, cm))
            slope_dec[:, mi] = B50[1].reshape(72, 100)
        hf.create_dataset("cn_slope_per_decade_50plus", data=slope_dec)

        # Mean normative z-profiles by dx_category (baseline QC-pass)
        grp_z = hf.create_group("group_mean_z")
        grp_raw = hf.create_group("group_mean_combat")
        for dx in ["CN", "MCI", "Dementia", "PD", "Prodromal", "cSVD_minimal", "cSVD_extensive", "Epilepsy", "Tumor_or_focal"]:
            ms = (qcb & (df["dx_category"] == dx)).values
            if ms.sum() >= 5:
                d_z = grp_z.create_dataset(dx, data=np.nanmean(Z_NODE[ms], axis=0).astype(np.float32))
                d_z.attrs["n"] = int(ms.sum())
                grp_raw.create_dataset(dx, data=np.nanmean(WMEAN_CB[ms], axis=0).astype(np.float32))

        # CN decade mean ComBat profiles (n >= 5 floor)
        grp_dec = hf.create_group("cn_decade_combat")
        dec_bins = [("18-29", 18, 30), ("30-39", 30, 40), ("40-49", 40, 50), ("50-59", 50, 60),
                    ("60-69", 60, 70), ("70-79", 70, 80), ("80+", 80, 105)]
        for lbl, lo, hi in dec_bins:
            ms = ref_mask & (age >= lo) & (age < hi)
            if ms.sum() >= 5:
                ds = grp_dec.create_dataset(lbl, data=np.nanmean(WMEAN_CB[ms], axis=0).astype(np.float32))
                ds.attrs["n"] = int(ms.sum())

    # ------------------------------------------------------------------
    # 3. 31-Pair Along-Tract Hemispheric Asymmetry (AI_s)
    #    Computed from SEPARATELY ComBat-GAM-harmonized L and R tracts!
    # ------------------------------------------------------------------
    print("[3/5] Computing 31-pair along-tract hemispheric asymmetry (AI_s)...", flush=True)
    pairs = []
    for t in tract_names:
        if t.endswith("_left"):
            base = t[:-5]
            tr = f"{base}_right"
            if tr in t2i:
                pairs.append((base, t2i[t], t2i[tr]))
    pairs.sort(key=lambda x: x[0])
    P = len(pairs)
    print(f"  Found {P} bilateral pairs (midline={72 - 2*P})", flush=True)
    pair_names = [p[0] for p in pairs]

    # AI_s = (L - R) / (0.5 * (L + R))
    AI = np.full((N, P, 6, 100), np.nan, dtype=np.float32)
    for pi_idx, (base, il, ir) in enumerate(pairs):
        L = WMEAN_CB[:, il, :, :]
        R = WMEAN_CB[:, ir, :, :]
        denom = 0.5 * (L + R)
        AI[:, pi_idx] = np.where(np.abs(denom) > 1e-4, (L - R) / denom, np.nan)

    ai_h5 = f"{OUT}/step4/asymmetry_ai_31x100.h5"
    with h5py.File(ai_h5, "w") as hf:
        dt_str = h5py.string_dtype(encoding="utf-8")
        hf.create_dataset("pair_names", data=np.array(pair_names, dtype=object), dtype=dt_str)
        hf.create_dataset("metric_names", data=np.array(metric_names, dtype=object), dtype=dt_str)
        # CN mean AI_s + one-sample t-test vs 0
        cn_ai = AI[ref_mask]
        cn_mean = np.nanmean(cn_ai, axis=0).astype(np.float32)
        cn_sd = np.nanstd(cn_ai, axis=0).astype(np.float32)
        cn_n = np.sum(np.isfinite(cn_ai), axis=0).astype(np.float32)
        t_stat = cn_mean / (cn_sd / np.sqrt(np.maximum(cn_n, 1)) + 1e-12)
        p_mean = np.maximum(2.0 * stats.t.sf(np.abs(t_stat), np.maximum(cn_n - 1, 1)), 1e-300).astype(np.float32)
        ql_m = np.full_like(p_mean, np.nan); qg_m = np.full_like(p_mean, np.nan)
        for mi in range(6):
            ql_m[:, mi], qg_m[:, mi] = add_local_global_fdr(p_mean[:, mi])
        hf.create_dataset("cn_mean_ai", data=cn_mean)
        hf.create_dataset("cn_p_vs0", data=p_mean)
        hf.create_dataset("cn_qlocal_vs0", data=ql_m)
        hf.create_dataset("cn_qglobal_vs0", data=qg_m)

        # Contrasts on AI_s
        for cname in ["CN_Age", "Dementia_vs_CN", "MCI_vs_CN", "SHIVA_ext_vs_min"]:
            sel, xvec, cov, use_cb = contrasts[cname]
            if use_cb:
                pd_sub = pd.get_dummies(df.loc[sel, "model_protocol_id"], drop_first=True, dtype=float).values
                cov_s = np.hstack([cov[sel], pd_sub]) if pd_sub.shape[1] > 0 else cov[sel]
            else:
                cov_s = cov[sel]
            b_a = np.full((P, 6, 100), np.nan, dtype=np.float32)
            p_a = np.full((P, 6, 100), np.nan, dtype=np.float32)
            ql_a = np.full((P, 6, 100), np.nan, dtype=np.float32)
            qg_a = np.full((P, 6, 100), np.nan, dtype=np.float32)
            for mi in range(6):
                Ym = AI[sel, :, mi, :].reshape(int(sel.sum()), P * 100)
                b, p = vec_ols_node(Ym, xvec[sel], cov_s)
                bm, pm = b.reshape(P, 100), p.reshape(P, 100)
                ql, qg = add_local_global_fdr(pm)
                b_a[:, mi] = bm; p_a[:, mi] = pm; ql_a[:, mi] = ql; qg_a[:, mi] = qg
            g = hf.create_group(cname)
            g.create_dataset("beta", data=b_a); g.create_dataset("p", data=p_a)
            g.create_dataset("q_local", data=ql_a); g.create_dataset("q_global", data=qg_a)
            print(f"  AI_s {cname:16s}: global-FDR sig core nodes FW={int(np.sum(qg_a[:,0,5:95]<0.05)):4d}, FA_t={int(np.sum(qg_a[:,1,5:95]<0.05)):4d}", flush=True)

    # Save summary table of strongest asymmetric pairs (FW & FA_t)
    ai_rows = []
    for pi_idx, pname in enumerate(pair_names):
        ai_rows.append({
            "pair": pname,
            "fw_mean_ai": round(float(np.nanmean(cn_mean[pi_idx, 0, 5:95])), 4),
            "fw_pct_sig_vs0": round(float(np.mean(qg_m[pi_idx, 0, 5:95] < 0.05) * 100), 1),
            "fat_mean_ai": round(float(np.nanmean(cn_mean[pi_idx, 1, 5:95])), 4),
            "fat_pct_sig_vs0": round(float(np.mean(qg_m[pi_idx, 1, 5:95] < 0.05) * 100), 1),
            "note": "Superior->Inferior" if pname == "STR" else "",
        })
    pd.DataFrame(ai_rows).to_csv(f"{OUT}/step4/asymmetry_summary_31pairs.csv", index=False)

    # ------------------------------------------------------------------
    # 4. Diffuse-Disease Tract-Wise Clustering (NO Tumors, NO Epilepsy!)
    # ------------------------------------------------------------------
    print("[4/5] Running diffuse-disease tract-wise clustering (excluding focal lesions)...", flush=True)
    diff_mask = (qcb & (df["is_diffuse_disease"] == 1) & (df["is_focal_lesion"] == 0) & df["age"].notna()).values
    ddf = df.loc[diff_mask].copy().reset_index(drop=True)
    assert not ddf["dx_category"].isin(["Epilepsy", "Tumor_or_focal", "Stroke_focal"]).any(), "Focal lesion leaked!"
    print(f"  Diffuse-disease N={len(ddf)}: {ddf['dx_category'].value_counts().to_dict()}", flush=True)

    X_fw = TM_Z[diff_mask, :, 0].astype(np.float64)
    X_fat = TM_Z[diff_mask, :, 1].astype(np.float64)
    # Impute rare missing tract with column median
    X_fw = np.where(np.isfinite(X_fw), X_fw, np.nanmedian(X_fw, axis=0))
    X_fat = np.where(np.isfinite(X_fat), X_fat, np.nanmedian(X_fat, axis=0))
    X_both = np.hstack([X_fw, X_fat])
    X_wb = np.column_stack([ddf["z_wm_fw_p95"].fillna(0).values, ddf["z_wm_fat_p05"].fillna(0).values])

    # PCA embedding on standardized X_both
    Xs_both = StandardScaler().fit_transform(X_both)
    pca = PCA(n_components=10, random_state=42)
    pcs = pca.fit_transform(Xs_both)
    ddf["pc1"], ddf["pc2"], ddf["pc3"] = pcs[:, 0], pcs[:, 1], pcs[:, 2]

    clust_rows = []
    y_dx = ddf["dx_category"].values
    for feat_name, Xf in [("FW_72", X_fw), ("FAt_72", X_fat), ("FW_FAt_144", X_both), ("WholeBrain_2", X_wb)]:
        Xfs = StandardScaler().fit_transform(Xf)
        for k in (2, 3, 4, 5):
            km = KMeans(n_clusters=k, n_init=30, random_state=42).fit_predict(Xfs)
            wd = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Xfs)
            for alg, lab in [("KMeans", km), ("Ward", wd)]:
                clust_rows.append({
                    "features": feat_name, "algo": alg, "k": k,
                    "silhouette": round(float(silhouette_score(Xfs, lab)), 4),
                    "ari_dx": round(float(adjusted_rand_score(y_dx, lab)), 4),
                    "nmi_dx": round(float(normalized_mutual_info_score(y_dx, lab)), 4),
                })
        # Also GMM on top 10 PCs
        Xp = PCA(n_components=min(10, Xfs.shape[1]), random_state=42).fit_transform(Xfs)
        for k in (2, 3, 4, 5):
            gm = GaussianMixture(n_components=k, n_init=10, random_state=42).fit(Xp)
            lab = gm.predict(Xp)
            clust_rows.append({
                "features": feat_name, "algo": "GMM_PC10", "k": k,
                "silhouette": round(float(silhouette_score(Xp, lab)), 4),
                "ari_dx": round(float(adjusted_rand_score(y_dx, lab)), 4),
                "nmi_dx": round(float(normalized_mutual_info_score(y_dx, lab)), 4),
                "bic": round(float(gm.bic(Xp)), 1),
            })

    cdf = pd.DataFrame(clust_rows)
    cdf.to_csv(f"{OUT}/step4/clustering_benchmark.csv", index=False)

    # Save k=3 Ward & KMeans labels on FW_FAt_144 (and sensitivity: protocol-demeaned z!)
    ddf["cluster_k3_ward"] = AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(Xs_both)
    ddf["cluster_k3_km"] = KMeans(n_clusters=3, n_init=30, random_state=42).fit_predict(Xs_both)
    ddf["cluster_k4_ward"] = AgglomerativeClustering(n_clusters=4, linkage="ward").fit_predict(Xs_both)
    # Protocol-centered (within-cohort) sensitivity so SHIVA/PPMI shift cannot solely drive clusters
    X_both_pc = X_both.copy()
    for p, grp in ddf.groupby("model_protocol_id"):
        if len(grp) >= 5:
            X_both_pc[grp.index] -= X_both_pc[grp.index].mean(axis=0)
    ddf["cluster_k3_ward_pcent"] = AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(StandardScaler().fit_transform(X_both_pc))

    # Supervised classification comparison (FW-only vs FA_t-only vs Both vs WholeBrain) on ADNI+MCSA (CN vs MCI vs Dementia)
    sup_mask = (qcb & df["model_protocol_id"].isin(dem_prots | mci_prots) & df["dx_category"].isin(["CN", "MCI", "Dementia"])).values
    y_sup = df.loc[sup_mask, "dx_category"].values
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    sup_res = {}
    for fname, Xf in [
        ("FW_72_z", TM_Z[sup_mask, :, 0]),
        ("FAt_72_z", TM_Z[sup_mask, :, 1]),
        ("FW_FAt_144_z", np.hstack([TM_Z[sup_mask, :, 0], TM_Z[sup_mask, :, 1]])),
        ("FA_DTI_72_z", TM_Z[sup_mask, :, 5]),
        ("WholeBrain_FW_FAt_mean", np.column_stack([df.loc[sup_mask, "z_wm_fw_mean"], df.loc[sup_mask, "z_wm_fat_mean"]])),
        ("WholeBrain_FWp95_FAtp05", np.column_stack([df.loc[sup_mask, "z_wm_fw_p95"], df.loc[sup_mask, "z_wm_fat_p05"]])),
    ]:
        Xf = np.nan_to_num(Xf.astype(np.float64), nan=0.0)
        accs = []
        for tr, va in skf.split(Xf, y_sup):
            sc = StandardScaler().fit(Xf[tr])
            clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=500).fit(sc.transform(Xf[tr]), y_sup[tr])
            accs.append(balanced_accuracy_score(y_sup[va], clf.predict(sc.transform(Xf[va]))))
        sup_res[fname] = round(float(np.mean(accs)), 4)
    print(f"  Supervised CN/MCI/Dem 5-fold bal_acc (chance=0.333): {sup_res}", flush=True)

    # Save cluster contingency & profile summaries (NO PII)
    ct_k3 = pd.crosstab(ddf["cluster_k3_ward"], ddf["dx_category"])
    print("  Ward k=3 x dx_category:\n", ct_k3.to_string(), flush=True)
    ddf_save_cols = ["cohort", "scan_id", "dx_category", "model_protocol_id", "age", "sex",
                     "pc1", "pc2", "pc3", "cluster_k3_ward", "cluster_k3_km", "cluster_k4_ward", "cluster_k3_ward_pcent",
                     "z_wm_fw_p95", "z_wm_fat_p05", "mean_tract_z_fw", "mean_tract_z_fat",
                     "pct_nodes_fw_gt95", "pct_nodes_fat_lt05", "wmh_ml", "mmse", "moca", "global_cog_z", "frs_mod_lp", "cmc_5"]
    ddf[[c for c in ddf_save_cols if c in ddf.columns]].to_csv(f"{OUT}/step4/diffuse_disease_clusters.csv", index=False)

    # Save cluster-mean 72-tract z-profiles
    cl_prof = {}
    for k in range(3):
        mk = (ddf["cluster_k3_ward"] == k).values
        cl_prof[f"C{k}"] = {
            "n": int(mk.sum()),
            "fw_z": np.round(X_fw[mk].mean(axis=0), 3).tolist(),
            "fat_z": np.round(X_fat[mk].mean(axis=0), 3).tolist(),
            "dx_counts": ddf.loc[mk, "dx_category"].value_counts().to_dict(),
            "age_mean": round(float(ddf.loc[mk, "age"].mean()), 1),
            "wmh_med": round(float(ddf.loc[mk, "wmh_ml"].median()), 2) if ddf.loc[mk, "wmh_ml"].notna().any() else None,
        }
    with open(f"{OUT}/step4/clustering_summary.json", "w") as f:
        json.dump({
            "n_diffuse": int(len(ddf)),
            "pca_var_ratio": np.round(pca.explained_variance_ratio_, 4).tolist(),
            "supervised_cn_mci_dem_bal_acc": sup_res,
            "ward_k3_profiles": cl_prof,
            "tract_names": tract_names,
        }, f, indent=2)

    # ------------------------------------------------------------------
    # 5. Free-Water Paradox & Biomarker / Vascular Risk Correlations
    # ------------------------------------------------------------------
    print("[5/5] Computing biomarker, cognitive, and vascular risk correlations...", flush=True)
    img_metrics = [
        ("raw_FW_mean", "wm_fw_mean"), ("raw_FW_P95", "wm_fw_p95"),
        ("raw_FAt_mean", "wm_fat_mean"), ("raw_FAt_P05", "wm_fat_p05"),
        ("raw_MD_w95_05", "wm_md_dti_w95_05"), ("raw_MDt_w95_05", "wm_mdt_w95_05"),
        ("raw_FAdti_P05", "wm_fa_dti_p05"),
        ("z_FW_mean", "z_wm_fw_mean"), ("z_FW_P95", "z_wm_fw_p95"),
        ("z_FAt_mean", "z_wm_fat_mean"), ("z_FAt_P05", "z_wm_fat_p05"),
        ("z_tract_FW_mean", "mean_tract_z_fw"), ("z_tract_FW_P95", "p95_node_z_fw"),
        ("z_tract_FAt_mean", "mean_tract_z_fat"), ("z_tract_FAt_P05", "p05_node_z_fat"),
        ("pct_FW_gt95", "pct_nodes_fw_gt95"), ("pct_FAt_lt05", "pct_nodes_fat_lt05"),
        ("z_MD_w95_05", "z_wm_md_dti_w95_05"), ("z_MDt_w95_05", "z_wm_mdt_w95_05"),
    ]
    for lbl, col in [("raw_PSMD", "psmd_baykara_e3"), ("raw_PSMD_t", "psmd_t_baykara_e3"),
                     ("z_PSMD", "z_psmd_baykara_e3"), ("z_PSMD_t", "z_psmd_t_baykara_e3"),
                     ("raw_TBSS_FW_P95", "tbss03_fw_p95"), ("raw_TBSS_FAt_P05", "tbss03_fat_p05"),
                     ("z_TBSS_FW_P95", "z_tbss03_fw_p95"), ("z_TBSS_FAt_P05", "z_tbss03_fat_p05")]:
        if col in df.columns and df[col].notna().sum() > 100:
            img_metrics.append((lbl, col))

    targets = [
        ("Cognition", "mmse"), ("Cognition", "moca"), ("Cognition", "cdr_sb"),
        ("Cognition", "adas13"), ("Cognition", "global_cog_z"), ("Cognition", "mem_z"),
        ("Cognition", "exec_z"), ("Cognition", "pacc_digit"), ("Cognition", "avlt_total"),
        ("AD_Biomarker", "amyloid_centiloid"), ("AD_Biomarker", "tau_meta_suvr"),
        ("AD_Biomarker", "plasma_nfl"), ("AD_Biomarker", "plasma_gfap"),
        ("AD_Biomarker", "plasma_ptau181"), ("AD_Biomarker", "plasma_ab42_40"),
        ("Motor", "updrs3"),
        ("Vascular", "frs_10yr_pct"), ("Vascular", "frs_mod_lp"),
        ("Vascular", "cmc_5"), ("Vascular", "cmc_6"), ("Vascular", "bp_sys"), ("Vascular", "bmi"),
        ("cSVD", "wmh_ml"), ("cSVD", "shiva_wmh_total_ml"), ("cSVD", "shiva_wmh_pv_ml"),
        ("cSVD", "shiva_wmh_deep_ml"), ("cSVD", "shiva_pvs_total_ml"), ("cSVD", "shiva_lac_count"),
        ("cSVD", "shiva_cmb_count"), ("cSVD", "shiva_tbss_md_pw90"), ("cSVD", "shiva_tbss_ndi_mean"),
    ]

    # Restrict to QC-pass baseline scans (excluding focal lesions for diffuse/aging correlations)
    csel = (qcb & (df["is_focal_lesion"] == 0)).values
    cdf_sub = df.loc[csel].reset_index(drop=True)
    # Build numeric protocol dummies on cdf_sub
    p_code = pd.Categorical(cdf_sub["model_protocol_id"]).codes

    corr_rows = []
    for dom, tcol in targets:
        if tcol not in cdf_sub.columns:
            continue
        yv = cdf_sub[tcol].values.astype(np.float64)
        if np.isfinite(yv).sum() < 25:
            continue
        # Protocol dummies only for protocols present in this target's non-missing subset
        ok_t = np.isfinite(yv)
        p_sub = pd.get_dummies(cdf_sub.loc[ok_t, "model_protocol_id"], drop_first=True, dtype=float)
        Z_full = np.column_stack([cdf_sub["age"].values.astype(np.float64), cdf_sub["sex_num"].values.astype(np.float64)])
        for mlbl, mcol in img_metrics:
            if mcol not in cdf_sub.columns:
                continue
            xv = cdf_sub[mcol].values.astype(np.float64)
            ok = np.isfinite(xv) & np.isfinite(yv)
            n = int(ok.sum())
            if n < 25:
                continue
            r_raw, p_raw = stats.spearmanr(xv[ok], yv[ok])
            # Partial adjusting for age + sex + protocol dummies
            pd_mat = pd.get_dummies(cdf_sub.loc[ok, "model_protocol_id"], drop_first=True, dtype=float).values
            Z_cov = np.column_stack([cdf_sub.loc[ok, "age"].values.astype(float), cdf_sub.loc[ok, "sex_num"].values.astype(float)])
            if pd_mat.shape[1] > 0:
                Z_cov = np.hstack([Z_cov, pd_mat])
            n_p, r_part, p_part = partial_spearman(xv[ok], yv[ok], Z_cov)
            corr_rows.append({
                "domain": dom, "target": tcol, "metric": mlbl, "metric_col": mcol,
                "n": n_p, "r_raw": round(float(r_raw), 4), "p_raw": float(p_raw),
                "r_partial_agesexprot": round(float(r_part), 4) if np.isfinite(r_part) else np.nan,
                "p_partial": float(p_part) if np.isfinite(p_part) else np.nan,
            })

    crdf = pd.DataFrame(corr_rows)
    ok_q = crdf["p_partial"].notna()
    crdf["q_partial_fdr"] = np.nan
    _, crdf.loc[ok_q, "q_partial_fdr"], _, _ = multipletests(crdf.loc[ok_q, "p_partial"].values, method="fdr_bh")
    crdf.to_csv(f"{OUT}/step4/biomarker_correlations.csv", index=False)

    print("\n--- Free-Water Paradox Spotlight (partial Spearman r, adj age+sex+protocol) ---")
    spot_t = ["global_cog_z", "mmse", "moca", "adas13", "cdr_sb", "wmh_ml", "frs_mod_lp", "cmc_5", "plasma_nfl", "plasma_gfap", "amyloid_centiloid", "tau_meta_suvr", "shiva_wmh_total_ml", "shiva_tbss_md_pw90"]
    spot_m = ["z_FW_P95", "z_FAt_P05", "z_tract_FW_mean", "z_tract_FAt_mean", "z_MD_w95_05"]
    if "z_PSMD" in crdf["metric"].values:
        spot_m += ["z_PSMD", "z_PSMD_t"]
    sp_df = crdf[crdf["target"].isin(spot_t) & crdf["metric"].isin(spot_m)]
    piv = sp_df.pivot_table(index="target", columns="metric", values="r_partial_agesexprot")
    print(piv.round(3).to_string(), flush=True)

    print(f"\nStep 4 done in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
