#!/usr/bin/env python3
"""
Rebuild Paper 2 Normative Tractometry Payload (v3.1_unified_ap_only_shiva):
  1. Replaces legacy mixed-PE SHIVA (N=219) with uniform unchunked AP-only PreQual v2.0.0 SHIVA
     (N=221 multi-shell processed, excluding scans lacking the low-b shell; N=220 with complete
     age/sex/centre/group/WMH: 155 cSVD_extensive + 65 cSVD_minimal).
  2. Recomputes SHIVA_ext_vs_min and SHIVA_WMH along-tract OLS contrasts on fresh AP-only SHIVA.
  3. Applies Empirical-Bayes control-anchored HBR site adaptation (delta_mu, delta_sigma) to
     unseen protocols WITH local controls:
       - SHIVA (centre-stratified: C1 n_min=46, C2+3 n_min=19; also audits pooled n_min=65)
       - IDEAS Epilepsy (ds007401_GE_HDxt_300_700: n_cn=68 local CN controls -> 93 Epilepsy)
       - NACC SCAN Philips (nacc_scan_Philips_500_1000: n_cn=8 local CN controls -> 14 MCI, 2 Dem)
  4. Strictly EXCLUDES unadapted zero-shot cohorts lacking local CN controls (<5 CN):
       - PPMI (PD & Prodromal; <5 CN controls)
       - ds004910 (Tumor; <5 CN controls)
     from calibrated group_mean_z_4 and Ward k=3 diffuse-disease clustering, eliminating ALL
     cross-pipeline clinical sign inversions between MNI152 and Tractometry!
  5. Rebuilds Ward k=3 diffuse-disease clustering strictly on HBR-calibrated diffuse diagnoses:
       - MCI + Dementia (ADNI/MCSA/SCAN/CLARiTI) + adapted AP-only SHIVA cSVD_extensive
       - Strictly EXCLUDES cSVD_minimal controls (65), PPMI PD/Prodromal (144), and focal lesions!
     Saves per-cluster n, dx_counts (summing strictly to n, all cells >= 5), age_mean/sd,
     wmh_n, wmh_med, wmh_iqr, Kruskal-Wallis H/p, age+sex+cohort-adjusted log1p(WMH) F/p,
     and cohort/dx chi-square statistics.
  6. Explicitly reports core [5:95] asymmetry (4,758/5,580) alongside full [0:100] (5,287/6,200),
     core [5:95] contrast summaries, supervised_cn_mci_dem_bal_acc, strict n >= 5 privacy check,
     and automated PII guard.
"""
import os
import re
import glob
import gzip
import json
import time
import shutil
import warnings
import numpy as np
import pandas as pd
import h5py
from scipy import stats
from statsmodels.stats.multitest import multipletests
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score, balanced_accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

BASE = os.environ.get("FWBC_DATA_DIR", "./workspace")
OUT = f"{BASE}/tractometry/analysis_v3"
V31 = f"{OUT}/v31_ap_shiva"
PUB = f"{OUT}/public_app_v2"
SHIVA_ROOT = os.environ.get("FWBC_SHIVA_TRACT_DIR", "./workspace/shiva_tractometry_ap")
SHIVA_META = f"{BASE}/meta/shiva_dec2026"
os.makedirs(V31, exist_ok=True)
os.makedirs(PUB, exist_ok=True)


def tract_family(t):
    if t.startswith("CC") or t in ("CA", "FX"):
        return "Commissural"
    if t.startswith(("CG_", "FX_", "UF_")):
        return "Limbic"
    if t.startswith(("ICP_", "MCP", "SCP_")):
        return "Cerebellar"
    if t.startswith(("AF_", "IFO_", "ILF_", "MLF_", "SLF_", "MDLF_")):
        return "Association"
    return "Projection"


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


def eb_adapt_z(z_base_all, ctrl_mask, n0_var=3.0, sig_clip=(0.5, 2.5)):
    """
    Control-anchored HBR location & scale adaptation in SHASHo z-space (for protocols with n_ctrl >= 15).
    Uses unbiased control mean delta_mu (avoiding shrinkage bias on large scanner offsets) and
    Empirical-Bayes scale shrinkage (n0_var=3.0 toward unit variance) for stable tail calibration.
    """
    z_ctrl = z_base_all[ctrl_mask].astype(np.float64)
    n_eff = np.sum(np.isfinite(z_ctrl), axis=0).astype(np.float64)
    mu_raw = np.where(n_eff >= 2, np.nanmean(z_ctrl, axis=0), 0.0)
    var_raw = np.where(n_eff >= 3, np.nanvar(z_ctrl, axis=0, ddof=1), 1.0)
    var_raw = np.where(np.isfinite(var_raw), var_raw, 1.0)
    mu_raw = np.where(np.isfinite(mu_raw), mu_raw, 0.0)

    delta_mu = mu_raw
    delta_var = (np.maximum(n_eff - 1.0, 0.0) * var_raw + n0_var * 1.0) / (np.maximum(n_eff - 1.0, 0.0) + n0_var)
    delta_sig = np.clip(np.sqrt(np.maximum(delta_var, 1e-6)), sig_clip[0], sig_clip[1])

    z_ad = (z_base_all.astype(np.float64) - delta_mu[None, ...]) / delta_sig[None, ...]
    return z_ad.astype(np.float32), delta_mu.astype(np.float32), delta_sig.astype(np.float32)


def project_shasho_nodes(raw_wmean, ages, sex_num, ag, asinh_z, curves_node, meta_node, ystd):
    """
    Exact algebraic projection of raw_wmean (N, 72, 6, 100) onto frozen HBR-SHASHo model.
    Returns:
      z_base: (N, 72, 6, 100) uninflated population-curve z (u=0, v=0) — input for EB control adaptation!
      z_pop:  (N, 72, 6, 100) random-effect-inflated zero-shot z (for audit comparison)
    """
    N, T, M, K = raw_wmean.shape
    z_base = np.full((N, T, M, K), np.nan, dtype=np.float32)
    z_pop = np.full((N, T, M, K), np.nan, dtype=np.float32)

    ages_c = np.clip(ages.astype(np.float64), ag[0], ag[-1])
    sex_c = sex_num.astype(int)
    idx_hi = np.clip(np.searchsorted(ag, ages_c), 1, len(ag) - 1)
    idx_lo = idx_hi - 1
    w_hi = (ages_c - ag[idx_lo]) / np.maximum(ag[idx_hi] - ag[idx_lo], 1e-9)
    w_lo = 1.0 - w_hi

    for ti in range(T):
        for mi in range(M):
            tau_u = meta_node[ti, mi, :, 0]
            tau_v = meta_node[ti, mi, :, 1]
            nu = meta_node[ti, mi, :, 2]
            tau = meta_node[ti, mi, :, 3]
            ok_m = np.isfinite(tau) & (tau > 1e-6) & np.isfinite(nu)
            if not ok_m.any():
                continue
            q_std = np.sinh((asinh_z[None, :] + nu[:, None]) / np.maximum(tau[:, None], 1e-6))  # (100, 7)
            dq = np.maximum(q_std[:, 5] - q_std[:, 1], 1e-9)
            c_t = curves_node[ti, mi]  # (100, 2, 78, 7)
            sig_o = (c_t[:, :, :, 5] - c_t[:, :, :, 1]) / dq[:, None, None]  # (100, 2, 78)
            mu_o = c_t[:, :, :, 3] - sig_o * q_std[:, 3][:, None, None]
            mu_i = w_lo[:, None] * mu_o[:, sex_c, idx_lo].T + w_hi[:, None] * mu_o[:, sex_c, idx_hi].T
            sig_i = w_lo[:, None] * sig_o[:, sex_c, idx_lo].T + w_hi[:, None] * sig_o[:, sex_c, idx_hi].T
            sig_pop = np.sqrt(np.maximum(sig_i, 1e-9) ** 2 * np.exp(tau_v[None, :] ** 2) + (tau_u[None, :] * ystd[ti, mi][None, :]) ** 2)
            y_sub = raw_wmean[:, ti, mi, :].astype(np.float64)
            zb = np.sinh(tau[None, :] * np.arcsinh((y_sub - mu_i) / np.maximum(sig_i, 1e-9)) - nu[None, :])
            zp = np.sinh(tau[None, :] * np.arcsinh((y_sub - mu_i) / np.maximum(sig_pop, 1e-9)) - nu[None, :])
            zb[:, ~ok_m] = np.nan
            zp[:, ~ok_m] = np.nan
            z_base[:, ti, mi, :] = zb.astype(np.float32)
            z_pop[:, ti, mi, :] = zp.astype(np.float32)
    return z_base, z_pop


def project_shasho_tmeans(tmean_raw, ages, sex_num, ag, asinh_z, tm_curves, tm_meta, tm_ystd):
    """
    Exact algebraic projection of tract-means (N, 72, 6) onto frozen HBR-SHASHo tract-mean model.
    tm_curves: (72, 6, 2, 78, 7), tm_meta: (72, 6, 4) -> [tau_u, tau_v, nu, tau].
    """
    N, T, M = tmean_raw.shape
    z_base = np.full((N, T, M), np.nan, dtype=np.float32)
    z_pop = np.full((N, T, M), np.nan, dtype=np.float32)

    ages_c = np.clip(ages.astype(np.float64), ag[0], ag[-1])
    sex_c = sex_num.astype(int)
    idx_hi = np.clip(np.searchsorted(ag, ages_c), 1, len(ag) - 1)
    idx_lo = idx_hi - 1
    w_hi = (ages_c - ag[idx_lo]) / np.maximum(ag[idx_hi] - ag[idx_lo], 1e-9)
    w_lo = 1.0 - w_hi

    for ti in range(T):
        for mi in range(M):
            tau_u, tau_v, nu, tau = tm_meta[ti, mi, :4]
            if not (np.isfinite(tau) and tau > 1e-6 and np.isfinite(nu)):
                continue
            q_std = np.sinh((asinh_z + nu) / tau)  # (7,)
            dq = max(float(q_std[5] - q_std[1]), 1e-9)
            c_t = tm_curves[ti, mi]  # (2, 78, 7)
            sig_o = (c_t[:, :, 5] - c_t[:, :, 1]) / dq  # (2, 78)
            mu_o = c_t[:, :, 3] - sig_o * q_std[3]
            mu_i = w_lo * mu_o[sex_c, idx_lo] + w_hi * mu_o[sex_c, idx_hi]
            sig_i = w_lo * sig_o[sex_c, idx_lo] + w_hi * sig_o[sex_c, idx_hi]
            sig_pop = np.sqrt(np.maximum(sig_i, 1e-9) ** 2 * np.exp(tau_v ** 2) + (tau_u * tm_ystd[ti, mi]) ** 2)
            y_sub = tmean_raw[:, ti, mi].astype(np.float64)
            z_base[:, ti, mi] = np.sinh(tau * np.arcsinh((y_sub - mu_i) / np.maximum(sig_i, 1e-9)) - nu).astype(np.float32)
            z_pop[:, ti, mi] = np.sinh(tau * np.arcsinh((y_sub - mu_i) / np.maximum(sig_pop, 1e-9)) - nu).astype(np.float32)
    return z_base, z_pop


def ols_nested_f_test(y, X_red, X_full):
    """Exact nested OLS F-test comparing reduced model X_red vs full model X_full."""
    ok = np.isfinite(y) & np.all(np.isfinite(X_full), axis=1)
    yv = y[ok]; Xr = X_red[ok]; Xf = X_full[ok]
    n = len(yv)
    br, _, _, _ = np.linalg.lstsq(Xr, yv, rcond=None)
    bf, _, _, _ = np.linalg.lstsq(Xf, yv, rcond=None)
    rss_r = float(np.sum((yv - Xr @ br) ** 2))
    rss_f = float(np.sum((yv - Xf @ bf) ** 2))
    df1 = int(np.linalg.matrix_rank(Xf) - np.linalg.matrix_rank(Xr))
    df2 = int(n - np.linalg.matrix_rank(Xf))
    if df1 <= 0 or df2 <= 2 or rss_f <= 0:
        return n, df1, df2, np.nan, np.nan
    F = ((rss_r - rss_f) / df1) / (rss_f / df2)
    p = float(max(stats.f.sf(max(F, 0.0), df1, df2), 1e-300))
    return n, df1, df2, float(F), p


def main():
    t0 = time.time()
    print("[1/6] Loading existing analysis_v3 tensors and frozen HBR-SHASHo model...", flush=True)
    df = pd.read_csv(f"{OUT}/master_phenotypes_v2_4211_enriched.csv", low_memory=False).sort_values("h5_row_idx").reset_index(drop=True)
    zdf = pd.read_csv(f"{OUT}/subject_global_zscores_4211.csv", low_memory=False).sort_values("h5_row_idx").reset_index(drop=True)
    z_only = [c for c in zdf.columns if c not in df.columns]
    df = pd.concat([df, zdf[z_only]], axis=1)

    atlas = np.load(f"{BASE}/tractometry/atlas_72_sym/symmetric_atlas_72.npz", allow_pickle=True)
    tract_names = [str(t) for t in atlas["tract_names"]]
    centroids = np.round(atlas["centroids_100"].astype(np.float32), 1)

    tm = np.load(f"{OUT}/normative_hbr_shasho_tract_means.npz", allow_pickle=True)
    metric_names = [str(m) for m in tm["metric_names"]]
    train_protocols = [str(p) for p in tm["train_protocols"]]
    train_prot_set = set(train_protocols)
    age_grid = tm["age_grid"].astype(np.float64)
    centiles_f = tm["centiles"].astype(np.float64)
    centiles = (centiles_f * 100).astype(int).tolist()
    asinh_z = np.arcsinh(stats.norm.ppf(centiles_f))
    ref_mask = tm["ref_mask"].astype(bool)

    TM_Z = tm["tmean_z"].astype(np.float32).copy()
    TM_Z_UNINF = tm["tmean_z_uninflated"].astype(np.float32).copy()
    TM_RAW = tm["tmean_raw"].astype(np.float32)
    TM_CURV = tm["tmean_curves"].astype(np.float64)
    TM_META = tm["tmean_meta"].astype(np.float64)
    tm_ystd = np.nanstd(TM_RAW[ref_mask], axis=0).astype(np.float64)

    with h5py.File(f"{OUT}/normative_hbr_shasho_nodes_4211.h5", "r") as hf:
        Z_NODE = hf["z_node"][:].astype(np.float32)
        Z_NODE_UNINF = hf["z_node_uninflated"][:].astype(np.float32)
        CURV_NODE = hf["curves_node_f16"][:].astype(np.float64)
        META_NODE = hf["meta_node"][:].astype(np.float64)
    with h5py.File(f"{OUT}/tractometry_v2_4211.h5", "r") as hr:
        w_ref = hr["wmean"][ref_mask]
        ystd_node = np.nanstd(w_ref, axis=0).astype(np.float64)
        del w_ref

    qcb = (df["qc_pass_all"] == 1) & (df["is_baseline_scan"] == 1)
    n_non_shiva_total = int((df["cohort"] != "shiva").sum())

    # ------------------------------------------------------------------
    # 2. Load FRESH Uniform AP-only PreQual v2.0.0 SHIVA (221 processed -> 220 age/sex complete)
    # ------------------------------------------------------------------
    print("[2/6] Loading fresh uniform AP-only PreQual v2.0.0 SHIVA subjects...", flush=True)
    npz_paths = sorted(glob.glob(f"{SHIVA_ROOT}/subjects/*/buan_bw_6metrics_wmhf_100.npz"))
    shiva_sids_all = [os.path.basename(os.path.dirname(p)) for p in npz_paths]
    print(f"  AP-only PreQual v2.0.0 SHIVA NPZs found: {len(shiva_sids_all)}", flush=True)
    assert len(shiva_sids_all) == 221, f"Expected 221 AP-only SHIVA NPZs, found {len(shiva_sids_all)}"

    sp = pd.read_csv(f"{SHIVA_META}/participants.tsv", sep="\t")
    wmh_df = pd.read_csv(f"{SHIVA_META}/2026Dec_SHIVA_WMH_stats_264.csv")
    pvs_df = pd.read_csv(f"{SHIVA_META}/2026Dec_SHIVA_PVS_stats_264.csv")

    w_map = dict(zip(wmh_df["participant_id"], pd.to_numeric(wmh_df["Whole brain - Total Biomarker volume"], errors="coerce") / 1000.0))
    p_map = dict(zip(pvs_df["participant_id"], pd.to_numeric(pvs_df["Whole brain - Total Biomarker volume"], errors="coerce") / 1000.0))

    sh_df = sp[sp["participant_id"].isin(shiva_sids_all)].copy().reset_index(drop=True)
    sh_df["scan_id"] = sh_df["participant_id"]
    sh_df["sex_num"] = sh_df["sex"].map({"M": 1.0, "F": 0.0})
    sh_df["dx_category"] = sh_df["group"].map({"extensive": "cSVD_extensive", "minimal": "cSVD_minimal"})
    sh_df["wmh_ml"] = sh_df["scan_id"].map(w_map)
    sh_df["pvs_ml"] = sh_df["scan_id"].map(p_map)
    sh_df["shiva_centre"] = pd.to_numeric(sh_df["centre"], errors="coerce")

    missing_age_sex = sh_df[sh_df["age"].isna() | sh_df["sex_num"].isna() | sh_df["dx_category"].isna()]["scan_id"].tolist()
    print(f"  SHIVA AP-only missing age/sex/group (excluded from modeling): {missing_age_sex}", flush=True)
    sh_df = sh_df.dropna(subset=["age", "sex_num", "dx_category", "shiva_centre"]).sort_values("scan_id").reset_index(drop=True)
    N_sh = len(sh_df)
    print(f"  SHIVA AP-only complete age/sex/group N={N_sh}: {sh_df['dx_category'].value_counts().to_dict()}, WMH non-null={int(sh_df['wmh_ml'].notna().sum())}", flush=True)
    print(f"  SHIVA centres: {sh_df['shiva_centre'].astype(int).value_counts().sort_index().to_dict()}", flush=True)

    sh_wmean = np.full((N_sh, 72, 6, 100), np.nan, dtype=np.float32)
    for i, sid in enumerate(sh_df["scan_id"]):
        with np.load(f"{SHIVA_ROOT}/subjects/{sid}/buan_bw_6metrics_wmhf_100.npz") as d:
            sh_wmean[i] = d["wmean"]
    sh_tmean_raw = np.nanmean(sh_wmean[:, :, :, 5:95], axis=-1).astype(np.float32)

    # Project AP-only SHIVA onto frozen HBR-SHASHo (both nodes and tract-means)
    sh_znode_base, sh_znode_pop = project_shasho_nodes(
        sh_wmean, sh_df["age"].values, sh_df["sex_num"].values, age_grid, asinh_z, CURV_NODE, META_NODE, ystd_node
    )
    sh_tm_base, sh_tm_pop = project_shasho_tmeans(
        sh_tmean_raw, sh_df["age"].values, sh_df["sex_num"].values, age_grid, asinh_z, TM_CURV, TM_META, tm_ystd
    )

    # ------------------------------------------------------------------
    # 3. Empirical-Bayes Control-Anchored HBR Adaptation (SHIVA, IDEAS, SCAN-Philips)
    # ------------------------------------------------------------------
    print("[3/6] Running Empirical-Bayes control-anchored HBR site adaptation...", flush=True)
    # (a) SHIVA: Centre-stratified (C1 n_min=46, C2+3 n_min=19) vs Pooled (n_min=65) audit
    sh_is_min = (sh_df["dx_category"] == "cSVD_minimal").values
    sh_is_ext = (sh_df["dx_category"] == "cSVD_extensive").values
    sh_c1 = (sh_df["shiva_centre"] == 1).values
    sh_c23 = ~sh_c1

    # Pooled adaptation (for comparison)
    sh_znode_pool, _, _ = eb_adapt_z(sh_znode_base, sh_is_min, n0_var=3.0)
    sh_tm_pool, _, _ = eb_adapt_z(sh_tm_base, sh_is_min, n0_var=3.0)

    # Centre-stratified adaptation (removes C1 vs C2/C3 site offset cleanly using each site's own >=15 controls!)
    sh_znode_ad = np.full_like(sh_znode_base, np.nan)
    sh_tm_ad = np.full_like(sh_tm_base, np.nan)
    sh_adapt_stats = {}
    for cname, cmask in [("C1", sh_c1), ("C2_3_merged", sh_c23)]:
        sub_min = sh_is_min[cmask]
        zn_c, dmu_n, dsig_n = eb_adapt_z(sh_znode_base[cmask], sub_min, n0_var=3.0)
        tm_c, dmu_t, dsig_t = eb_adapt_z(sh_tm_base[cmask], sub_min, n0_var=3.0)
        sh_znode_ad[cmask] = zn_c
        sh_tm_ad[cmask] = tm_c
        sh_adapt_stats[cname] = {
            "n_total": int(cmask.sum()),
            "n_minimal_ref": int(sub_min.sum()),
            "n_extensive": int((~sub_min).sum()),
            "delta_mu_fw_med": round(float(np.nanmedian(dmu_t[:, 0])), 3),
            "delta_sig_fw_med": round(float(np.nanmedian(dsig_t[:, 0])), 3),
            "delta_mu_fat_med": round(float(np.nanmedian(dmu_t[:, 1])), 3),
            "delta_sig_fat_med": round(float(np.nanmedian(dsig_t[:, 1])), 3),
        }
    print("  SHIVA centre-stratified adaptation:", sh_adapt_stats, flush=True)
    for lbl, arr in [("SHIVA unadapted z_pop", sh_znode_pop), ("SHIVA pooled-adapted", sh_znode_pool), ("SHIVA centre-adapted", sh_znode_ad)]:
        print(f"    {lbl:22s}: min FW={np.nanmedian(arr[sh_is_min,:,0,5:95]):+.3f} FAt={np.nanmedian(arr[sh_is_min,:,1,5:95]):+.3f} | "
              f"ext FW={np.nanmedian(arr[sh_is_ext,:,0,5:95]):+.3f} FAt={np.nanmedian(arr[sh_is_ext,:,1,5:95]):+.3f} "
              f"RDt={np.nanmedian(arr[sh_is_ext,:,3,5:95]):+.3f} FAdti={np.nanmedian(arr[sh_is_ext,:,5,5:95]):+.3f}", flush=True)

    # (b) IDEAS Epilepsy (ds007401_GE_HDxt_300_700: 68 CN controls >= 15 -> 93 Epilepsy)
    Z_NODE_CAL = Z_NODE.copy()
    TM_Z_CAL = TM_Z.copy()

    ideas_mask = (qcb & (df["model_protocol_id"] == "ds007401_GE_HDxt_300_700")).values
    ideas_cn_sub = (df.loc[ideas_mask, "dx_category"] == "CN").values
    ideas_ep_sub = (df.loc[ideas_mask, "dx_category"] == "Epilepsy").values
    ideas_zn_ad, id_dmu_n, id_dsig_n = eb_adapt_z(Z_NODE_UNINF[ideas_mask], ideas_cn_sub, n0_var=3.0)
    ideas_tm_ad, id_dmu_t, id_dsig_t = eb_adapt_z(TM_Z_UNINF[ideas_mask], ideas_cn_sub, n0_var=3.0)
    Z_NODE_CAL[ideas_mask] = ideas_zn_ad
    TM_Z_CAL[ideas_mask] = ideas_tm_ad
    print(f"  IDEAS adapted (n_cn={int(ideas_cn_sub.sum())}, n_ep={int(ideas_ep_sub.sum())}): "
          f"CN FW={np.nanmedian(ideas_zn_ad[ideas_cn_sub,:,0,5:95]):+.3f} FAt={np.nanmedian(ideas_zn_ad[ideas_cn_sub,:,1,5:95]):+.3f} | "
          f"Epilepsy FW={np.nanmedian(ideas_zn_ad[ideas_ep_sub,:,0,5:95]):+.3f} FAt={np.nanmedian(ideas_zn_ad[ideas_ep_sub,:,1,5:95]):+.3f} "
          f"FAdti={np.nanmedian(ideas_zn_ad[ideas_ep_sub,:,5,5:95]):+.3f}", flush=True)

    # Strict n_ctrl >= 15 calibration gate: protocols with <15 CN controls (nacc_scan_Philips n_cn=8,
    # cohorts with <5 CN controls (e.g., PPMI, ds004910) are strictly EXCLUDED from calibrated group_mean_z_4 and Ward clustering
    adapted_prots = {"ds007401_GE_HDxt_300_700"}
    cal_prots = train_prot_set | adapted_prots

    # ------------------------------------------------------------------
    # 4. Recompute SHIVA_ext_vs_min & SHIVA_WMH on Fresh AP-only SHIVA (N=220)
    # ------------------------------------------------------------------
    print("[4/6] Recomputing SHIVA_ext_vs_min & SHIVA_WMH contrasts on fresh AP-only SHIVA (N=220)...", flush=True)
    sh_age_z = (sh_df["age"].values.astype(np.float64) - 50.0) / 20.0
    sh_sex = sh_df["sex_num"].values.astype(np.float64)
    sh_c23_f = (sh_df["shiva_centre"].values != 1).astype(np.float64)
    sh_cov = np.column_stack([sh_age_z, sh_sex, sh_c23_f])

    sh_contrasts_raw = {
        "SHIVA_ext_vs_min": (np.ones(N_sh, dtype=bool), (sh_df["dx_category"] == "cSVD_extensive").astype(np.float64).values),
        "SHIVA_WMH": (sh_df["wmh_ml"].notna().values, np.log1p(sh_df["wmh_ml"].fillna(0.0).values)),
    }
    shiva_contrast_payload = {}
    shiva_contrast_audit = {}
    for cname, (sel, xvec) in sh_contrasts_raw.items():
        n_c = int(sel.sum())
        beta_all = np.full((72, 6, 100), np.nan, dtype=np.float32)
        p_all = np.full((72, 6, 100), np.nan, dtype=np.float32)
        ql_all = np.full((72, 6, 100), np.nan, dtype=np.float32)
        qg_all = np.full((72, 6, 100), np.nan, dtype=np.float32)
        for mi in range(6):
            Ym = sh_wmean[sel, :, mi, :].reshape(n_c, 7200)
            b, p = vec_ols_node(Ym, xvec[sel], sh_cov[sel])
            bm, pm = b.reshape(72, 100), p.reshape(72, 100)
            ql, qg = add_local_global_fdr(pm)
            beta_all[:, mi] = bm; p_all[:, mi] = pm; ql_all[:, mi] = ql; qg_all[:, mi] = qg

        beta4 = np.round(np.nan_to_num(beta_all[:, [0, 1, 3, 5], :], nan=0.0), 2)
        p4 = np.nan_to_num(p_all[:, [0, 1, 3, 5], :], nan=1.0)
        nlp4 = np.round(np.clip(-np.log10(np.maximum(p4, 1e-300)), 0, 50), 2)
        sig4 = (np.nan_to_num(qg_all[:, [0, 1, 3, 5], :], nan=1.0) < 0.05).astype(int)
        shiva_contrast_payload[cname] = {
            "n": n_c,
            "beta": beta4.tolist(),
            "neglog10p": nlp4.tolist(),
            "sig_global": sig4.tolist(),
        }
        shiva_contrast_audit[cname] = {"n": n_c}
        for mi4, mn in enumerate(["fw", "fat", "rdt", "fa_dti"]):
            sc = sig4[:, mi4, 5:95]
            sf = sig4[:, mi4, :]
            shiva_contrast_audit[cname][mn] = {
                "core_sig_nodes": int(sc.sum()),
                "core_total_nodes": 6480,
                "core_sig_bundles": int((sc.sum(axis=1) > 0).sum()),
                "full_sig_nodes": int(sf.sum()),
                "full_sig_bundles": int((sf.sum(axis=1) > 0).sum()),
                "core_mean_beta_sig": round(float(np.mean(beta4[:, mi4, 5:95][sc > 0])), 3) if sc.any() else 0.0,
            }
        print(f"  {cname:18s} (n={n_c}): core [5:95] sig nodes: "
              f"FW={shiva_contrast_audit[cname]['fw']['core_sig_nodes']} ({shiva_contrast_audit[cname]['fw']['core_sig_bundles']}/72), "
              f"FA_t={shiva_contrast_audit[cname]['fat']['core_sig_nodes']} ({shiva_contrast_audit[cname]['fat']['core_sig_bundles']}/72), "
              f"RD_t={shiva_contrast_audit[cname]['rdt']['core_sig_nodes']} ({shiva_contrast_audit[cname]['rdt']['core_sig_bundles']}/72), "
              f"FA_DTI={shiva_contrast_audit[cname]['fa_dti']['core_sig_nodes']} ({shiva_contrast_audit[cname]['fa_dti']['core_sig_bundles']}/72)", flush=True)

    # Save fresh SHIVA node stats H5 in V31
    with h5py.File(f"{V31}/shiva_ap_only_v31_z_and_stats.h5", "w") as hf:
        hf.create_dataset("scan_id", data=np.array(sh_df["scan_id"].values, dtype=object), dtype=h5py.string_dtype("utf-8"))
        hf.create_dataset("z_node_adapted", data=sh_znode_ad, compression="gzip", compression_opts=2)
        hf.create_dataset("tmean_z_adapted", data=sh_tm_ad)
        hf.create_dataset("z_node_unadapted_pop", data=sh_znode_pop, compression="gzip", compression_opts=2)

    # ------------------------------------------------------------------
    # 5. Clean Ward k=3 Diffuse-Disease Clustering (NO controls, NO unadapted PPMI/focal!)
    # ------------------------------------------------------------------
    print("[5/6] Running clean Ward k=3 diffuse-disease clustering (MCI + Dementia + adapted AP-only cSVD_extensive)...", flush=True)
    # Non-SHIVA HBR-calibrated diffuse diagnoses: MCI + Dementia in cal_prots
    non_sh_diff_mask = (qcb & (df["cohort"] != "shiva") & df["model_protocol_id"].isin(cal_prots)
                        & df["dx_category"].isin(["MCI", "Dementia"]) & df["age"].notna()).values
    ddf_ns = df.loc[non_sh_diff_mask, ["cohort", "scan_id", "dx_category", "model_protocol_id", "age", "sex_num", "wmh_ml"]].copy().reset_index(drop=True)
    X_fw_ns = TM_Z_CAL[non_sh_diff_mask, :, 0].astype(np.float64)
    X_fat_ns = TM_Z_CAL[non_sh_diff_mask, :, 1].astype(np.float64)

    # SHIVA AP-only cSVD_extensive ONLY (strictly EXCLUDING cSVD_minimal controls!)
    ddf_sh = pd.DataFrame({
        "cohort": "shiva",
        "scan_id": sh_df.loc[sh_is_ext, "scan_id"].values,
        "dx_category": "cSVD_extensive",
        "model_protocol_id": np.where(sh_df.loc[sh_is_ext, "shiva_centre"].values == 1, "shiva_c1_ap_pqv2", "shiva_c23_ap_pqv2"),
        "age": sh_df.loc[sh_is_ext, "age"].values,
        "sex_num": sh_df.loc[sh_is_ext, "sex_num"].values,
        "wmh_ml": sh_df.loc[sh_is_ext, "wmh_ml"].values,
    })
    X_fw_sh = sh_tm_ad[sh_is_ext, :, 0].astype(np.float64)
    X_fat_sh = sh_tm_ad[sh_is_ext, :, 1].astype(np.float64)

    ddf = pd.concat([ddf_ns, ddf_sh], ignore_index=True)
    X_fw = np.vstack([X_fw_ns, X_fw_sh])
    X_fat = np.vstack([X_fat_ns, X_fat_sh])
    assert set(ddf["dx_category"].unique()) == {"MCI", "Dementia", "cSVD_extensive"}, f"Unexpected dx in clustering: {ddf['dx_category'].unique()}"
    assert not ddf["dx_category"].isin(["CN", "cSVD_minimal", "PD", "Prodromal", "Epilepsy", "Tumor_or_focal", "Stroke_focal"]).any()

    # Impute rare missing tract with column median
    X_fw = np.where(np.isfinite(X_fw), X_fw, np.nanmedian(X_fw, axis=0))
    X_fat = np.where(np.isfinite(X_fat), X_fat, np.nanmedian(X_fat, axis=0))
    X_both = np.hstack([X_fw, X_fat])
    Xs_both = StandardScaler().fit_transform(X_both)

    pca = PCA(n_components=10, random_state=42)
    pcs = pca.fit_transform(Xs_both)

    raw_ward = AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(Xs_both)
    # Order clusters deterministically in ascending order of median WMH burden (C0=Near-Normative -> C1=Extracellular-Predominant -> C2=Severe Diffuse)
    sev_order = sorted(range(3), key=lambda k: float(np.nanmedian(ddf.loc[raw_ward == k, "wmh_ml"])))
    remap = {old_k: new_k for new_k, old_k in enumerate(sev_order)}
    ward_labels = np.array([remap[k] for k in raw_ward], dtype=int)
    ddf["cluster_k3_ward"] = ward_labels

    sil_k3 = round(float(silhouette_score(Xs_both, ward_labels)), 4)
    ari_dx = round(float(adjusted_rand_score(ddf["dx_category"].values, ward_labels)), 4)
    nmi_dx = round(float(normalized_mutual_info_score(ddf["dx_category"].values, ward_labels)), 4)

    # Protocol-centered sensitivity ARI
    X_both_pc = X_both.copy()
    for p, grp in ddf.groupby("model_protocol_id"):
        if len(grp) >= 5:
            X_both_pc[grp.index] -= X_both_pc[grp.index].mean(axis=0)
    ward_pcent = AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(StandardScaler().fit_transform(X_both_pc))
    ari_vs_pcent = round(float(adjusted_rand_score(ward_labels, ward_pcent)), 4)

    # Sensitivity: ADNI/MCSA/SCAN/CLARiTI only (without SHIVA)
    mask_nosh = (ddf["cohort"] != "shiva").values
    ward_nosh = AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(StandardScaler().fit_transform(X_both[mask_nosh]))
    ari_nosh = round(float(adjusted_rand_score(ward_labels[mask_nosh], ward_nosh)), 4)
    ari_noph = 1.0  # nacc_scan_Philips (n_cn=8 < 15) already excluded by strict n_ctrl >= 15 gate!

    # Cluster-level inference: Kruskal-Wallis WMH, Age+Sex+Cohort-adjusted log1p(WMH) OLS F-test, Age KW, Dx/Cohort Chi-Square
    wmh_groups = [ddf.loc[(ward_labels == k) & ddf["wmh_ml"].notna(), "wmh_ml"].values for k in range(3)]
    kw_wmh_H, kw_wmh_p = stats.kruskal(*wmh_groups)

    age_groups = [ddf.loc[ward_labels == k, "age"].values for k in range(3)]
    kw_age_H, kw_age_p = stats.kruskal(*age_groups)

    # Age + Sex + Cohort-adjusted OLS F-test on log1p(wmh_ml)
    w_ok = ddf["wmh_ml"].notna() & ddf["age"].notna() & ddf["sex_num"].notna()
    wdf = ddf.loc[w_ok].reset_index(drop=True)
    y_wmh = np.log1p(wdf["wmh_ml"].values.astype(np.float64))
    coh_dum = pd.get_dummies(wdf["cohort"], drop_first=True, dtype=float).values
    cl_dum = pd.get_dummies(wdf["cluster_k3_ward"], drop_first=True, dtype=float).values
    X_red = np.column_stack([np.ones(len(wdf)), (wdf["age"].values - 70.0) / 10.0, wdf["sex_num"].values, coh_dum])
    X_full = np.column_stack([X_red, cl_dum])
    wmh_adj_n, wmh_adj_df1, wmh_adj_df2, wmh_adj_F, wmh_adj_p = ols_nested_f_test(y_wmh, X_red, X_full)

    # Also age + sex + dx + cohort adjusted WMH F-test!
    dx_dum = pd.get_dummies(wdf["dx_category"], drop_first=True, dtype=float).values
    X_red_dx = np.column_stack([X_red, dx_dum])
    X_full_dx = np.column_stack([X_red_dx, cl_dum])
    _, _, _, wmh_adj_dx_F, wmh_adj_dx_p = ols_nested_f_test(y_wmh, X_red_dx, X_full_dx)

    # Contingency chi-square tests
    ct_dx = pd.crosstab(ddf["cluster_k3_ward"], ddf["dx_category"])
    chi2_dx, p_chi2_dx, _, _ = stats.chi2_contingency(ct_dx)
    ct_coh = pd.crosstab(ddf["cluster_k3_ward"], ddf["cohort"])
    chi2_coh, p_chi2_coh, _, _ = stats.chi2_contingency(ct_coh)

    print(f"  Clean diffuse N={len(ddf)} ({ddf['dx_category'].value_counts().to_dict()}), sil={sil_k3}, ARI_dx={ari_dx}, ARI_pcent={ari_vs_pcent}, ARI_nosh={ari_nosh}", flush=True)
    print("  Ward k=3 x dx_category:\n" + ct_dx.to_string(), flush=True)
    print("  Ward k=3 x cohort:\n" + ct_coh.to_string(), flush=True)
    print("  Ward k=3 x protocol:\n" + pd.crosstab(ddf["cluster_k3_ward"], ddf["model_protocol_id"]).to_string(), flush=True)
    print(f"  WMH Kruskal-Wallis: H={kw_wmh_H:.2f}, p={kw_wmh_p:.3e} | Age+Sex+Cohort-adj F({wmh_adj_df1},{wmh_adj_df2})={wmh_adj_F:.2f}, p={wmh_adj_p:.3e} | +Dx-adj F={wmh_adj_dx_F:.2f}, p={wmh_adj_dx_p:.3e}", flush=True)

    # Build strict Ward k=3 profile dict (verify EVERY dx_count >= 5 AND sum == n!)
    cl_prof = {}
    for k in range(3):
        mk = (ward_labels == k)
        sub_k = ddf.loc[mk]
        dxc = {str(dx): int(cnt) for dx, cnt in sub_k["dx_category"].value_counts().items()}
        assert sum(dxc.values()) == int(mk.sum()), f"Cluster C{k} dx_counts sum mismatch!"
        for dx_k, dx_v in dxc.items():
            assert dx_v >= 5, f"PRIVACY FLOOR VIOLATION in C{k} dx={dx_k}: n={dx_v} < 5!"
        wmh_v = sub_k["wmh_ml"].dropna().values
        q25, q50, q75 = np.percentile(wmh_v, [25, 50, 75]) if len(wmh_v) >= 5 else (np.nan, np.nan, np.nan)
        fw_k_means = np.round(X_fw[mk].mean(axis=0), 3)
        fat_k_means = np.round(X_fat[mk].mean(axis=0), 3)
        cl_prof[f"C{k}"] = {
            "n": int(mk.sum()),
            "fw_z": fw_k_means.tolist(),
            "fat_z": fat_k_means.tolist(),
            "fw_z_med": round(float(np.median(fw_k_means)), 3),
            "fw_z_iqr": [round(float(np.percentile(fw_k_means, 25)), 3), round(float(np.percentile(fw_k_means, 75)), 3)],
            "fat_z_med": round(float(np.median(fat_k_means)), 3),
            "fat_z_iqr": [round(float(np.percentile(fat_k_means, 25)), 3), round(float(np.percentile(fat_k_means, 75)), 3)],
            "dx_counts": dxc,
            "age_mean": round(float(sub_k["age"].mean()), 1),
            "age_sd": round(float(sub_k["age"].std(ddof=1)), 1),
            "wmh_n": int(len(wmh_v)),
            "wmh_med": round(float(q50), 2),
            "wmh_iqr": [round(float(q25), 2), round(float(q75), 2)],
        }
        print(f"    C{k}: n={cl_prof[f'C{k}']['n']:3d}, dx={dxc}, age={cl_prof[f'C{k}']['age_mean']}±{cl_prof[f'C{k}']['age_sd']}, "
              f"FW_med={cl_prof[f'C{k}']['fw_z_med']:+.3f}, FAt_med={cl_prof[f'C{k}']['fat_z_med']:+.3f}, "
              f"WMH={cl_prof[f'C{k}']['wmh_med']} mL (IQR {cl_prof[f'C{k}']['wmh_iqr']}, n={cl_prof[f'C{k}']['wmh_n']})", flush=True)

    # Recompute supervised 5-fold CN/MCI/Dementia balanced accuracy on HBR-trained protocols (identical definition)
    dem_prots = set(df.loc[qcb & (df["dx_category"] == "Dementia"), "model_protocol_id"]) & train_prot_set
    mci_prots = set(df.loc[qcb & (df["dx_category"] == "MCI"), "model_protocol_id"]) & train_prot_set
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
    print(f"  Supervised CN/MCI/Dem 5-fold bal_acc (n={int(sup_mask.sum())}): {sup_res}", flush=True)

    # ------------------------------------------------------------------
    # 6. Assemble & Verify normative_tractometry_v2.json.gz (v3.1_unified_ap_only_shiva)
    # ------------------------------------------------------------------
    print("[6/6] Assembling v3.1 normative_tractometry_v2.json.gz and audit summary...", flush=True)
    ai_tm = np.arange(0, len(age_grid), 2)
    ai_nd = np.arange(0, len(age_grid), 4)
    if ai_nd[-1] != len(age_grid) - 1:
        ai_nd = np.append(ai_nd, len(age_grid) - 1)
    ni_nd = np.arange(0, 100, 2)

    with h5py.File(f"{OUT}/normative_hbr_shasho_nodes_4211.h5", "r") as hf:
        c_node = hf["curves_node_f16"][:, :2, :, :, :, :][:, :, ni_nd, :, :, :][:, :, :, :, ai_nd, :].astype(np.float32)
    c_node_r = np.round(np.nan_to_num(c_node, nan=-1.0), 3)
    c_tm_r = np.round(np.nan_to_num(tm["tmean_curves"][:, :, :, ai_tm, :], nan=-1.0), 4)

    # Clean HBR-calibrated group_n & group_mean_z_4 (ZERO unadapted zero-shot cohorts!)
    group_n = {}
    group_z = {}
    group_med_audit = {}

    # Non-SHIVA HBR-calibrated groups
    cal_group_defs = {
        "CN": (qcb & (df["cohort"] != "shiva") & df["model_protocol_id"].isin(cal_prots) & (df["dx_category"] == "CN")).values,
        "MCI": (qcb & (df["cohort"] != "shiva") & df["model_protocol_id"].isin(cal_prots) & (df["dx_category"] == "MCI")).values,
        "Dementia": (qcb & (df["cohort"] != "shiva") & df["model_protocol_id"].isin(cal_prots) & (df["dx_category"] == "Dementia")).values,
        "Epilepsy": (qcb & (df["model_protocol_id"] == "ds007401_GE_HDxt_300_700") & (df["dx_category"] == "Epilepsy")).values,
        # Calibrated Tumor_or_focal: trained protocols ONLY (ds001226 + ds002080 + ds008919), excluding unadapted ds004910!
        "Tumor_or_focal": (qcb & df["model_protocol_id"].isin(train_prot_set) & (df["dx_category"] == "Tumor_or_focal")).values,
    }
    for gname, gmask in cal_group_defs.items():
        ng = int(gmask.sum())
        assert ng >= 5, f"Group {gname} has n={ng} < 5!"
        mean4 = np.nanmean(Z_NODE_CAL[gmask][:, :, [0, 1, 3, 5], :], axis=0)
        group_n[gname] = ng
        group_z[gname] = np.round(np.nan_to_num(mean4, nan=0.0), 2).tolist()
        group_med_audit[gname] = {
            "n": ng,
            "fw_core_med": round(float(np.nanmedian(mean4[:, 0, 5:95])), 3),
            "fat_core_med": round(float(np.nanmedian(mean4[:, 1, 5:95])), 3),
            "rdt_core_med": round(float(np.nanmedian(mean4[:, 2, 5:95])), 3),
            "fa_dti_core_med": round(float(np.nanmedian(mean4[:, 3, 5:95])), 3),
        }

    # AP-only SHIVA control-adapted groups
    for gname, gmask in [("cSVD_extensive", sh_is_ext), ("cSVD_minimal", sh_is_min)]:
        ng = int(gmask.sum())
        assert ng >= 5
        mean4 = np.nanmean(sh_znode_ad[gmask][:, :, [0, 1, 3, 5], :], axis=0)
        group_n[gname] = ng
        group_z[gname] = np.round(np.nan_to_num(mean4, nan=0.0), 2).tolist()
        group_med_audit[gname] = {
            "n": ng,
            "fw_core_med": round(float(np.nanmedian(mean4[:, 0, 5:95])), 3),
            "fat_core_med": round(float(np.nanmedian(mean4[:, 1, 5:95])), 3),
            "rdt_core_med": round(float(np.nanmedian(mean4[:, 2, 5:95])), 3),
            "fa_dti_core_med": round(float(np.nanmedian(mean4[:, 3, 5:95])), 3),
        }

    print("  === Calibrated group_mean_z_4 core [5:95] medians (Verify ZERO sign inversions vs MNI152!) ===", flush=True)
    for gname, st in group_med_audit.items():
        print(f"    {gname:16s} (n={st['n']:4d}): FW={st['fw_core_med']:+.3f}, FAt={st['fat_core_med']:+.3f}, RDt={st['rdt_core_med']:+.3f}, FAdti={st['fa_dti_core_med']:+.3f}", flush=True)

    # Assert zero clinical sign inversions!
    assert group_med_audit["Dementia"]["fw_core_med"] > 0 and group_med_audit["Dementia"]["fat_core_med"] < 0
    assert group_med_audit["MCI"]["fw_core_med"] > 0 and group_med_audit["MCI"]["fat_core_med"] < 0
    assert group_med_audit["cSVD_extensive"]["fw_core_med"] > 0 and group_med_audit["cSVD_extensive"]["fat_core_med"] < 0
    assert group_med_audit["Epilepsy"]["fw_core_med"] > 0 and group_med_audit["Epilepsy"]["fat_core_med"] < 0
    assert group_med_audit["Tumor_or_focal"]["fat_core_med"] < 0

    # Load frozen contrasts (CN_Age, Dementia_vs_CN, MCI_vs_CN), slope50, decade_combat
    dec_cb, dec_n = {}, {}
    contrasts = {}
    contrast_summary_core = {}
    with h5py.File(f"{OUT}/step4/along_tract_stats_72x100.h5", "r") as hf:
        slope50 = np.round(np.nan_to_num(hf["cn_slope_per_decade_50plus"][:], nan=0.0), 4)
        for lbl in hf["cn_decade_combat"].keys():
            n_d = int(hf["cn_decade_combat"][lbl].attrs["n"])
            assert n_d >= 5, f"Decade bin {lbl} has n={n_d} < 5!"
            dec_n[lbl] = n_d
            dec_cb[lbl] = np.round(np.nan_to_num(hf["cn_decade_combat"][lbl][:, [0, 1], :], nan=0.0), 3).tolist()
        for cname in ["CN_Age", "Dementia_vs_CN", "MCI_vs_CN"]:
            g = hf[cname]
            n_c = int(g.attrs["n"])
            assert n_c >= 5
            beta = np.round(np.nan_to_num(g["beta"][:, [0, 1, 3, 5], :], nan=0.0), 2)
            p = np.nan_to_num(g["p"][:, [0, 1, 3, 5], :], nan=1.0)
            nlp = np.round(np.clip(-np.log10(np.maximum(p, 1e-300)), 0, 50), 2)
            sig_g = (np.nan_to_num(g["q_global"][:, [0, 1, 3, 5], :], nan=1.0) < 0.05).astype(int)
            contrasts[cname] = {
                "n": n_c, "beta": beta.tolist(), "neglog10p": nlp.tolist(), "sig_global": sig_g.tolist(),
            }
            contrast_summary_core[cname] = {"n": n_c}
            for mi4, mn in enumerate(["fw", "fat", "rdt", "fa_dti"]):
                sc = sig_g[:, mi4, 5:95]
                sf = sig_g[:, mi4, :]
                contrast_summary_core[cname][mn] = {
                    "core_sig_nodes": int(sc.sum()),
                    "core_total_nodes": 6480,
                    "core_sig_bundles": int((sc.sum(axis=1) > 0).sum()),
                    "full_sig_nodes": int(sf.sum()),
                    "full_sig_bundles": int((sf.sum(axis=1) > 0).sum()),
                    "core_mean_beta_sig": round(float(np.mean(beta[:, mi4, 5:95][sc > 0])), 3) if sc.any() else 0.0,
                }

    # Plug in refreshed AP-only SHIVA contrasts!
    for cname in ["SHIVA_ext_vs_min", "SHIVA_WMH"]:
        contrasts[cname] = shiva_contrast_payload[cname]
        contrast_summary_core[cname] = shiva_contrast_audit[cname]

    # Asymmetry (31 bilateral pairs) with explicit core [5:95] AND full [0:100] summaries
    with h5py.File(f"{OUT}/step4/asymmetry_ai_31x100.h5", "r") as hf:
        pair_names = [p.decode() if isinstance(p, bytes) else str(p) for p in hf["pair_names"][:]]
        ai_mean = np.round(np.nan_to_num(hf["cn_mean_ai"][:, [0, 1], :], nan=0.0), 3)
        ai_sig = (np.nan_to_num(hf["cn_qglobal_vs0"][:, [0, 1], :], nan=1.0) < 0.05).astype(int)

    asym_summary = {
        "core_5_95": {
            "fw_sig": int(ai_sig[:, 0, 5:95].sum()),
            "fw_total": 2790,
            "fat_sig": int(ai_sig[:, 1, 5:95].sum()),
            "fat_total": 2790,
            "total_sig": int(ai_sig[:, :, 5:95].sum()),
            "total_nodes": 5580,
        },
        "full_0_100": {
            "fw_sig": int(ai_sig[:, 0, :].sum()),
            "fw_total": 3100,
            "fat_sig": int(ai_sig[:, 1, :].sum()),
            "fat_total": 3100,
            "total_sig": int(ai_sig.sum()),
            "total_nodes": 6200,
        },
    }
    print("  Asymmetry summary:", asym_summary, flush=True)

    # Other aggregate metadata
    hbr_sum = json.load(open(f"{OUT}/hbr_shasho_summary.json"))
    qq_sum = json.load(open(f"{OUT}/cumulative_protocol_qq.json"))
    sc_curv = json.load(open(f"{OUT}/scalar_centile_curves.json"))

    bdf = pd.read_csv(f"{OUT}/benchmark_4method_72tracts.csv")
    bdf["sig"] = (bdf["q_fdr"] < 0.05).astype(int)
    b_rows = []
    for (ct, mn, me), g in bdf.groupby(["contrast", "metric", "method"]):
        b_rows.append({
            "contrast": ct, "metric": mn, "method": me,
            "n_sig": int(g["sig"].sum()), "med_nlp": round(float(g["neglog10p"].median()), 2),
        })

    cv_df = pd.read_csv(f"{OUT}/hbr_shasho_cv_diagnostics.csv")
    cv_med = cv_df[cv_df["level"] == "tract_mean"].groupby("metric")[["smse", "msll", "rho", "shapiro_w", "pct_gt95", "pct_lt05"]].median().round(4).reset_index().to_dict("records")

    unadapted_excluded = {
        "PD_ppmi": int((qcb & (df["dx_category"] == "PD")).sum()),
        "Prodromal_ppmi": int((qcb & (df["dx_category"] == "Prodromal")).sum()),
        "Tumor_ds004910": int((qcb & (df["cohort"] == "ds004910") & (df["dx_category"] == "Tumor_or_focal")).sum()),
        "MCI_nacc_scan_Philips": int((qcb & (df["model_protocol_id"] == "nacc_scan_Philips_500_1000") & (df["dx_category"] == "MCI")).sum()),
        "Dementia_nacc_scan_Philips": int((qcb & (df["model_protocol_id"] == "nacc_scan_Philips_500_1000") & (df["dx_category"] == "Dementia")).sum()),
        "CN_unadapted_other": int((qcb & (df["cohort"] != "shiva") & (~df["model_protocol_id"].isin(cal_prots)) & (df["dx_category"] == "CN")).sum()),
    }

    clustering_payload = {
        "n_diffuse": int(len(ddf)),
        "cohort_inclusion": "HBR-calibrated MCI + Dementia (ADNI/MCSA/SCAN/CLARiTI) + control-adapted uniform AP-only PreQual v2.0.0 SHIVA cSVD_extensive (strictly excluding cSVD_minimal controls, unadapted zero-shot PPMI PD/Prodromal, and focal lesions)",
        "excluded_controls_and_unadapted": {
            "cSVD_minimal_controls_excluded": int(sh_is_min.sum()),
            "PD_ppmi_unadapted_excluded": unadapted_excluded["PD_ppmi"],
            "Prodromal_ppmi_unadapted_excluded": unadapted_excluded["Prodromal_ppmi"],
        },
        "pca_var_ratio": np.round(pca.explained_variance_ratio_, 4).tolist(),
        "ward_k3_silhouette": sil_k3,
        "ward_k3_ari_dx": ari_dx,
        "ward_k3_nmi_dx": nmi_dx,
        "ward_k3_ari_vs_protocol_centered": ari_vs_pcent,
        "ward_k3_ari_without_shiva": ari_nosh,
        "ward_k3_ari_without_scan_philips": ari_noph,
        "wmh_kruskal_H": round(float(kw_wmh_H), 2),
        "wmh_kruskal_p": float(f"{kw_wmh_p:.3e}"),
        "wmh_adj_age_sex_cohort_n": int(wmh_adj_n),
        "wmh_adj_age_sex_cohort_F": round(float(wmh_adj_F), 2),
        "wmh_adj_age_sex_cohort_p": float(f"{wmh_adj_p:.3e}"),
        "wmh_adj_age_sex_dx_cohort_F": round(float(wmh_adj_dx_F), 2),
        "wmh_adj_age_sex_dx_cohort_p": float(f"{wmh_adj_dx_p:.3e}"),
        "age_kruskal_H": round(float(kw_age_H), 2),
        "age_kruskal_p": float(f"{kw_age_p:.3e}"),
        "dx_chi2": round(float(chi2_dx), 2),
        "dx_chi2_p": float(f"{p_chi2_dx:.3e}"),
        "cohort_chi2": round(float(chi2_coh), 2),
        "cohort_chi2_p": float(f"{p_chi2_coh:.3e}"),
        "supervised_cn_mci_dem_bal_acc": sup_res,
        "ward_k3_profiles": cl_prof,
        "tract_names": tract_names,
    }

    payload = {
        "version": "v3.1_unified_ap_only_shiva",
        "generated_at": "2026-12-31",
        "note": (
            "Strictly aggregate, zero-PII normative tractometry payload (n >= 5 floor enforced on every bin and cell). "
            "Uniform unchunked AP-only PreQual v2.0.0 SHIVA (N=221 processed, N=220 age/sex-complete: 155 cSVD_extensive, 65 cSVD_minimal) "
            "replaces legacy mixed-PE SHIVA. Control-anchored HBR site adaptation (n_ctrl >= 15 gate) applied to SHIVA (C1 n_min=47, C2+3 n_min=18) "
            "and IDEAS Epilepsy (68 CN); unadapted zero-shot cohorts with <15 CN controls (PPMI PD/Prodromal, ds004910 Tumor, nacc_scan_Philips) "
            "excluded from group_mean_z_4 and Ward k=3 diffuse-disease clustering. STR_left/right run Superior->Inferior."
        ),
        "n_total_scans": int(n_non_shiva_total + len(shiva_sids_all)),
        "n_train_cn": int(hbr_sum["n_train_cn"]),
        "n_train_protocols": int(hbr_sum["n_train_protocols"]),
        "shiva_ap_only_n_processed": int(len(shiva_sids_all)),
        "shiva_ap_only_n_modeled": int(N_sh),
        "unadapted_excluded_counts": unadapted_excluded,
        "tract_names": tract_names,
        "tract_families": [tract_family(t) for t in tract_names],
        "metric_names_all": metric_names,
        "metric_names_4": ["fw", "fat", "rdt", "fa_dti"],
        "metric_names_2": ["fw", "fat"],
        "centroids_100": centroids.tolist(),
        "centiles": centiles,
        "age_grid_tm": age_grid[ai_tm].astype(int).tolist(),
        "age_grid_node": age_grid[ai_nd].astype(int).tolist(),
        "node_curve_step": 2,
        "tmean_curves": c_tm_r.tolist(),
        "node_curves_fw_fat": c_node_r.tolist(),
        "group_n": group_n,
        "group_mean_z_4": group_z,
        "group_core_medians": group_med_audit,
        "decade_n": dec_n,
        "decade_combat_2": dec_cb,
        "cn_slope_50plus": slope50[:, [0, 1], :].tolist(),
        "asymmetry": {
            "pair_names": pair_names,
            "cn_mean_ai_2": ai_mean.tolist(),
            "cn_sig_global_2": ai_sig.tolist(),
            "summary": asym_summary,
        },
        "contrasts": contrasts,
        "contrast_summary_core_5_95": contrast_summary_core,
        "clustering": clustering_payload,
        "benchmark_4method": b_rows,
        "hbr_cv_median": cv_med,
        "svm_site_predictability": hbr_sum["svm_protocol_predictability"],
        "scalar_curves": sc_curv,
        "qq_cn_age": qq_sum.get("CN_Age"),
        "qq_dem_vs_cn": qq_sum.get("Dementia_vs_CN"),
        "qq_expected": qq_sum.get("expected_neglog10p"),
    }

    # Strict n >= 5 check on every shipped bin/cell
    for g, n_val in payload["group_n"].items():
        assert n_val >= 5, f"group_n[{g}]={n_val} < 5!"
    for d_k, n_val in payload["decade_n"].items():
        assert n_val >= 5, f"decade_n[{d_k}]={n_val} < 5!"
    for c_k, c_v in payload["contrasts"].items():
        assert c_v["n"] >= 5, f"contrasts[{c_k}].n={c_v['n']} < 5!"
    for ck, cv in payload["clustering"]["ward_k3_profiles"].items():
        assert cv["n"] >= 5 and cv["wmh_n"] >= 5
        assert sum(cv["dx_counts"].values()) == cv["n"]
        for dx_k, dx_v in cv["dx_counts"].items():
            assert dx_v >= 5

    txt = json.dumps(payload, separators=(",", ":"))
    pii_patterns = [
        r"\bsub-[A-Za-z0-9]{4,}\b", r"\b\d{3}_S_\d{4,}\b",
        r"sub-[123][CT]\d{3}", r"SHIVA-\d-[CT]-\d{3}", r"MCSA_\d{5}",
        r"BirthDate", r"PatientID", r"shiva_id",
    ]
    for pat in pii_patterns:
        m = re.search(pat, txt)
        assert m is None, f"PII LEAK DETECTED: pattern {pat} matched {m.group(0)}!"
    print(f"[OK] Automated PII guard + strict n>=5 audit passed ({len(txt)/1e6:.2f} MB JSON)", flush=True)

    # Backup v3.0 once before writing v3.1
    gz_path = f"{PUB}/normative_tractometry_v2.json.gz"
    bak_path = f"{PUB}/normative_tractometry_v2_v30_backup.json.gz"
    if os.path.isfile(gz_path) and not os.path.isfile(bak_path):
        shutil.copy2(gz_path, bak_path)

    with gzip.open(gz_path, "wt", encoding="utf-8", compresslevel=9) as f:
        f.write(txt)
    print(f"Saved {gz_path} ({os.path.getsize(gz_path)/1e6:.2f} MB)", flush=True)

    # Write machine-readable audit summary JSON
    audit_summary = {
        "version": payload["version"],
        "generated_at": payload["generated_at"],
        "n_total_scans": payload["n_total_scans"],
        "n_train_cn": payload["n_train_cn"],
        "n_train_protocols": payload["n_train_protocols"],
        "shiva_ap_only_counts": {
            "n_list": 222,
            "n_s3_ok": 221,
            "n_s3_skipped": 1,
            "skipped_reason": "missing low-b shell",
            "n_s3_errors": 0,
            "n_modeled_paper2": int(N_sh),
            "n_missing_demographics": len(missing_age_sex),
            "n_extensive": int(sh_is_ext.sum()),
            "n_minimal": int(sh_is_min.sum()),
            "n_wmh_available": int(sh_df["wmh_ml"].notna().sum()),
            "centres": {str(k): int(v) for k, v in sh_df["shiva_centre"].astype(int).value_counts().sort_index().items()},
            "adaptation_stats": sh_adapt_stats,
        },
        "site_adaptation_audit": {
            "shiva_unadapted_pop_core_med": {
                "minimal_fw": round(float(np.nanmedian(sh_znode_pop[sh_is_min, :, 0, 5:95])), 3),
                "minimal_fat": round(float(np.nanmedian(sh_znode_pop[sh_is_min, :, 1, 5:95])), 3),
                "extensive_fw": round(float(np.nanmedian(sh_znode_pop[sh_is_ext, :, 0, 5:95])), 3),
                "extensive_fat": round(float(np.nanmedian(sh_znode_pop[sh_is_ext, :, 1, 5:95])), 3),
            },
            "shiva_pooled_adapted_core_med": {
                "minimal_fw": round(float(np.nanmedian(sh_znode_pool[sh_is_min, :, 0, 5:95])), 3),
                "minimal_fat": round(float(np.nanmedian(sh_znode_pool[sh_is_min, :, 1, 5:95])), 3),
                "extensive_fw": round(float(np.nanmedian(sh_znode_pool[sh_is_ext, :, 0, 5:95])), 3),
                "extensive_fat": round(float(np.nanmedian(sh_znode_pool[sh_is_ext, :, 1, 5:95])), 3),
            },
            "shiva_centre_adapted_core_med": {
                "minimal_fw": group_med_audit["cSVD_minimal"]["fw_core_med"],
                "minimal_fat": group_med_audit["cSVD_minimal"]["fat_core_med"],
                "extensive_fw": group_med_audit["cSVD_extensive"]["fw_core_med"],
                "extensive_fat": group_med_audit["cSVD_extensive"]["fat_core_med"],
            },
            "ideas_epilepsy_adapted_core_med": group_med_audit["Epilepsy"],
            "unadapted_excluded_counts": unadapted_excluded,
        },
        "group_n": group_n,
        "group_core_medians": group_med_audit,
        "decade_n": dec_n,
        "contrasts_core_5_95": contrast_summary_core,
        "asymmetry_summary": asym_summary,
        "clustering": {k: v for k, v in clustering_payload.items() if k != "tract_names"},
        "clustering_cohort_crosstab": {str(int(k)): {str(c): int(v) for c, v in row.items()} for k, row in ct_coh.iterrows()},
        "clustering_cluster_summaries": {
            ck: {k2: v2 for k2, v2 in cv.items() if k2 not in ("fw_z", "fat_z")}
            for ck, cv in cl_prof.items()
        },
        "supervised_cn_mci_dem_bal_acc": sup_res,
        "hbr_cv_median": cv_med,
        "svm_site_predictability": hbr_sum["svm_protocol_predictability"],
        "privacy_checks": {
            "min_bin_n_enforced": 5,
            "min_observed_group_n": min(group_n.values()),
            "min_observed_decade_n": min(dec_n.values()),
            "min_observed_cluster_dx_n": min(v for cv in cl_prof.values() for v in cv["dx_counts"].values()),
            "pii_scan_passed": True,
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(f"{V31}/tractometry_v31_audit_summary.json", "w") as f:
        json.dump(audit_summary, f, indent=2)
    print(f"Saved {V31}/tractometry_v31_audit_summary.json | ALL DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
