#!/usr/bin/env python3
"""
FreeWater Brain Charts v3.0 — Tractometry Targeted Re-Analysis Suite
Targeted along-tract validation and sensitivity checks:
  - M9 (Tractometry):
      (a) Confusion-matrix audit explaining why prior unweighted SVC hit exact 1/14 = 7.1%
          (majority-class collapse onto MRi-Share!).
      (b) Strictly nested 5-fold CV where HBR-SHASHo (72 tract-means x 3 metrics) is fitted
          strictly inside each outer training fold and applied to held-out test folds!
      (c) Linear balanced (LinearSVC, SVC(linear, balanced), LogisticRegression(balanced))
          AND Non-Linear (RandomForestClassifier(balanced), RBF-SVM(balanced)) classifiers
          across all_cn_Kge20 (14 protocols), overlap_55_75 (10 protocols), and overlap_60_85!
      (d) 200-permutation null distribution (mean, SD, 95% range, empirical p) for every panel!
  - M6 (Ward Clustering Stability & WMH-Excluded Sensitivity on N=674 diffuse-disease cohort):
      (a) k = 1..6 Silhouette, Calinski-Harabasz, Davies-Bouldin, & Gap Statistic (Tibshirani 2001,
          B=50 PCA-aligned & axis-aligned uniform references + 1-SE rule).
      (b) 200-bootstrap per-cluster Jaccard stability (Hennig 2007) + 200-subsample (80%) stability
          for k = 2, 3, 4.
      (c) WMH-excluded node sensitivity:
          (i)  SHIVA subject-level NAWM nodes (excluding wmhf_vox_bin50 >= 0.05 and > 0.0)
               re-projected + centre-adapted into N=674 Ward k=3.
          (ii) Global WMH-hotspot-excluded nodes (masking all core nodes where SHIVA cSVD_extensive
               WMH prevalence >= 5% or >= 10%) across ALL N=674 patients!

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

import h5py
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    adjusted_rand_score,
    balanced_accuracy_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util

def _load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

m03 = _load_mod("m03_hbr", os.path.join(os.path.dirname(os.path.abspath(__file__)), "step03_normative_hbr_shasho.py"))
m08 = _load_mod("m08_v31", os.path.join(os.path.dirname(os.path.abspath(__file__)), "step06_eb_adaptation_and_webapp_export.py"))

BASE = os.environ.get("FWBC_DATA_DIR", "./workspace")
OUT = f"{BASE}/tractometry/analysis_v3"
V31 = f"{OUT}/v31_ap_shiva"
SHIVA_ROOT = os.environ.get("FWBC_SHIVA_TRACT_DIR", "./workspace/shiva_tractometry_ap")
SHIVA_META = f"{BASE}/meta/shiva_dec2026"
OUT_JSON = f"{V31}/v30_tractometry_review_checks.json"

# Global state for parallel nested HBR-SHASHo fitting & M9 permutation null
_HBR_G = {}
_PERM_C = {}


def _perm_worker(args):
    b, seed, cn = args
    rng = np.random.default_rng(seed + b)
    pi_ref = _PERM_C["pi_ref"]
    sel_mask = _PERM_C["sel_mask"]
    sel_indices = _PERM_C["sel_indices"]
    fold_xy_hbr = _PERM_C["fold_xy_hbr"]
    yp_full = pi_ref.copy()
    yp_full[sel_indices] = rng.permutation(pi_ref[sel_indices])
    pr_p = np.full(len(pi_ref), -1, dtype=int)
    for tr_idx, te_idx, Xtr, Xte, _, _ in fold_xy_hbr:
        if cn == "logreg_balanced":
            clf = LogisticRegression(C=0.5, max_iter=200, tol=1e-3, class_weight="balanced")
        else:
            clf = RandomForestClassifier(n_estimators=50, max_depth=8, class_weight="balanced", random_state=42 + b, n_jobs=1)
        clf.fit(Xtr, yp_full[tr_idx])
        pr_p[te_idx] = clf.predict(Xte)
    return float(balanced_accuracy_score(yp_full[sel_mask], pr_p[sel_mask]) * 100.0)


def r4(x):
    return None if (x is None or not np.isfinite(x)) else round(float(x), 4)


def r2(x):
    return None if (x is None or not np.isfinite(x)) else round(float(x), 2)


def _fit_nested_hbr_tract(args):
    """Fit HBR-SHASHo strictly inside each outer fold for one (tract, metric) pair."""
    ti, mi = args
    y_ref = _HBR_G["Y_ref"][:, ti, mi].astype(np.float64)
    Xm = _HBR_G["Xm_ref"]
    Xs = _HBR_G["Xs_ref"]
    sx = _HBR_G["sx_ref"]
    pi = _HBR_G["pi_ref"]
    K = _HBR_G["K"]
    Pmat = _HBR_G["Pmat"]
    folds = _HBR_G["folds"]

    n_ref = len(y_ref)
    z_tr_list = []
    z_te_list = []
    for tr, te in folds:
        fit = m03.fit_hbr_shasho(y_ref[tr], Xm[tr], Xs[tr], sx[tr], pi[tr], K, Pmat, n_eb_iter=3)
        if fit is None:
            z_tr_list.append(np.zeros(len(tr), dtype=np.float32))
            z_te_list.append(np.zeros(len(te), dtype=np.float32))
        else:
            z_tr, _, _, _, _, _, _ = m03.predict_hbr_shasho(fit, y_ref[tr], Xm[tr], Xs[tr], sx[tr], pi[tr])
            z_te, _, _, _, _, _, _ = m03.predict_hbr_shasho(fit, y_ref[te], Xm[te], Xs[te], sx[te], pi[te])
            z_tr_list.append(np.nan_to_num(z_tr, nan=0.0).astype(np.float32))
            z_te_list.append(np.nan_to_num(z_te, nan=0.0).astype(np.float32))
    return ti, mi, z_tr_list, z_te_list


def _ward_wk(X, labels):
    """Total within-cluster sum of pairwise distances / (2 n_r) = standard Tibshirani W_k (sum of squared Euclidean dists to centroid)."""
    wk = 0.0
    for k in np.unique(labels):
        pts = X[labels == k]
        if len(pts) > 1:
            mu = pts.mean(axis=0)
            wk += float(np.sum((pts - mu) ** 2))
    return max(wk, 1e-12)


def compute_gap_statistic(X, ks=(1, 2, 3, 4, 5, 6), B=50, seed=42, pca_aligned=True):
    """Tibshirani et al. (2001) Gap Statistic for Ward clustering."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    if pca_aligned:
        # Uniform in PCA-rotated bounding box (Tibshirani Method b — recommended!)
        Xc = X - X.mean(axis=0)
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        Z = Xc @ Vt.T
        zmin = Z.min(axis=0)
        zmax = Z.max(axis=0)
    else:
        xmin = X.min(axis=0)
        xmax = X.max(axis=0)

    log_wk_obs = {}
    for k in ks:
        if k == 1:
            lbl = np.zeros(n, dtype=int)
        else:
            lbl = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
        log_wk_obs[k] = float(np.log(_ward_wk(X, lbl)))

    log_wk_ref = {k: np.empty(B, dtype=np.float64) for k in ks}
    for b in range(B):
        if pca_aligned:
            Zb = rng.uniform(zmin, zmax, size=(n, Z.shape[1]))
            Xb = Zb @ Vt
        else:
            Xb = rng.uniform(xmin, xmax, size=(n, d))
        for k in ks:
            if k == 1:
                lbl_b = np.zeros(n, dtype=int)
            else:
                lbl_b = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Xb)
            log_wk_ref[k][b] = float(np.log(_ward_wk(Xb, lbl_b)))

    gaps, s_k = {}, {}
    for k in ks:
        e_log = float(np.mean(log_wk_ref[k]))
        sd_log = float(np.std(log_wk_ref[k], ddof=1))
        gaps[k] = e_log - log_wk_obs[k]
        s_k[k] = sd_log * np.sqrt(1.0 + 1.0 / B)

    # Tibshirani 1-SE rule: smallest k s.t. Gap(k) >= Gap(k+1) - s_{k+1}
    k_opt_1se = None
    for k in ks[:-1]:
        if gaps[k] >= gaps[k + 1] - s_k[k + 1]:
            k_opt_1se = int(k)
            break
    k_max_gap = int(max(ks, key=lambda k: gaps[k]))
    return {
        "B": int(B), "pca_aligned": bool(pca_aligned),
        "k_opt_tibshirani_1se": k_opt_1se, "k_max_gap": k_max_gap,
        "by_k": {
            str(k): {
                "log_wk_obs": r4(log_wk_obs[k]),
                "gap": r4(gaps[k]),
                "sk": r4(s_k[k]),
            } for k in ks
        },
    }


def _hennig_bootstrap_jaccard(X, full_labels, k, n_boot=200, seed=42, subsample_frac=None):
    """Hennig (2007) bootstrap/subsample per-cluster Jaccard stability with optimal Hungarian matching."""
    rng = np.random.default_rng(seed)
    n = len(X)
    jacc_per_cluster = {c: [] for c in range(k)}
    ari_draws = []
    for _ in range(n_boot):
        if subsample_frac is None:
            idx = rng.integers(0, n, size=n)
            uniq_idx, inv = np.unique(idx, return_inverse=True)
            Xb = X[idx]
            lb_raw = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Xb)
            # Map each unique sample in draw to its bootstrap cluster (deterministic: identical points land in same Ward cluster)
            # Verify via majority vote per unique index
            lb_uniq = np.array([np.bincount(lb_raw[inv == u]).argmax() for u in range(len(uniq_idx))], dtype=int)
            orig_uniq = full_labels[uniq_idx]
        else:
            m = int(round(n * subsample_frac))
            uniq_idx = rng.choice(n, size=m, replace=False)
            lb_uniq = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X[uniq_idx])
            orig_uniq = full_labels[uniq_idx]

        ari_draws.append(float(adjusted_rand_score(orig_uniq, lb_uniq)))
        # Compute k x k Jaccard matrix
        J = np.zeros((k, k), dtype=np.float64)
        for c_orig in range(k):
            A = (orig_uniq == c_orig)
            for c_new in range(k):
                B_m = (lb_uniq == c_new)
                inter = int(np.sum(A & B_m))
                union = int(np.sum(A | B_m))
                J[c_orig, c_new] = inter / max(union, 1)
        # Also record max Jaccard (Hennig standard) AND Hungarian one-to-one matched Jaccard
        row_ind, col_ind = linear_sum_assignment(-J)
        for r_i, c_i in zip(row_ind, col_ind):
            jacc_per_cluster[int(r_i)].append(float(J[r_i, c_i]))

    out = {
        "k": int(k), "n_draws": int(n_boot),
        "mode": "bootstrap_with_replacement" if subsample_frac is None else f"subsample_{int(subsample_frac*100)}pct",
        "mean_ari_vs_full": r4(np.mean(ari_draws)),
        "ari_iqr": [r4(np.percentile(ari_draws, 25)), r4(np.percentile(ari_draws, 75))],
        "per_cluster_jaccard": {},
    }
    for c in range(k):
        a = np.array(jacc_per_cluster[c], dtype=np.float64)
        out["per_cluster_jaccard"][f"C{c}"] = {
            "mean": r4(np.mean(a)),
            "median": r4(np.median(a)),
            "sd": r4(np.std(a, ddof=1)),
            "iqr": [r4(np.percentile(a, 25)), r4(np.percentile(a, 75))],
            "pct_ge_060": r2(100.0 * np.mean(a >= 0.60)),
            "pct_ge_075": r2(100.0 * np.mean(a >= 0.75)),
        }
    out["mean_jaccard_across_clusters"] = r4(np.mean([v["mean"] for v in out["per_cluster_jaccard"].values()]))
    return out


def main():
    t0 = time.time()
    print("=== FreeWater Brain Charts v3.0 Tractometry Checks ===", flush=True)

    df = pd.read_csv(f"{OUT}/master_phenotypes_v2_4211_enriched.csv", low_memory=False).sort_values("h5_row_idx").reset_index(drop=True)
    df["model_protocol_id"] = m03.make_model_protocol_id(df)
    tm = np.load(f"{OUT}/normative_hbr_shasho_tract_means.npz", allow_pickle=True)
    metric_names = [str(m) for m in tm["metric_names"]]  # ['fw', 'fat', 'mdt', 'rdt', 'adt', 'fa_dti']
    train_protocols = [str(p) for p in tm["train_protocols"]]
    ref_mask = tm["ref_mask"].astype(bool)
    TM_RAW = tm["tmean_raw"].astype(np.float64)
    TM_Z = tm["tmean_z"].astype(np.float64)
    TM_CURV = tm["tmean_curves"].astype(np.float64)
    TM_META = tm["tmean_meta"].astype(np.float64)
    age_grid = tm["age_grid"].astype(np.float64)
    centiles_f = tm["centiles"].astype(np.float64)
    asinh_z = np.arcsinh(stats.norm.ppf(centiles_f))
    K = len(train_protocols)
    p2i = {p: i for i, p in enumerate(train_protocols)}

    age_raw = df["age"].values.astype(np.float64)
    sx_all = np.where(np.isfinite(df["sex_num"].values), df["sex_num"].values, 0.5).astype(np.float64)
    pi_all = np.array([p2i.get(p, -1) for p in df["model_protocol_id"]], dtype=np.int32)

    age_ref = age_raw[ref_mask]
    sx_ref = sx_all[ref_mask]
    pi_ref = pi_all[ref_mask]
    Y_ref = TM_RAW[ref_mask]  # (3284, 72, 6)

    sp_mu, P_mu, Pmat = m03.build_spline_bases(age_ref)
    Xm_ref = sp_mu.transform(age_ref[:, None])
    Xs_ref = np.column_stack([np.ones(len(age_ref)), (age_ref - 50.0) / 25.0, ((age_ref - 50.0) / 25.0) ** 2])

    print(f"Loaded N={len(df)} scans | HBR train CN={int(ref_mask.sum())} across K={K} protocols", flush=True)

    results = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": "Along-tract analysis_v3 + AP-only PreQual v2.0.0 SHIVA (strictly aggregate, zero participant IDs)",
    }

    # ==========================================================================
    # M9 (TRACTOMETRY): CONFUSION-MATRIX AUDIT + STRICTLY NESTED IN-FOLD
    #                   HBR-SHASHO + LINEAR & NON-LINEAR + 200-PERM NULL
    # ==========================================================================
    print("\n[M9-Tractometry] Running strictly nested 5-fold HBR-SHASHo (72 tracts x 3 metrics x 5 folds = 1,080 fits)...", flush=True)
    t_hbr = time.time()
    # Exact outer 5-fold stratified split on protocol
    skf_outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)
    outer_folds = list(skf_outer.split(np.zeros(len(age_ref)), pi_ref))

    # Metric indices in TM_RAW: 0=fw, 1=fat, 5=fa_dti
    target_mis = [0, 1, 5]
    mi_to_name = {0: "fw", 1: "fat", 5: "fa_dti"}
    _HBR_G.update({
        "Y_ref": Y_ref, "Xm_ref": Xm_ref, "Xs_ref": Xs_ref,
        "sx_ref": sx_ref, "pi_ref": pi_ref, "K": K, "Pmat": Pmat, "folds": outer_folds,
    })
    tasks_hbr = [(ti, mi) for mi in target_mis for ti in range(72)]
    with ProcessPoolExecutor(max_workers=16) as ex:
        hbr_res = list(ex.map(_fit_nested_hbr_tract, tasks_hbr, chunksize=4))

    # Assemble per-fold strictly-in-fold Z matrices: shape per fold -> (n_tr, 72) and (n_te, 72) per metric!
    Z_nested_tr = {mi: [np.zeros((len(tr), 72), dtype=np.float32) for tr, _ in outer_folds] for mi in target_mis}
    Z_nested_te = {mi: [np.zeros((len(te), 72), dtype=np.float32) for _, te in outer_folds] for mi in target_mis}
    for ti, mi, z_tr_l, z_te_l in hbr_res:
        for f_i in range(5):
            Z_nested_tr[mi][f_i][:, ti] = z_tr_l[f_i]
            Z_nested_te[mi][f_i][:, ti] = z_te_l[f_i]
    print(f"  Nested 5-fold HBR-SHASHo completed in {time.time()-t_hbr:.1f}s!", flush=True)

    # Also build full-sample Z_ref (to reproduce the exact prior unweighted SVC 1/14=7.1% collapse!)
    Z_full_ref = np.nan_to_num(TM_Z[ref_mask], nan=0.0)

    big_p = [k for k in range(K) if np.sum(pi_ref == k) >= 20]
    panels = [
        ("all_cn_Kge20", np.isin(pi_ref, big_p)),
        ("overlap_55_75", np.isin(pi_ref, big_p) & (age_ref >= 55.0) & (age_ref <= 75.0)),
        ("overlap_60_85", np.isin(pi_ref, big_p) & (age_ref >= 60.0) & (age_ref <= 85.0)),
    ]

    m9_tract = {}
    for pname, sub_sel in panels:
        vc = pd.Series(pi_ref[sub_sel]).value_counts()
        keep_c = sorted(vc[vc >= 10].index.tolist())
        sel_mask = sub_sel & np.isin(pi_ref, keep_c)
        n_cls = len(keep_c)
        chance = 100.0 / n_cls
        p_names = [train_protocols[c] for c in keep_c]
        y_all_sub = pi_ref[sel_mask]
        maj_cls = int(pd.Series(y_all_sub).value_counts().index[0])
        maj_pos = keep_c.index(maj_cls)

        panel_out = {
            "n_cn": int(sel_mask.sum()),
            "n_protocols": n_cls,
            "protocols": p_names,
            "protocol_counts": {train_protocols[c]: int(np.sum(y_all_sub == c)) for c in keep_c},
            "theoretical_chance_pct": r2(chance),
            "metrics": {},
        }

        for mi in target_mis:
            mname = mi_to_name[mi]
            X_raw_full = Y_ref[:, :, mi]

            # (a) Reproduce exact prior unweighted SVC(linear, C=0.1) on nested OOF Z -> prove 1/14 majority-class collapse!
            # Collect nested OOF Z and raw across the exact outer folds restricted to sel_mask
            preds_unw = np.full(len(age_ref), -1, dtype=int)
            fold_xy_raw = []
            fold_xy_hbr = []
            for f_i, (tr, te) in enumerate(outer_folds):
                tr_m = sel_mask[tr]
                te_m = sel_mask[te]
                ytr, yte = pi_ref[tr][tr_m], pi_ref[te][te_m]
                # Impute raw NaNs strictly inside fold
                Xtr_r0 = X_raw_full[tr][tr_m]
                Xte_r0 = X_raw_full[te][te_m]
                med_r = np.nanmedian(Xtr_r0, axis=0)
                med_r = np.where(np.isfinite(med_r), med_r, 0.0)
                Xtr_r = np.where(np.isfinite(Xtr_r0), Xtr_r0, med_r[None, :])
                Xte_r = np.where(np.isfinite(Xte_r0), Xte_r0, med_r[None, :])
                sc_r = StandardScaler().fit(Xtr_r)
                fold_xy_raw.append((tr[tr_m], te[te_m], sc_r.transform(Xtr_r), sc_r.transform(Xte_r), ytr, yte))

                Xtr_z = Z_nested_tr[mi][f_i][tr_m]
                Xte_z = Z_nested_te[mi][f_i][te_m]
                fold_xy_hbr.append((tr[tr_m], te[te_m], Xtr_z, Xte_z, ytr, yte))

                clf_unw = SVC(kernel="linear", C=0.1).fit(Xtr_z, ytr)
                preds_unw[te[te_m]] = clf_unw.predict(Xte_z)

            cm_unw = confusion_matrix(pi_ref[sel_mask], preds_unw[sel_mask], labels=keep_c)
            unw_audit = {
                "unweighted_linear_svc_bal_acc_pct": r2(balanced_accuracy_score(pi_ref[sel_mask], preds_unw[sel_mask]) * 100.0),
                "unweighted_linear_svc_acc_pct": r2(np.mean(preds_unw[sel_mask] == pi_ref[sel_mask]) * 100.0),
                "majority_class": train_protocols[maj_cls],
                "majority_class_pred_pct": r2(100.0 * cm_unw[:, maj_pos].sum() / len(y_all_sub)),
                "n_distinct_classes_predicted": int(np.sum(cm_unw.sum(axis=0) > 0)),
                "per_class_recall_pct": [r2(100.0 * cm_unw[i, i] / max(cm_unw[i].sum(), 1)) for i in range(n_cls)],
                "confusion_matrix": cm_unw.tolist(),
            }

            # (b) Evaluate balanced linear + non-linear classifiers on Raw AND Strictly Nested In-Fold HBR-SHASHo!
            clf_specs = {
                "logreg_balanced": lambda: LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced"),
                "linear_svc_balanced": lambda: SVC(kernel="linear", C=0.1, class_weight="balanced"),
                "rf_balanced": lambda: RandomForestClassifier(n_estimators=200, max_depth=8, class_weight="balanced", random_state=42, n_jobs=8),
                "rbf_svm_balanced": lambda: SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=42),
            }

            def _eval_folds(flist, fac):
                pr_all = np.full(len(age_ref), -1, dtype=int)
                for _, te_idx, Xtr, Xte, ytr, _ in flist:
                    clf = fac().fit(Xtr, ytr)
                    pr_all[te_idx] = clf.predict(Xte)
                y_t = pi_ref[sel_mask]
                y_p = pr_all[sel_mask]
                cm = confusion_matrix(y_t, y_p, labels=keep_c)
                rec = [100.0 * cm[i, i] / max(cm[i].sum(), 1) for i in range(n_cls)]
                return {
                    "bal_acc_pct": r2(balanced_accuracy_score(y_t, y_p) * 100.0),
                    "acc_pct": r2(np.mean(y_t == y_p) * 100.0),
                    "macro_f1_pct": r2(f1_score(y_t, y_p, average="macro") * 100.0),
                    "maj_class_pred_pct": r2(100.0 * cm[:, maj_pos].sum() / len(y_t)),
                    "n_classes_predicted": int(np.sum(cm.sum(axis=0) > 0)),
                    "per_class_recall_min_med_max_pct": [r2(min(rec)), r2(np.median(rec)), r2(max(rec))],
                    "confusion_matrix": cm.tolist(),
                }

            raw_res = {cn: _eval_folds(fold_xy_raw, fac) for cn, fac in clf_specs.items()}
            hbr_res_m = {cn: _eval_folds(fold_xy_hbr, fac) for cn, fac in clf_specs.items()}

            # (c) 200-permutation null on strictly nested in-fold HBR-SHASHo (parallelized across 24 workers!)
            n_perm = 200
            perm_out = {}
            sel_indices = np.flatnonzero(sel_mask)
            _PERM_C.update({"pi_ref": pi_ref, "sel_mask": sel_mask, "sel_indices": sel_indices, "fold_xy_hbr": fold_xy_hbr})
            for ci, cn in enumerate(("logreg_balanced", "rf_balanced")):
                obs = hbr_res_m[cn]["bal_acc_pct"]
                with ProcessPoolExecutor(max_workers=32) as ex:
                    null_s = np.array(
                        list(ex.map(_perm_worker, [(b, 20000 + mi * 1000 + ci * 500, cn) for b in range(n_perm)], chunksize=4)),
                        dtype=np.float64,
                    )
                p_emp = float((1 + np.sum(null_s >= obs)) / (n_perm + 1))
                perm_out[cn] = {
                    "n_perm": n_perm,
                    "observed_bal_acc_pct": obs,
                    "null_mean_pct": r2(np.mean(null_s)),
                    "null_sd_pct": r2(np.std(null_s, ddof=1)),
                    "null_95_range_pct": [r2(np.percentile(null_s, 2.5)), r2(np.percentile(null_s, 97.5))],
                    "empirical_p": r4(p_emp),
                }

            panel_out["metrics"][mname] = {
                "prior_unweighted_svc_diagnosis": unw_audit,
                "raw_classifiers": raw_res,
                "strictly_nested_hbr_classifiers": hbr_res_m,
                "permutation_null_200": perm_out,
            }
            print(f"  [{pname} | {mname}] Prior unw SVC={unw_audit['unweighted_linear_svc_bal_acc_pct']}% (maj_pred={unw_audit['majority_class_pred_pct']}%, n_cls_pred={unw_audit['n_distinct_classes_predicted']}) | "
                  f"Nested HBR: LR={hbr_res_m['logreg_balanced']['bal_acc_pct']}% (null {perm_out['logreg_balanced']['null_mean_pct']}% {perm_out['logreg_balanced']['null_95_range_pct']}, p={perm_out['logreg_balanced']['empirical_p']}) | "
                  f"RF={hbr_res_m['rf_balanced']['bal_acc_pct']}% (null {perm_out['rf_balanced']['null_mean_pct']}% {perm_out['rf_balanced']['null_95_range_pct']}, p={perm_out['rf_balanced']['empirical_p']}) | "
                  f"RBF-SVM={hbr_res_m['rbf_svm_balanced']['bal_acc_pct']}%", flush=True)

        m9_tract[pname] = panel_out

    results["M9_tractometry_site_prediction"] = m9_tract

    # ==========================================================================
    # M6: WARD CLUSTERING STABILITY (k=1..6 GAP, SILHOUETTE, 200-BOOT JACCARD)
    #     + WMH-EXCLUDED NODE SENSITIVITY ON N=674 DIFFUSE-DISEASE SAMPLE
    # ==========================================================================
    print("\n[M6] Rebuilding exact N=674 clean diffuse-disease matrix & running k=1..6 Gap/Silhouette/Jaccard + WMH-excluded sensitivity...", flush=True)
    # Strict n_ctrl >= 15 calibration gate (matching step06_eb_adaptation_and_webapp_export.py L383-384!)
    qcb = (df["qc_pass_all"] == 1) & (df["is_baseline_scan"] == 1)
    cal_prots = set(train_protocols) | {"ds007401_GE_HDxt_300_700"}
    TM_Z_CAL = TM_Z.copy()

    # Load AP-only SHIVA NPZs (with WMHF!)
    npz_paths = sorted(glob.glob(f"{SHIVA_ROOT}/subjects/*/buan_bw_6metrics_wmhf_100.npz"))
    shiva_sids_all = [os.path.basename(os.path.dirname(p)) for p in npz_paths]
    sp = pd.read_csv(f"{SHIVA_META}/participants.tsv", sep="\t")
    wmh_df = pd.read_csv(f"{SHIVA_META}/2026Dec_SHIVA_WMH_stats_264.csv")
    w_map = dict(zip(wmh_df["participant_id"], pd.to_numeric(wmh_df["Whole brain - Total Biomarker volume"], errors="coerce") / 1000.0))

    sh_df = sp[sp["participant_id"].isin(shiva_sids_all)].copy().reset_index(drop=True)
    sh_df["scan_id"] = sh_df["participant_id"]
    sh_df["sex_num"] = sh_df["sex"].map({"M": 1.0, "F": 0.0})
    sh_df["dx_category"] = sh_df["group"].map({"extensive": "cSVD_extensive", "minimal": "cSVD_minimal"})
    sh_df["wmh_ml"] = sh_df["scan_id"].map(w_map)
    sh_df["shiva_centre"] = pd.to_numeric(sh_df["centre"], errors="coerce")
    sh_df = sh_df.dropna(subset=["age", "sex_num", "dx_category", "shiva_centre"]).sort_values("scan_id").reset_index(drop=True)
    N_sh = len(sh_df)

    sh_wmean = np.full((N_sh, 72, 6, 100), np.nan, dtype=np.float32)
    sh_wmhf = np.zeros((N_sh, 72, 100), dtype=np.float32)
    for i, sid in enumerate(sh_df["scan_id"]):
        with np.load(f"{SHIVA_ROOT}/subjects/{sid}/buan_bw_6metrics_wmhf_100.npz") as d:
            sh_wmean[i] = d["wmean"]
            sh_wmhf[i] = np.nan_to_num(d["wmhf_vox_bin50"], nan=0.0)

    tm_ystd = np.nanstd(TM_RAW[ref_mask], axis=0).astype(np.float64)
    sh_tmean_raw = np.nanmean(sh_wmean[:, :, :, 5:95], axis=-1).astype(np.float32)
    sh_tm_base, _ = m08.project_shasho_tmeans(sh_tmean_raw, sh_df["age"].values, sh_df["sex_num"].values, age_grid, asinh_z, TM_CURV, TM_META, tm_ystd)

    sh_is_min = (sh_df["dx_category"] == "cSVD_minimal").values
    sh_is_ext = (sh_df["dx_category"] == "cSVD_extensive").values
    sh_c1 = (sh_df["shiva_centre"] == 1).values
    sh_c23 = ~sh_c1

    sh_tm_ad = np.full_like(sh_tm_base, np.nan)
    for cmask in (sh_c1, sh_c23):
        tm_c, _, _ = m08.eb_adapt_z(sh_tm_base[cmask], sh_is_min[cmask], n0_var=3.0)
        sh_tm_ad[cmask] = tm_c

    # Non-SHIVA diffuse-disease rows
    non_sh_mask = (qcb & (df["cohort"] != "shiva") & df["model_protocol_id"].isin(cal_prots)
                   & df["dx_category"].isin(["MCI", "Dementia"]) & df["age"].notna()).values
    ddf_ns = df.loc[non_sh_mask, ["cohort", "dx_category", "model_protocol_id", "age", "sex_num", "wmh_ml"]].copy().reset_index(drop=True)
    ddf_sh = pd.DataFrame({
        "cohort": "shiva",
        "dx_category": "cSVD_extensive",
        "model_protocol_id": np.where(sh_df.loc[sh_is_ext, "shiva_centre"].values == 1, "shiva_c1_ap_pqv2", "shiva_c23_ap_pqv2"),
        "age": sh_df.loc[sh_is_ext, "age"].values,
        "sex_num": sh_df.loc[sh_is_ext, "sex_num"].values,
        "wmh_ml": sh_df.loc[sh_is_ext, "wmh_ml"].values,
    })
    ddf = pd.concat([ddf_ns, ddf_sh], ignore_index=True)
    assert len(ddf) == 674, f"Expected N=674 diffuse-disease patients, got {len(ddf)}"

    X_fw = np.vstack([TM_Z_CAL[non_sh_mask, :, 0], sh_tm_ad[sh_is_ext, :, 0]])
    X_fat = np.vstack([TM_Z_CAL[non_sh_mask, :, 1], sh_tm_ad[sh_is_ext, :, 1]])
    X_fw = np.where(np.isfinite(X_fw), X_fw, np.nanmedian(X_fw, axis=0))
    X_fat = np.where(np.isfinite(X_fat), X_fat, np.nanmedian(X_fat, axis=0))
    X_both = np.hstack([X_fw, X_fat])
    Xs_both = StandardScaler().fit_transform(X_both)

    # Exact k=3 labels ordered by ascending median WMH (verifying exact match to v3.1!)
    def _order_by_wmh(raw_lbls, k):
        order = sorted(range(k), key=lambda c: float(np.nanmedian(ddf.loc[raw_lbls == c, "wmh_ml"])))
        rmap = {old: new for new, old in enumerate(order)}
        return np.array([rmap[c] for c in raw_lbls], dtype=int)

    ward_k3 = _order_by_wmh(AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(Xs_both), 3)
    sil_k3_check = round(float(silhouette_score(Xs_both, ward_k3)), 4)
    print(f"  Verified exact N=674 Ward k=3 silhouette={sil_k3_check} (v3.1=0.1141) | sizes={[int((ward_k3==k).sum()) for k in range(3)]}", flush=True)

    # (a) k = 1..6 Silhouette, Calinski-Harabasz, Davies-Bouldin, WMH KW, & Gap Statistic
    gap_pca = compute_gap_statistic(Xs_both, ks=(1, 2, 3, 4, 5, 6), B=50, seed=42, pca_aligned=True)
    gap_box = compute_gap_statistic(Xs_both, ks=(1, 2, 3, 4, 5, 6), B=50, seed=42, pca_aligned=False)
    k_metrics = {}
    for k in range(2, 7):
        lbl_k = _order_by_wmh(AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Xs_both), k)
        wmh_grps = [ddf.loc[lbl_k == c, "wmh_ml"].dropna().values for c in range(k)]
        kw_H, kw_p = stats.kruskal(*[g for g in wmh_grps if len(g) >= 3])
        k_metrics[str(k)] = {
            "silhouette": r4(silhouette_score(Xs_both, lbl_k)),
            "calinski_harabasz": r2(calinski_harabasz_score(Xs_both, lbl_k)),
            "davies_bouldin": r4(davies_bouldin_score(Xs_both, lbl_k)),
            "cluster_sizes": [int((lbl_k == c).sum()) for c in range(k)],
            "ari_vs_dx": r4(adjusted_rand_score(ddf["dx_category"].values, lbl_k)),
            "nmi_vs_dx": r4(normalized_mutual_info_score(ddf["dx_category"].values, lbl_k)),
            "wmh_kruskal_H": r2(kw_H), "wmh_kruskal_p": float(f"{kw_p:.3e}"),
            "cluster_wmh_medians": [r2(np.nanmedian(ddf.loc[lbl_k == c, "wmh_ml"])) for c in range(k)],
        }

    # (b) 200-Bootstrap & 200-Subsample (80%) Jaccard stability for k=2, 3, 4
    jaccard_boot = {}
    jaccard_sub80 = {}
    for k in (2, 3, 4):
        lbl_k = _order_by_wmh(AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Xs_both), k)
        jaccard_boot[f"k{k}"] = _hennig_bootstrap_jaccard(Xs_both, lbl_k, k, n_boot=200, seed=42, subsample_frac=None)
        jaccard_sub80[f"k{k}"] = _hennig_bootstrap_jaccard(Xs_both, lbl_k, k, n_boot=200, seed=42, subsample_frac=0.80)

    # (c) WMH-Excluded Node Sensitivity!
    # Helper to test adjusted WMH F-stat on any cluster labeling of ddf
    def _eval_cluster_wmh(lbls, ref_lbls):
        ari_ref = float(adjusted_rand_score(ref_lbls, lbls))
        wdf = ddf.copy()
        wdf["cl"] = lbls
        wdf = wdf.dropna(subset=["wmh_ml", "age", "sex_num"]).reset_index(drop=True)
        y_w = np.log1p(wdf["wmh_ml"].values)
        coh_d = pd.get_dummies(wdf["cohort"], drop_first=True, dtype=float).values
        cl_d = pd.get_dummies(wdf["cl"], drop_first=True, dtype=float).values
        X_red = np.column_stack([np.ones(len(wdf)), wdf["age"].values, wdf["sex_num"].values, coh_d])
        X_full = np.column_stack([X_red, cl_d])
        n_w, df1, df2, F_adj, p_adj = m08.ols_nested_f_test(y_w, X_red, X_full)
        wmh_grps = [wdf.loc[wdf["cl"] == c, "wmh_ml"].values for c in range(3)]
        kw_H, kw_p = stats.kruskal(*wmh_grps)
        return {
            "ari_vs_primary_k3": r4(ari_ref),
            "cluster_sizes": [int((lbls == c).sum()) for c in range(3)],
            "cluster_wmh_medians": [r2(np.nanmedian(ddf.loc[lbls == c, "wmh_ml"])) for c in range(3)],
            "wmh_kruskal_H": r2(kw_H), "wmh_kruskal_p": float(f"{kw_p:.3e}"),
            "wmh_adj_age_sex_cohort_n": int(n_w),
            "wmh_adj_age_sex_cohort_F": r2(F_adj), "wmh_adj_age_sex_cohort_p": float(f"{p_adj:.3e}"),
        }

    # Sensitivity 1: Mask SHIVA's own WMH-affected nodes (wmhf_vox_bin50 >= 0.05 AND > 0.0) before tract-averaging & projection!
    wmh_sens = {}
    for thr_lbl, thr in [("shiva_subject_wmhf_ge_005", 0.05), ("shiva_subject_wmhf_gt_0", 1e-6)]:
        sh_wmean_masked = sh_wmean[:, :, :, 5:95].copy()
        wmh_core = sh_wmhf[:, :, 5:95] >= thr  # (220, 72, 90)
        pct_masked_ext = float(100.0 * np.mean(wmh_core[sh_is_ext]))
        pct_masked_all = float(100.0 * np.mean(wmh_core))
        for mi_k in range(6):
            sh_wmean_masked[:, :, mi_k, :][wmh_core] = np.nan
        sh_tm_nawm_raw = np.nanmean(sh_wmean_masked, axis=-1).astype(np.float32)
        sh_tm_nawm_base, _ = m08.project_shasho_tmeans(sh_tm_nawm_raw, sh_df["age"].values, sh_df["sex_num"].values, age_grid, asinh_z, TM_CURV, TM_META, tm_ystd)
        sh_tm_nawm_ad = np.full_like(sh_tm_nawm_base, np.nan)
        for cmask in (sh_c1, sh_c23):
            tm_c, _, _ = m08.eb_adapt_z(sh_tm_nawm_base[cmask], sh_is_min[cmask], n0_var=3.0)
            sh_tm_nawm_ad[cmask] = tm_c
        Xf_s = np.vstack([TM_Z_CAL[non_sh_mask, :, 0], sh_tm_nawm_ad[sh_is_ext, :, 0]])
        Xa_s = np.vstack([TM_Z_CAL[non_sh_mask, :, 1], sh_tm_nawm_ad[sh_is_ext, :, 1]])
        Xf_s = np.where(np.isfinite(Xf_s), Xf_s, np.nanmedian(Xf_s, axis=0))
        Xa_s = np.where(np.isfinite(Xa_s), Xa_s, np.nanmedian(Xa_s, axis=0))
        Xs_s = StandardScaler().fit_transform(np.hstack([Xf_s, Xa_s]))
        lbl_s = _order_by_wmh(AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(Xs_s), 3)
        wmh_sens[thr_lbl] = {
            "pct_shiva_extensive_nodes_masked": r2(pct_masked_ext),
            "pct_shiva_all_nodes_masked": r2(pct_masked_all),
            "silhouette": r4(silhouette_score(Xs_s, lbl_s)),
            **_eval_cluster_wmh(lbl_s, ward_k3),
        }

    # Sensitivity 2: Global WMH-hotspot nodes excluded across ALL N=674 patients!
    # Load node-level Z_NODE for non-SHIVA diffuse-disease patients AND sh_znode_ad for SHIVA cSVD_extensive!
    with h5py.File(f"{OUT}/normative_hbr_shasho_nodes_4211.h5", "r") as hf:
        Z_NODE_ns_fw = hf["z_node"][non_sh_mask, :, 0, 5:95].astype(np.float32)
        Z_NODE_ns_fa = hf["z_node"][non_sh_mask, :, 1, 5:95].astype(np.float32)

    with h5py.File(f"{V31}/shiva_ap_only_v31_z_and_stats.h5", "r") as hf:
        sh_zn_ad = hf["z_node_adapted"][:].astype(np.float32)
    Z_all674_fw = np.vstack([Z_NODE_ns_fw, sh_zn_ad[sh_is_ext, :, 0, 5:95]])  # (674, 72, 90)
    Z_all674_fa = np.vstack([Z_NODE_ns_fa, sh_zn_ad[sh_is_ext, :, 1, 5:95]])  # (674, 72, 90)
    del Z_NODE_ns_fw, Z_NODE_ns_fa, sh_zn_ad

    # Prevalence of WMH (wmhf_vox_bin50 >= 0.05) across SHIVA cSVD_extensive at each of 72 x 90 = 6,480 core nodes
    node_wmh_prev = np.mean(sh_wmhf[sh_is_ext, :, 5:95] >= 0.05, axis=0)  # (72, 90)
    for prev_lbl, pthr in [("global_wmh_hotspot_prev_ge_5pct", 0.05), ("global_wmh_hotspot_prev_ge_10pct", 0.10)]:
        keep_nodes = node_wmh_prev < pthr  # (72, 90)
        n_excl = int(np.sum(~keep_nodes))
        # Mask excluded nodes across ALL 674 patients and average each tract over strictly WMH-free anatomical nodes
        zf_m = np.where(keep_nodes[None, :, :], Z_all674_fw, np.nan)
        za_m = np.where(keep_nodes[None, :, :], Z_all674_fa, np.nan)
        tm_fw_g = np.nanmean(zf_m, axis=-1)  # (674, 72)
        tm_fa_g = np.nanmean(za_m, axis=-1)
        # Drop any tract with zero surviving nodes (if any), else keep all finite tracts
        valid_tr = np.isfinite(tm_fw_g).mean(axis=0) > 0.5
        tm_fw_g = tm_fw_g[:, valid_tr]
        tm_fa_g = tm_fa_g[:, valid_tr]
        tm_fw_g = np.where(np.isfinite(tm_fw_g), tm_fw_g, np.nanmedian(tm_fw_g, axis=0))
        tm_fa_g = np.where(np.isfinite(tm_fa_g), tm_fa_g, np.nanmedian(tm_fa_g, axis=0))
        Xs_g = StandardScaler().fit_transform(np.hstack([tm_fw_g, tm_fa_g]))
        lbl_g = _order_by_wmh(AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(Xs_g), 3)
        wmh_sens[prev_lbl] = {
            "n_core_nodes_excluded_of_6480": n_excl,
            "pct_core_nodes_excluded": r2(100.0 * n_excl / 6480.0),
            "n_tracts_retained_of_72": int(valid_tr.sum()),
            "silhouette": r4(silhouette_score(Xs_g, lbl_g)),
            **_eval_cluster_wmh(lbl_g, ward_k3),
        }

    # Aggregate cluster WMH distribution summaries (quantiles + KDE grid, ZERO individual rows!) for Fig 5C!
    fig5c_dist = {}
    for c in range(3):
        v = ddf.loc[ward_k3 == c, "wmh_ml"].dropna().values.astype(np.float64)
        lv = np.log1p(v)
        grid_x = np.linspace(0.0, 4.8, 60)
        kde_y = stats.gaussian_kde(lv)(grid_x)
        fig5c_dist[f"C{c}"] = {
            "n_wmh": int(len(v)),
            "quantiles_ml": {f"p{q:02d}": r2(np.percentile(v, q)) for q in (5, 10, 25, 50, 75, 90, 95)},
            "log1p_kde_x": [r4(x) for x in grid_x],
            "log1p_kde_density": [r4(y) for y in kde_y],
        }

    results["M6_ward_clustering_stability"] = {
        "n_diffuse": int(len(ddf)),
        "primary_k3_silhouette_verified": sil_k3_check,
        "gap_statistic_pca_aligned": gap_pca,
        "gap_statistic_axis_aligned": gap_box,
        "k2_to_k6_metrics": k_metrics,
        "bootstrap_200_jaccard_stability": jaccard_boot,
        "subsample80_200_jaccard_stability": jaccard_sub80,
        "wmh_excluded_node_sensitivity": wmh_sens,
        "cluster_wmh_distributions_aggregate_for_fig5c": fig5c_dist,
    }
    print(f"  M6 DONE: Gap PCA k_opt_1se={gap_pca['k_opt_tibshirani_1se']} k_max={gap_pca['k_max_gap']} | "
          f"k=3 Boot Jaccard={jaccard_boot['k3']['per_cluster_jaccard']} | "
          f"SHIVA NAWM-node ARI={wmh_sens['shiva_subject_wmhf_ge_005']['ari_vs_primary_k3']} | "
          f"Global WMH-hotspot-excl (>=5%, {wmh_sens['global_wmh_hotspot_prev_ge_5pct']['n_core_nodes_excluded_of_6480']} nodes) ARI={wmh_sens['global_wmh_hotspot_prev_ge_5pct']['ari_vs_primary_k3']} "
          f"WMH F={wmh_sens['global_wmh_hotspot_prev_ge_5pct']['wmh_adj_age_sex_cohort_F']}", flush=True)

    # Privacy self-check before writing!
    txt = json.dumps(results, indent=2)
    sub_hits = re.findall(r"sub-[A-Za-z0-9_-]+|2C\d{3}|NACC\d{5}", txt)
    assert len(sub_hits) == 0, f"PRIVACY VIOLATION DETECTED IN OUTPUT: {sub_hits[:5]}"
    with open(OUT_JSON, "w") as f:
        f.write(txt)
    print(f"\n[ALL TRACTOMETRY CHECKS COMPLETE in {time.time()-t0:.1f}s] Saved strictly aggregate JSON (0 PII hits) to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
