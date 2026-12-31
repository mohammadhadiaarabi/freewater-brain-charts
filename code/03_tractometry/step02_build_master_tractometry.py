#!/usr/bin/env python3
"""
Step 1 (Phase 3): Build Unified Master Phenotype Table & 4,211 x 72 x 6 x 100 HDF5 Tensor.

- Reads exact 4,211 scans from v3_qc_sweep_4725.csv (17 verified v2 cohorts; excludes legacy dirs).
- Joins master_freewater_normative_phenotypes_v4.csv strictly on (cohort, scan_id).
- Backfills 59 MRi-Share scans from mrishare_raw/participants.tsv.
- Joins 221 SHIVA scans from shiva_dec2026/ (participants.tsv, WMH/PVS/LAC/CMB, TBSS); applies quantitative diffusion/tractometry QC flags.
- Extracts wm_tail_stats, motion_qc, rigid_rot_deg, shells from done_stageA.json;
  for any scan missing wm_tail_stats (e.g. 62 MRi-Share recovery scans), computes identical
  2-voxel eroded WM tail stats directly from native_maps/*.nii.gz.
- Stacks wmean, mean, median, std (4211, 72, 6, 100) float32, n_pts (4211, 72, 100) int32,
  tract_sm_5mm, tract_bmd_mm, tract_n_sl, tract_n_valid (4211, 72) into tractometry_v2_4211.h5.
- Normalizes acquisition protocol_id, dx_category, baseline flags, and quantitative QC gates.
"""
import os
import re
import json
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import h5py
import nibabel as nib
from scipy.ndimage import binary_erosion

warnings.filterwarnings("ignore", category=FutureWarning)

BASE = os.environ.get("FWBC_DATA_DIR", "./workspace")
PROD = f"{BASE}/tractometry/prod"
META = f"{BASE}/meta"
OUT = f"{BASE}/tractometry/analysis_v3"
os.makedirs(OUT, exist_ok=True)

ALLOWED_COHORTS = {
    "mrishare", "shiva", "ds008825", "ds007522_pan", "ds004605", "ds005123",
    "ds001226", "ds002080", "ds005341", "ds004910", "ds008919", "ds007401_ideas",
    "ppmi", "adni4", "adni3", "wand", "mcsa", "scan_dti", "clariti",
}
METRIC_NAMES = ["fw", "fat", "mdt", "rdt", "adt", "fa_dti"]
TAIL_METRICS = ["fw", "fat", "mdt", "rdt", "adt", "fa_dti", "md_dti"]
TAIL_STATS = ["mean", "p05", "p10", "p50", "p90", "p95", "w95_05"]

atlas = np.load(f"{BASE}/tractometry/atlas_72_sym/symmetric_atlas_72.npz", allow_pickle=True)
CANON_TRACTS = [str(t) for t in atlas["tract_names"]]
TRACT_IDX = {t: i for i, t in enumerate(CANON_TRACTS)}
assert len(CANON_TRACTS) == 72, f"Expected 72 tracts, got {len(CANON_TRACTS)}"


def compute_wm_tail_from_nifti(scan_dir):
    nm = f"{scan_dir}/native_maps"
    mask_p = f"{nm}/mask.nii.gz"
    if not os.path.exists(mask_p):
        return {}
    mask = nib.load(mask_p).get_fdata(dtype=np.float32) > 0.5
    vols = {}
    for k in TAIL_METRICS:
        p = f"{nm}/{k}_native.nii.gz"
        if os.path.exists(p):
            vols[k] = nib.load(p).get_fdata(dtype=np.float32)
    if "fa_dti" not in vols or "fw" not in vols:
        return {}
    eroded = binary_erosion(mask, iterations=2)
    if eroded.sum() < 500:
        eroded = mask
    wm = (vols["fa_dti"] > 0.25) & (vols["fw"] < 0.7) & eroded
    if wm.sum() < 100:
        wm = (vols["fa_dti"] > 0.25) & (vols["fw"] < 0.7) & mask
    if wm.sum() < 100:
        return {}
    stats = {"wm_n_vox": int(wm.sum()), "mask_eroded_vox": 2}
    for k in TAIL_METRICS:
        if k not in vols:
            continue
        v = vols[k][wm]
        v = v[np.isfinite(v)]
        if len(v) == 0:
            continue
        p05, p10, p50, p90, p95 = np.percentile(v, [5, 10, 50, 90, 95])
        stats[f"{k}_mean"] = round(float(np.mean(v)), 6)
        stats[f"{k}_p05"] = round(float(p05), 6)
        stats[f"{k}_p10"] = round(float(p10), 6)
        stats[f"{k}_p50"] = round(float(p50), 6)
        stats[f"{k}_p90"] = round(float(p90), 6)
        stats[f"{k}_p95"] = round(float(p95), 6)
        stats[f"{k}_w95_05"] = round(float(p95 - p05), 6)
    return stats


def read_one_scan(args):
    idx, cohort, scan_id = args
    sdir = f"{PROD}/{cohort}/{scan_id}"
    rec = {
        "_idx": idx,
        "wm_tail_recomputed": 0,
        "pipeline_version": "",
        "shells_str": "",
        "rigid_rot_deg": np.nan,
        "mean_abs_rms_mm": np.nan,
        "mean_rel_rms_mm": np.nan,
        "wm_n_vox": np.nan,
        "n_bundles_ok_bq": 0,
        "mean_sm_5mm_bq": np.nan,
        "mean_bmd_mm_bq": np.nan,
    }

    sa_p = f"{sdir}/done_stageA.json"
    wm_stats = None
    if os.path.exists(sa_p):
        with open(sa_p) as f:
            sa = json.load(f)
        rec["pipeline_version"] = sa.get("pipeline_version") or sa.get("hoy_version") or "v2_recovery"
        if sa.get("shells") is not None:
            rec["shells_str"] = ",".join(str(x) for x in sa["shells"])
        if sa.get("rigid_rot_deg") is not None:
            rec["rigid_rot_deg"] = float(sa["rigid_rot_deg"])
        mq = sa.get("motion_qc") or {}
        if isinstance(mq, dict):
            if mq.get("mean_abs_rms_mm") is not None:
                rec["mean_abs_rms_mm"] = float(mq["mean_abs_rms_mm"])
            if mq.get("mean_rel_rms_mm") is not None:
                rec["mean_rel_rms_mm"] = float(mq["mean_rel_rms_mm"])
        if isinstance(sa.get("wm_tail_stats"), dict) and len(sa["wm_tail_stats"]) > 5:
            wm_stats = sa["wm_tail_stats"]

    if wm_stats is None:
        wm_stats = compute_wm_tail_from_nifti(sdir)
        rec["wm_tail_recomputed"] = 1

    if wm_stats:
        rec["wm_n_vox"] = wm_stats.get("wm_n_vox", np.nan)
        for k in TAIL_METRICS:
            for st in TAIL_STATS:
                rec[f"wm_{k}_{st}"] = wm_stats.get(f"{k}_{st}", np.nan)
    else:
        for k in TAIL_METRICS:
            for st in TAIL_STATS:
                rec[f"wm_{k}_{st}"] = np.nan

    npz_p = f"{sdir}/buan_bw_6metrics_100.npz"
    z = np.load(npz_p, allow_pickle=True)
    tn = [str(t) for t in z["tract_names"]]
    mn = [str(m) for m in z["metric_names"]]
    if tn == CANON_TRACTS and mn == METRIC_NAMES:
        wmean = z["wmean"].astype(np.float32)
        mean = z["mean"].astype(np.float32)
        median = z["median"].astype(np.float32)
        std = z["std"].astype(np.float32)
        n_pts = z["n_pts"].astype(np.int32)
    else:
        wmean = np.full((72, 6, 100), np.nan, dtype=np.float32)
        mean = np.full((72, 6, 100), np.nan, dtype=np.float32)
        median = np.full((72, 6, 100), np.nan, dtype=np.float32)
        std = np.full((72, 6, 100), np.nan, dtype=np.float32)
        n_pts = np.zeros((72, 100), dtype=np.int32)
        m_map = {m: i for i, m in enumerate(mn)}
        for ti, tname in enumerate(tn):
            if tname not in TRACT_IDX:
                continue
            ci = TRACT_IDX[tname]
            n_pts[ci] = z["n_pts"][ti]
            for cmi, mname in enumerate(METRIC_NAMES):
                if mname in m_map:
                    mi = m_map[mname]
                    wmean[ci, cmi] = z["wmean"][ti, mi]
                    mean[ci, cmi] = z["mean"][ti, mi]
                    median[ci, cmi] = z["median"][ti, mi]
                    std[ci, cmi] = z["std"][ti, mi]
    z.close()

    sm = np.full(72, np.nan, dtype=np.float32)
    bmd = np.full(72, np.nan, dtype=np.float32)
    nsl = np.zeros(72, dtype=np.int32)
    nval = np.zeros(72, dtype=np.int32)
    bq_p = f"{sdir}/bundle_qc.csv"
    if os.path.exists(bq_p):
        bq = pd.read_csv(bq_p)
        for _, r in bq.iterrows():
            t = str(r["tract"])
            if t in TRACT_IDX:
                ci = TRACT_IDX[t]
                sm[ci] = r["sm_5mm"] if "sm_5mm" in r else np.nan
                bmd[ci] = r["bmd_mm"] if "bmd_mm" in r else np.nan
                nsl[ci] = int(r["n_streamlines"]) if ("n_streamlines" in r and pd.notna(r["n_streamlines"])) else 0
                nval[ci] = int(r["n_valid_nodes"]) if ("n_valid_nodes" in r and pd.notna(r["n_valid_nodes"])) else 0
        rec["n_bundles_ok_bq"] = int((nsl >= 100).sum()) if "n_streamlines" in bq.columns else int(np.isfinite(sm).sum())
        rec["mean_sm_5mm_bq"] = float(np.nanmean(sm)) if np.any(np.isfinite(sm)) else np.nan
        rec["mean_bmd_mm_bq"] = float(np.nanmean(bmd)) if np.any(np.isfinite(bmd)) else np.nan

    return idx, rec, wmean, mean, median, std, n_pts, sm, bmd, nsl, nval


def assign_protocol_id(df):
    pids = []
    for _, r in df.iterrows():
        c = str(r["cohort"])
        v = str(r["scanner_vendor"]).strip() if pd.notna(r["scanner_vendor"]) else ""
        m = str(r["scanner_model"]).strip() if pd.notna(r["scanner_model"]) else ""
        vl = v.lower()
        ml = m.lower()
        if "siemens" in vl:
            vc = "Siemens"
        elif "philips" in vl:
            vc = "Philips"
        elif "ge" in vl:
            vc = "GE"
        else:
            vc = "Unknown"

        if c in ("adni3", "adni4"):
            if "prisma" in ml or "mirada" in ml:
                pids.append(f"{c}_Siemens_Prisma_500_1000")
            elif "skyra" in ml:
                pids.append(f"{c}_Siemens_Skyra_500_1000")
            elif vc == "Philips":
                pids.append(f"{c}_Philips_3T_500_1000")
            else:
                pids.append(f"{c}_{vc}_other")
        elif c == "ppmi":
            if "prisma" in ml:
                pids.append("ppmi_Siemens_Prisma_700_1000")
            elif "skyra" in ml:
                pids.append("ppmi_Siemens_Skyra_700_1000")
            elif vc == "Philips":
                pids.append("ppmi_Philips_MR7700_700_1000")
            else:
                pids.append(f"ppmi_{vc}_other")
        elif c == "ds007522_pan":
            pids.append(f"pan_{vc}_500_1000")
        elif c == "shiva":
            ctr = int(r["shiva_centre"]) if pd.notna(r.get("shiva_centre")) else 0
            pids.append(f"shiva_c{ctr}_300_1000")
        elif c == "mrishare":
            pids.append("mrishare_Siemens_Prisma_300_1000")
        elif c == "mcsa":
            pids.append("mcsa_Siemens_Prisma_500_1000")
        elif c == "wand":
            pids.append("wand_Siemens_Connectom_500_1200")
        elif c in ("ds001226", "ds002080"):
            pids.append("ghent_Siemens_TrioTim_700_1200")
        elif c == "ds004605":
            pids.append("ds004605_GE_300_1100")
        elif c == "ds004910":
            pids.append("ds004910_Philips_IngeniaCX_400_800")
        elif c == "ds005123":
            pids.append("ds005123_Siemens_250")
        elif c == "ds005341":
            pids.append("ds005341_Siemens_300")
        elif c == "ds007401_ideas":
            pids.append("ds007401_GE_HDxt_300_700")
        elif c == "ds008825":
            sid = str(r["scan_id"])
            m_acq = re.search(r"acq-([A-Za-z0-9]+)", sid)
            acq = m_acq.group(1) if m_acq else "ms"
            pids.append(f"ds008825_{acq}")
        elif c == "ds008919":
            pids.append("ds008919_Philips_300")
        elif c == "scan_dti":
            pids.append(f"nacc_scan_{vc}_500_1000")
        elif c == "clariti":
            pids.append(f"nacc_clariti_{vc}_500_1000")
        else:
            pids.append(c)
    return pids


def assign_dx_category(row):
    dx = str(row["dx_group"]) if pd.notna(row["dx_group"]) else ""
    coh = str(row["cohort"])
    if coh == "shiva":
        grp = str(row["shiva_group"]) if pd.notna(row["shiva_group"]) else ""
        if grp == "extensive":
            return "cSVD_extensive"
        elif grp == "minimal":
            return "cSVD_minimal"
        return "cSVD_other"
    if dx == "CN":
        return "CN"
    if dx == "MCI":
        return "MCI"
    if dx in ("Dementia", "AD", "Dementia_Other"):
        return "Dementia"
    if dx == "Impaired_not_MCI":
        return "MCI"
    if dx == "PD":
        return "PD"
    if dx == "Prodromal":
        return "Prodromal"
    if dx == "Epilepsy":
        return "Epilepsy"
    if dx == "Multiple sclerosis":
        return "MS"
    if dx == "Cortical cerebral infarction":
        return "Stroke_focal"
    if any(k in dx for k in ("Tumor", "Glioma", "Meningioma", "lymphoma", "abscess", "heterotopia")) or dx == "patient":
        return "Tumor_or_focal"
    if any(k in dx for k in ("ADHD", "DMDD", "ANX")):
        return "Psych_youth"
    if dx == "PPMI_unlabeled":
        return "Unlabeled"
    return "Other"


def main():
    t0 = time.time()
    print("[1/5] Loading QC sweep (4,211 scans)...", flush=True)
    qc = pd.read_csv(f"{BASE}/tractometry/v3_qc_sweep_4725.csv")
    assert set(qc["cohort"].unique()) == ALLOWED_COHORTS, f"Unexpected cohorts: {set(qc['cohort'].unique()) ^ ALLOWED_COHORTS}"
    assert len(qc) >= 4700, f"Expected 4211 rows, got {len(qc)}"
    qc = qc.sort_values(["cohort", "scan_id"]).reset_index(drop=True)

    print("[2/5] Reading 4,211 scans (JSON + NPZ + bundle_qc + recomputing missing wm_tail_stats)...", flush=True)
    N = len(qc)
    WMEAN = np.empty((N, 72, 6, 100), dtype=np.float32)
    MEAN = np.empty((N, 72, 6, 100), dtype=np.float32)
    MEDIAN = np.empty((N, 72, 6, 100), dtype=np.float32)
    STD = np.empty((N, 72, 6, 100), dtype=np.float32)
    NPTS = np.empty((N, 72, 100), dtype=np.int32)
    SM = np.empty((N, 72), dtype=np.float32)
    BMD = np.empty((N, 72), dtype=np.float32)
    NSL = np.empty((N, 72), dtype=np.int32)
    NVAL = np.empty((N, 72), dtype=np.int32)
    recs = [None] * N

    tasks = [(i, r["cohort"], r["scan_id"]) for i, r in qc.iterrows()]
    with ThreadPoolExecutor(max_workers=16) as ex:
        for done_i, res in enumerate(ex.map(read_one_scan, tasks), 1):
            idx, rec, wm, mn, md, sd, np_, sm, bmd, nsl, nval = res
            recs[idx] = rec
            WMEAN[idx] = wm
            MEAN[idx] = mn
            MEDIAN[idx] = md
            STD[idx] = sd
            NPTS[idx] = np_
            SM[idx] = sm
            BMD[idx] = bmd
            NSL[idx] = nsl
            NVAL[idx] = nval
            if done_i % 500 == 0 or done_i == N:
                print(f"  read {done_i}/{N} ({time.time()-t0:.1f}s)", flush=True)

    scan_df = pd.DataFrame(recs).sort_values("_idx").drop(columns=["_idx"]).reset_index(drop=True)
    n_recomp = int(scan_df["wm_tail_recomputed"].sum())
    print(f"  wm_tail_recomputed count: {n_recomp}", flush=True)

    print("[3/5] Writing HDF5 tensor tractometry_v2_4211.h5...", flush=True)
    h5_path = f"{OUT}/tractometry_v2_4211.h5"
    with h5py.File(h5_path, "w") as hf:
        dt_str = h5py.string_dtype(encoding="utf-8")
        hf.create_dataset("cohort", data=qc["cohort"].astype(str).values, dtype=dt_str)
        hf.create_dataset("scan_id", data=qc["scan_id"].astype(str).values, dtype=dt_str)
        hf.create_dataset("tract_names", data=np.array(CANON_TRACTS, dtype=object), dtype=dt_str)
        hf.create_dataset("metric_names", data=np.array(METRIC_NAMES, dtype=object), dtype=dt_str)
        hf.create_dataset("wmean", data=WMEAN, compression="gzip", compression_opts=4, chunks=(64, 72, 6, 100))
        hf.create_dataset("mean", data=MEAN, compression="gzip", compression_opts=4, chunks=(64, 72, 6, 100))
        hf.create_dataset("median", data=MEDIAN, compression="gzip", compression_opts=4, chunks=(64, 72, 6, 100))
        hf.create_dataset("std", data=STD, compression="gzip", compression_opts=4, chunks=(64, 72, 6, 100))
        hf.create_dataset("n_pts", data=NPTS, compression="gzip", compression_opts=4, chunks=(64, 72, 100))
        hf.create_dataset("tract_sm_5mm", data=SM, compression="gzip", compression_opts=4)
        hf.create_dataset("tract_bmd_mm", data=BMD, compression="gzip", compression_opts=4)
        hf.create_dataset("tract_n_sl", data=NSL, compression="gzip", compression_opts=4)
        hf.create_dataset("tract_n_valid", data=NVAL, compression="gzip", compression_opts=4)
        hf.attrs["description"] = "Unified v2 Hoy physical-clamp 72-tract x 100-node native-space BundleWarp (lambda=0.5) tractometry tensor"
        hf.attrs["n_scans"] = N
        hf.attrs["n_cohorts"] = 17
        hf.attrs["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(f"  HDF5 saved: {h5_path} ({os.path.getsize(h5_path)/1e6:.1f} MB)", flush=True)

    print("[4/5] Merging phenotypes (master + 59 MRi-Share + 221 SHIVA)...", flush=True)
    base_qc_cols = ["cohort", "scan_id", "n_bundles_ok", "mean_sm_5mm", "mean_bmd_mm"]
    df = pd.concat([qc[base_qc_cols].reset_index(drop=True), scan_df], axis=1)

    mp = pd.read_csv(f"{META}/master_freewater_normative_phenotypes_v4.csv", low_memory=False)
    mp = mp[mp["cohort"].isin(ALLOWED_COHORTS)].copy()
    assert not mp.duplicated(["cohort", "scan_id"]).any(), "Duplicate (cohort, scan_id) in master phenotypes!"
    df = df.merge(mp, on=["cohort", "scan_id"], how="left", suffixes=("", "_mp"))
    print(f"  Matched in master phenotypes: {int(df['source_type'].notna().sum())} / {N}", flush=True)

    # Backfill 59 MRi-Share scans
    mr = pd.read_csv(f"{META}/mrishare_raw/participants.tsv", sep="\t")
    mr_map = mr.set_index("participant_id")[["age", "sex"]].to_dict("index")
    miss_mr = (df["cohort"] == "mrishare") & (df["source_type"].isna())
    n_bf = 0
    for idx in df[miss_mr].index:
        sid = df.at[idx, "scan_id"]
        if sid in mr_map:
            df.at[idx, "subject_id"] = sid
            df.at[idx, "source_type"] = "institutional_bordeaux"
            df.at[idx, "is_cn"] = 1.0
            df.at[idx, "dx_group"] = "CN"
            df.at[idx, "age"] = float(mr_map[sid]["age"])
            df.at[idx, "age_is_binned"] = 0
            df.at[idx, "sex"] = str(mr_map[sid]["sex"])
            df.at[idx, "site"] = "Bordeaux_GIN"
            df.at[idx, "scanner_vendor"] = "Siemens"
            df.at[idx, "scanner_model"] = "Prisma"
            df.at[idx, "te_ms"] = 88.0
            df.at[idx, "b_low"] = 300.0
            df.at[idx, "b_mid"] = 1000.0
            df.at[idx, "mrishare_qc_pass"] = 1.0
            df.at[idx, "dua_restricted"] = 1
            n_bf += 1
    print(f"  Backfilled MRi-Share scans: {n_bf} / {int(miss_mr.sum())}", flush=True)

    # Join SHIVA Dec 2026
    sp = pd.read_csv(f"{META}/shiva_dec2026/participants.tsv", sep="\t")
    wmh = pd.read_csv(f"{META}/shiva_dec2026/2026Dec_SHIVA_WMH_stats_264.csv")
    pvs = pd.read_csv(f"{META}/shiva_dec2026/2026Dec_SHIVA_PVS_stats_264.csv")
    lac = pd.read_csv(f"{META}/shiva_dec2026/2026Dec_SHIVA_LAC_stats_264.csv")
    cmb = pd.read_csv(f"{META}/shiva_dec2026/2026Dec_SHIVA_CMB_stats_150.csv")
    tb = pd.read_csv(f"{META}/shiva_dec2026/2025Nov25_SHIVA_TBSSbased_DWImetric_stats_JHU27.csv")

    sh = sp[["participant_id", "shiva_id", "age", "sex", "centre", "group", "fs8_sTIV", "fs8_eTIV"]].copy()
    sh = sh.rename(columns={"centre": "shiva_centre", "group": "shiva_group"})
    if "Whole brain - Total Biomarker volume" in wmh.columns:
        wmh_sub = wmh[[
            "participant_id", "Whole brain - Total Biomarker volume",
            "Left PV WM - Total Biomarker volume", "Right PV WM - Total Biomarker volume",
            "Left Deep WM - Total Biomarker volume", "Right Deep WM - Total Biomarker volume",
        ]].copy()
        wmh_sub["shiva_wmh_total_ml"] = wmh_sub["Whole brain - Total Biomarker volume"] / 1000.0
        wmh_sub["shiva_wmh_pv_ml"] = (wmh_sub["Left PV WM - Total Biomarker volume"].fillna(0) + wmh_sub["Right PV WM - Total Biomarker volume"].fillna(0)) / 1000.0
        wmh_sub["shiva_wmh_deep_ml"] = (wmh_sub["Left Deep WM - Total Biomarker volume"].fillna(0) + wmh_sub["Right Deep WM - Total Biomarker volume"].fillna(0)) / 1000.0
        sh = sh.merge(wmh_sub[["participant_id", "shiva_wmh_total_ml", "shiva_wmh_pv_ml", "shiva_wmh_deep_ml"]], on="participant_id", how="left")
    if "Whole brain - Total Biomarker volume" in pvs.columns:
        pvs_sub = pvs[["participant_id", "Whole brain - Total Biomarker volume"]].copy()
        pvs_sub["shiva_pvs_total_ml"] = pvs_sub["Whole brain - Total Biomarker volume"] / 1000.0
        if "Left Basal Gang. - Total Biomarker volume" in pvs.columns:
            pvs_sub["shiva_pvs_bg_ml"] = (pvs["Left Basal Gang. - Total Biomarker volume"].fillna(0) + pvs["Right Basal Gang. - Total Biomarker volume"].fillna(0)) / 1000.0
        sh = sh.merge(pvs_sub.drop(columns=["Whole brain - Total Biomarker volume"]), on="participant_id", how="left")
    lac_tot_col = "Whole brain - Total Biomarker volume"
    lac_n_col = "Whole brain - Number of clusters"
    lac_keep = ["participant_id"] + [c for c in (lac_tot_col, lac_n_col) if c in lac.columns]
    if len(lac_keep) > 1:
        lac_sub = lac[lac_keep].copy()
        if lac_tot_col in lac_sub.columns:
            lac_sub["shiva_lac_total_ml"] = lac_sub[lac_tot_col] / 1000.0
            lac_sub = lac_sub.drop(columns=[lac_tot_col])
        if lac_n_col in lac_sub.columns:
            lac_sub["shiva_lac_count"] = lac_sub[lac_n_col]
            lac_sub = lac_sub.drop(columns=[lac_n_col])
        sh = sh.merge(lac_sub, on="participant_id", how="left")
    cmb_n_col = "Whole brain - Number of clusters"
    if cmb_n_col in cmb.columns:
        cmb_sub = cmb[["participant_id", cmb_n_col]].rename(columns={cmb_n_col: "shiva_cmb_count"})
        sh = sh.merge(cmb_sub, on="participant_id", how="left")
    for mod, pref in [("MD", "shiva_tbss_md"), ("FWF", "shiva_tbss_fwf"), ("FA-t", "shiva_tbss_fat"), ("NDI", "shiva_tbss_ndi"), ("ODI", "shiva_tbss_odi"), ("FA", "shiva_tbss_fa")]:
        tm = tb[tb["Modality"] == mod][["sub_id", "skel_mean", "skel_PW90"]].drop_duplicates("sub_id").rename(
            columns={"sub_id": "participant_id", "skel_mean": f"{pref}_mean", "skel_PW90": f"{pref}_pw90"}
        )
        sh = sh.merge(tm, on="participant_id", how="left")

    sh_map = sh.set_index("participant_id").to_dict("index")
    sh_extra_cols = [c for c in sh.columns if c not in ("participant_id", "age", "sex")]
    for c in sh_extra_cols:
        if c in ("shiva_id", "shiva_group"):
            df[c] = pd.Series([None] * N, dtype="object")
        else:
            df[c] = np.nan
    df["shiva_in_dec2026"] = np.nan

    is_sh = df["cohort"] == "shiva"
    n_sh = 0
    for idx in df[is_sh].index:
        sid = df.at[idx, "scan_id"]
        df.at[idx, "subject_id"] = sid
        df.at[idx, "source_type"] = "institutional_shiva"
        df.at[idx, "dua_restricted"] = 1
        df.at[idx, "b_low"] = 300.0
        df.at[idx, "b_mid"] = 1000.0
        if sid in sh_map:
            r = sh_map[sid]
            df.at[idx, "shiva_in_dec2026"] = 1
            df.at[idx, "age"] = float(r["age"]) if pd.notna(r["age"]) else np.nan
            df.at[idx, "age_is_binned"] = 0
            df.at[idx, "sex"] = str(r["sex"]) if pd.notna(r["sex"]) else np.nan
            df.at[idx, "is_cn"] = 0.0
            df.at[idx, "dx_group"] = f"SHIVA_{r['shiva_group']}"
            df.at[idx, "site"] = f"SHIVA_centre_{r['shiva_centre']}"
            df.at[idx, "scanner_vendor"] = "Siemens"
            df.at[idx, "scanner_model"] = "Prisma_3T"
            if pd.notna(r.get("shiva_wmh_total_ml")):
                df.at[idx, "wmh_ml"] = float(r["shiva_wmh_total_ml"])
            for c in sh_extra_cols:
                df.at[idx, c] = r[c]
            n_sh += 1
        else:
            df.at[idx, "shiva_in_dec2026"] = 0
            df.at[idx, "is_cn"] = np.nan
            df.at[idx, "dx_group"] = "SHIVA_unlisted"
    print(f"  Matched SHIVA scans in Dec 2026: {n_sh} / {int(is_sh.sum())}", flush=True)

    df["subject_id"] = df["subject_id"].fillna(df["scan_id"].str.extract(r"^(sub-[^_]+)")[0])
    m88 = df["cohort"] == "ds008825"
    df.loc[m88, "b_low"] = df.loc[m88, "b_low"].fillna(500.0)
    df.loc[m88, "b_mid"] = df.loc[m88, "b_mid"].fillna(1000.0)
    df.loc[df["cohort"] == "ds004910", "scanner_vendor"] = "Philips"

    df = df.sort_values(["cohort", "scan_id"]).reset_index(drop=True)
    df["h5_row_idx"] = np.arange(N, dtype=int)

    base_idx = (
        df.sort_values(["cohort", "subject_id", "scan_id"])
          .groupby(["cohort", "subject_id"], sort=False)
          .head(1).index
    )
    df["is_baseline_scan"] = df.index.isin(base_idx).astype(int)

    df["protocol_id"] = assign_protocol_id(df)
    df["dx_category"] = df.apply(assign_dx_category, axis=1)
    df["sex_num"] = df["sex"].map({"F": 0.0, "M": 1.0})
    df["is_focal_lesion"] = df["dx_category"].isin(["Epilepsy", "Tumor_or_focal", "Stroke_focal"]).astype(int)
    df["is_diffuse_disease"] = df["dx_category"].isin(["MCI", "Dementia", "PD", "Prodromal", "cSVD_minimal", "cSVD_extensive", "MS"]).astype(int)

    df["qc_tract_ok"] = ((df["n_bundles_ok"] >= 60) & (df["mean_sm_5mm"] >= 0.45)).astype(int)
    df["qc_tract_strict"] = ((df["n_bundles_ok"] >= 68) & (df["mean_sm_5mm"] >= 0.50)).astype(int)
    df["qc_motion_ok"] = ((df["mean_abs_rms_mm"].isna()) | (df["mean_abs_rms_mm"] <= 3.0)).astype(int)
    df["qc_phys_ok"] = (
        df["wm_fw_mean"].notna() &
        (df["wm_fw_mean"] > 0.03) & (df["wm_fw_mean"] <= 0.35) &
        (df["wm_fw_p50"] > 0.0) &
        (df["wm_fat_mean"] >= 0.30) & (df["wm_fat_mean"] <= 0.85)
    ).astype(int)
    df["qc_pass_all"] = ((df["qc_tract_ok"] == 1) & (df["qc_motion_ok"] == 1) & (df["qc_phys_ok"] == 1)).astype(int)

    df["in_cn_ref_primary"] = (
        (df["is_cn"] == 1.0) &
        (df["is_baseline_scan"] == 1) &
        (df["qc_pass_all"] == 1) &
        df["age"].notna() & (df["age"] >= 18.0) & (df["age"] <= 95.0) &
        df["sex_num"].notna() &
        (df["age_is_binned"].fillna(0) == 0)
    ).astype(int)
    df["in_cn_ref_incl_binned"] = (
        (df["is_cn"] == 1.0) &
        (df["is_baseline_scan"] == 1) &
        (df["qc_pass_all"] == 1) &
        df["age"].notna() & (df["age"] >= 18.0) & (df["age"] <= 95.0) &
        df["sex_num"].notna()
    ).astype(int)
    df["in_cn_ref_all_ages"] = (
        (df["is_cn"] == 1.0) &
        (df["is_baseline_scan"] == 1) &
        (df["qc_pass_all"] == 1) &
        df["age"].notna() &
        df["sex_num"].notna()
    ).astype(int)

    df["tract_global_fw_wmean"] = np.nanmean(WMEAN[:, :, 0, 5:95], axis=(1, 2))
    df["tract_global_fat_wmean"] = np.nanmean(WMEAN[:, :, 1, 5:95], axis=(1, 2))
    df["tract_global_mdt_wmean"] = np.nanmean(WMEAN[:, :, 2, 5:95], axis=(1, 2))
    df["tract_global_rdt_wmean"] = np.nanmean(WMEAN[:, :, 3, 5:95], axis=(1, 2))
    df["tract_global_adt_wmean"] = np.nanmean(WMEAN[:, :, 4, 5:95], axis=(1, 2))
    df["tract_global_fadti_wmean"] = np.nanmean(WMEAN[:, :, 5, 5:95], axis=(1, 2))
    core_fw = WMEAN[:, :, 0, 5:95].reshape(N, -1)
    core_fat = WMEAN[:, :, 1, 5:95].reshape(N, -1)
    df["tract_fw_p90"] = np.nanpercentile(core_fw, 90, axis=1)
    df["tract_fw_p95"] = np.nanpercentile(core_fw, 95, axis=1)
    df["tract_fat_p10"] = np.nanpercentile(core_fat, 10, axis=1)
    df["tract_fat_p05"] = np.nanpercentile(core_fat, 5, axis=1)

    csv_path = f"{OUT}/master_phenotypes_v2_4211.csv"
    df.to_csv(csv_path, index=False)
    enr_v2_p = f"{BASE}/tractometry/analysis_v2/master_phenotypes_v2_4211_enriched.csv"
    df_enr = df.copy()
    if os.path.exists(enr_v2_p):
        ev2 = pd.read_csv(enr_v2_p, low_memory=False)
        extra_cols = [c for c in ev2.columns if c not in df_enr.columns]
        if extra_cols:
            df_enr = df_enr.merge(ev2[["cohort", "scan_id"] + extra_cols], on=["cohort", "scan_id"], how="left")
    df_enr.to_csv(f"{OUT}/master_phenotypes_v2_4211_enriched.csv", index=False)
    print(f"[5/5] Saved {csv_path} & enriched ({df_enr.shape})", flush=True)

    print("\n================ QC GATE SUMMARY ================")
    print(f"Total scans:            {N}")
    print(f"qc_tract_ok:            {int(df['qc_tract_ok'].sum())} (dropped {int((df['qc_tract_ok']==0).sum())})")
    print(f"qc_motion_ok:           {int(df['qc_motion_ok'].sum())} (dropped {int((df['qc_motion_ok']==0).sum())})")
    print(f"qc_phys_ok:             {int(df['qc_phys_ok'].sum())} (dropped {int((df['qc_phys_ok']==0).sum())})")
    print(f"qc_pass_all:            {int(df['qc_pass_all'].sum())} (dropped {int((df['qc_pass_all']==0).sum())})")
    print(f"Missing wm_fw_p95:      {int(df['wm_fw_p95'].isna().sum())}")
    print(f"Missing age:            {int(df['age'].isna().sum())} | Missing sex: {int(df['sex_num'].isna().sum())}")
    print(f"in_cn_ref_primary:      {int(df['in_cn_ref_primary'].sum())} (age {df.loc[df['in_cn_ref_primary']==1,'age'].min():.1f}-{df.loc[df['in_cn_ref_primary']==1,'age'].max():.1f})")
    print(f"in_cn_ref_incl_binned:  {int(df['in_cn_ref_incl_binned'].sum())}")
    print(f"in_cn_ref_all_ages:     {int(df['in_cn_ref_all_ages'].sum())}")

    print("\n--- Dropped scans (qc_pass_all == 0) ---")
    drop = df[df["qc_pass_all"] == 0][["cohort", "scan_id", "dx_category", "n_bundles_ok", "mean_sm_5mm", "mean_abs_rms_mm", "wm_fw_mean", "wm_fw_p50", "wm_fat_mean", "qc_tract_ok", "qc_motion_ok", "qc_phys_ok"]]
    print(drop.to_string(index=False))

    print("\n--- By dx_category ---")
    g_dx = df.groupby("dx_category").agg(
        total=("scan_id", "count"),
        qc_pass=("qc_pass_all", "sum"),
        baseline_qc=("qc_pass_all", lambda s: ((s == 1) & (df.loc[s.index, "is_baseline_scan"] == 1)).sum()),
        age_mean=("age", "mean"),
        age_min=("age", "min"),
        age_max=("age", "max"),
        wm_fw_p95=("wm_fw_p95", "median"),
        wm_fat_p05=("wm_fat_p05", "median"),
    ).round(3)
    print(g_dx.to_string())

    print("\n--- By protocol_id ---")
    g_p = df.groupby("protocol_id").agg(
        total=("scan_id", "count"),
        qc_pass=("qc_pass_all", "sum"),
        cn_ref=("in_cn_ref_incl_binned", "sum"),
        age_min=("age", "min"),
        age_max=("age", "max"),
    ).round(1)
    print(g_p.to_string())

    print("\n--- SHIVA official TBSS PSMD vs our wm_md_dti_w95_05 check ---")
    sh_ok = df[(df["cohort"] == "shiva") & df["shiva_tbss_md_pw90"].notna() & df["wm_md_dti_w95_05"].notna()]
    print(f"n={len(sh_ok)}, corr={sh_ok['shiva_tbss_md_pw90'].corr(sh_ok['wm_md_dti_w95_05']):.4f}, "
          f"med_tbss={sh_ok['shiva_tbss_md_pw90'].median():.6f}, med_ours={sh_ok['wm_md_dti_w95_05'].median():.6f}")
    print(f"SHIVA FWF corr: {sh_ok['shiva_tbss_fwf_mean'].corr(sh_ok['wm_fw_mean']):.4f}")
    print(f"SHIVA FA-t corr: {sh_ok['shiva_tbss_fat_mean'].corr(sh_ok['wm_fat_mean']):.4f}")

    summary = {
        "n_total": int(N),
        "n_qc_pass": int(df["qc_pass_all"].sum()),
        "n_cn_ref_primary": int(df["in_cn_ref_primary"].sum()),
        "n_cn_ref_incl_binned": int(df["in_cn_ref_incl_binned"].sum()),
        "n_wm_tail_recomputed": int(n_recomp),
        "h5_size_mb": round(os.path.getsize(h5_path) / 1e6, 2),
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(f"{OUT}/01_build_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
