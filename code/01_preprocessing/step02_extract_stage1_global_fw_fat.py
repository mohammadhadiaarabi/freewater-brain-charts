#!/usr/bin/env python3
"""Stage 1: Extract native-space FW, analytical FW-corrected FA_t/MD_t/AD_t/RD_t
for ALL 3,963 open multi-shell scans + 223 external SHIVA (cSVD + controls) + 22 external ds008695 (test-retest).
Also benchmarks pure-DIPY AffineRegistration + SyN registration onto JHU-ICBM-FA-2mm on 4 diverse brains."""
import csv
import glob
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

MPPCA_CACHE = os.environ.get("FWBC_MPPCA_CACHE", "./workspace/cache_mppca")
OPEN_CACHE = os.environ.get("FWBC_OPEN_CACHE", "./workspace/cache_open")
ORIG_CACHE = os.environ.get("FWBC_ORIG_CACHE", "./workspace/cache")
MASTER_CSV = os.environ.get("FWBC_MASTER_PHENO", "./workspace/meta/master_freewater_normative_phenotypes.csv")
SHIVA_CSV  = os.environ.get("FWBC_SHIVA_META", "./workspace/meta/shiva_covariates.csv")
OUT_CSV    = os.path.join(os.environ.get("FWBC_NORM_ROOT", "./workspace/normative"), "stage1_global_fw_fat.csv")
OUT_JSON   = os.path.join(os.environ.get("FWBC_NORM_ROOT", "./workspace/normative"), "stage1_summary.json")

COHORT_DIR_MAP = {
    "ds007401_ideas": "ds007401",
    "ds007522_pan":   "ds007522",
}
COHORT_BMID_DEFAULT = {
    "adni4": 1000.0, "adni3": 1000.0, "mcsa": 1000.0, "ppmi": 1000.0,
    "ds007401_ideas": 700.0, "ds004910": 800.0, "wand": 1200.0,
    "ds001226": 1200.0, "ds002080": 1200.0, "ds007522_pan": 1000.0,
    "ds005123": 1000.0, "ds005341": 1000.0, "ds004605": 1100.0,
    "ds008825": 1000.0, "ds008919": 1000.0, "mgh_cdmd": 950.0,
    "mrishare": 1000.0, "shiva_ext": 1000.0, "ds008695_ext": 1000.0, "scan_dti": 1000.0, "clariti": 1000.0,
}

def compute_fw_corrected_tensor(feats, fw, mask, b_mid_s_mm2):
    b = float(b_mid_s_mm2) / 1000.0
    if not (0.4 <= b <= 2.0):
        b = 1.0
    D_iso = 3.0
    s_iso = np.exp(-b * D_iso)
    s_min = np.exp(-b * 2.8)
    s_max = np.exp(-b * 0.05)

    f = np.clip(fw.astype(np.float32), 0.0, 0.99)
    valid = (mask > 0) & (f < 0.85) & np.isfinite(f)

    l1 = feats[5].astype(np.float32)
    l2 = feats[7].astype(np.float32)
    l3 = feats[8].astype(np.float32)

    out_l = []
    denom = np.maximum(1.0 - f[valid], 0.15)
    for lam in (l1, l2, l3):
        lv = np.clip(lam[valid], 0.02, 3.2)
        si = np.exp(-b * lv)
        st = (si - f[valid] * s_iso) / denom
        st = np.clip(st, s_min, s_max)
        lt = -np.log(st) / b
        out_l.append(lt)

    lt_stack = np.sort(np.stack(out_l, axis=0), axis=0)
    lt3, lt2, lt1 = lt_stack[0], lt_stack[1], lt_stack[2]
    mdt_v = (lt1 + lt2 + lt3) / 3.0
    rdt_v = 0.5 * (lt2 + lt3)
    num = (lt1 - mdt_v)**2 + (lt2 - mdt_v)**2 + (lt3 - mdt_v)**2
    den = lt1**2 + lt2**2 + lt3**2 + 1e-12
    fat_v = np.sqrt(1.5 * num / den).astype(np.float32)

    shape = fw.shape
    fat = np.zeros(shape, dtype=np.float32)
    mdt = np.zeros(shape, dtype=np.float32)
    adt = np.zeros(shape, dtype=np.float32)
    rdt = np.zeros(shape, dtype=np.float32)
    fat[valid] = np.clip(fat_v, 0.0, 1.0)
    mdt[valid] = mdt_v
    adt[valid] = lt1
    rdt[valid] = rdt_v
    return fat, mdt, adt, rdt, valid

def process_row(row):
    cohort = row["cohort"]
    scan_id = row["scan_id"]
    p = row.get("npz_path", "")
    if not p:
        d = COHORT_DIR_MAP.get(cohort, cohort)
        mp = os.path.join(MPPCA_CACHE, d, f"{scan_id}.npz")
        if os.path.exists(mp):
            p = mp
        else:
            p = os.path.join(OPEN_CACHE, d, f"{scan_id}.npz")
            if not os.path.exists(p) and cohort == "mrishare":
                p = os.path.join(ORIG_CACHE, "mrishare", f"{scan_id}.npz")
    out = dict(row)
    out["npz_path"] = p if os.path.exists(p) else ""
    if not out["npz_path"]:
        out["stage1_ok"] = 0
        return out
    try:
        z = np.load(p, allow_pickle=True)
        feats = z["feats"]
        fw = z["fw_target"].astype(np.float32)
        mask = z["mask"].astype(bool)
        wm = z["wm_mask"].astype(bool) & mask
        wmh = z["wmh_mask"].astype(bool) & mask if "wmh_mask" in z else np.zeros_like(mask)

        b_mid = float(z["b_mid"]) if "b_mid" in z else (
            float(z["b_mid_med"]) if "b_mid_med" in z else COHORT_BMID_DEFAULT.get(cohort, 1000.0)
        )
        b_low = float(z["b_low"]) if "b_low" in z else (
            float(z["b_low_med"]) if "b_low_med" in z else (float(row["b_low"]) if row.get("b_low") else -1.0)
        )
        npz_te = 75.0 if cohort == "mrishare" else (float(z["te_ms"]) if "te_ms" in z else (float(row["te_ms"]) if row.get("te_ms") else -1.0))
        if not np.isfinite(b_mid) or b_mid < 400:
            b_mid = COHORT_BMID_DEFAULT.get(cohort, 1000.0)

        fat, mdt, adt, rdt, valid = compute_fw_corrected_tensor(feats, fw, mask, b_mid)
        fa = feats[3].astype(np.float32)
        md = feats[4].astype(np.float32)

        wm_v = wm & valid
        if wm_v.sum() < 500:
            wm_v = (fa >= 0.25) & valid
        nawm_v = wm_v & (~wmh)
        wmh_v = wmh & valid

        def qstats(arr, m):
            if m.sum() < 10:
                return "", "", "", ""
            v = arr[m]
            v = v[np.isfinite(v)]
            if len(v) < 10:
                return "", "", "", ""
            p25, p50, p75, p90 = np.percentile(v, [25, 50, 75, 90])
            return f"{p50:.6f}", f"{float(np.mean(v)):.6f}", f"{p75-p25:.6f}", f"{p90:.6f}"

        fw_med, fw_mean, fw_iqr, fw_p90 = qstats(fw, wm_v)
        fat_med, fat_mean, fat_iqr, _ = qstats(fat, wm_v)
        fa_med, fa_mean, _, _ = qstats(fa, wm_v)
        md_med, _, _, _ = qstats(md, wm_v)
        mdt_med, _, _, _ = qstats(mdt, wm_v)
        adt_med, _, _, _ = qstats(adt, wm_v)
        rdt_med, _, _, _ = qstats(rdt, wm_v)
        nawm_fw, _, _, _ = qstats(fw, nawm_v)
        nawm_fat, _, _, _ = qstats(fat, nawm_v)
        wmh_fw, _, _, _ = qstats(fw, wmh_v)
        wmh_fat, _, _, _ = qstats(fat, wmh_v)
        br_fw, _, _, _ = qstats(fw, valid)

        out.update({
            "stage1_ok": 1,
            "npz_te_ms": f"{npz_te:.2f}" if npz_te > 0 else "",
            "npz_b_low": f"{b_low:.1f}" if b_low > 0 else "",
            "npz_b_mid": f"{b_mid:.1f}",
            "wm_vox": int(wm_v.sum()),
            "wmh_vox": int(wmh_v.sum()),
            "wm_fw_med": fw_med, "wm_fw_mean": fw_mean, "wm_fw_iqr": fw_iqr, "wm_fw_p90": fw_p90,
            "wm_fat_med": fat_med, "wm_fat_mean": fat_mean, "wm_fat_iqr": fat_iqr,
            "wm_fa_med": fa_med, "wm_fa_mean": fa_mean,
            "wm_md_med": md_med, "wm_mdt_med": mdt_med, "wm_adt_med": adt_med, "wm_rdt_med": rdt_med,
            "nawm_fw_med": nawm_fw, "nawm_fat_med": nawm_fat,
            "wmh_fw_med": wmh_fw, "wmh_fat_med": wmh_fat,
            "brain_fw_med": br_fw,
        })
    except Exception as e:
        out["stage1_ok"] = 0
        out["stage1_err"] = str(e)
    return out

def run_stage1():
    t0 = time.time()
    with open(MASTER_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    base_keys = list(rows[0].keys())
    for r in rows:
        r["is_external_val"] = 0
        r["pvs_ml"] = ""
        r["tiv_ml"] = ""

    # Append EXTERNAL SHIVA (cSVD + Controls) — strictly is_external_val=1, is_cn=0 so NEVER used in CN normative fit
    shiva_df = pd.read_csv(SHIVA_CSV)
    shiva_meta = {str(r["sub"]): r for _, r in shiva_df.iterrows()}
    for p in sorted(glob.glob(os.path.join(ORIG_CACHE, "shiva", "*.npz"))):
        uid = os.path.basename(p)[:-4]
        sm = shiva_meta.get(uid)
        row = {k: "" for k in base_keys}
        row.update({
            "cohort": "shiva_ext", "subject_id": uid, "scan_id": uid,
            "source_type": "external_validation_shiva", "has_cache": "1",
            "is_cn": "0", "is_external_val": 1,
            "dx_group": ("SHIVA_cSVD" if (sm is not None and str(sm["group"]) == "cSVD") else ("SHIVA_Control" if (sm is not None and str(sm["group"]) == "control") else "SHIVA_Other")),
            "age": f"{float(sm['age']):.2f}" if (sm is not None and pd.notna(sm["age"])) else "",
            "age_is_binned": "0",
            "sex": str(sm["sex"]) if (sm is not None and pd.notna(sm["sex"])) else "",
            "site": f"SHIVA_C{int(sm['centre'])}" if (sm is not None and pd.notna(sm["centre"])) else "SHIVA",
            "scanner_vendor": "Siemens", "te_ms": "75.0", "b_low": "300", "b_mid": "1000",
            "wmh_ml": f"{float(sm['WMH_mm3'])/1000.0:.4f}" if (sm is not None and pd.notna(sm["WMH_mm3"])) else "",
            "pvs_ml": f"{float(sm['PVS_mm3'])/1000.0:.4f}" if (sm is not None and pd.notna(sm["PVS_mm3"])) else "",
            "tiv_ml": f"{float(sm['TIV_mm3'])/1000.0:.2f}" if (sm is not None and pd.notna(sm["TIV_mm3"])) else "",
            "dua_restricted": "1", "npz_path": p,
        })
        rows.append(row)

    # Append EXTERNAL ds008695 (Philips 3T test-retest) — strictly is_external_val=1, is_cn=0
    for p in sorted(glob.glob(os.path.join(ORIG_CACHE, "ds008695", "*.npz"))):
        uid = os.path.basename(p)[:-4]
        sub = uid.split("_")[0]
        row = {k: "" for k in base_keys}
        row.update({
            "cohort": "ds008695_ext", "subject_id": sub, "scan_id": uid,
            "source_type": "external_validation_retest", "has_cache": "1",
            "is_cn": "0", "is_external_val": 1, "dx_group": "Philips_Retest",
            "age_is_binned": "0", "site": "ds008695_Philips3T", "scanner_vendor": "Philips",
            "te_ms": "88.0", "b_low": "200", "b_mid": "1000",
            "pvs_ml": "", "tiv_ml": "", "dua_restricted": "0", "npz_path": p,
        })
        rows.append(row)

    print(f"Processing {len(rows)} scans (3,963 open/clinical + 223 external SHIVA + 22 external ds008695)...")
    n_workers = min(16, os.cpu_count() or 8)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        results = list(ex.map(process_row, rows, chunksize=16))

    extra_cols = [
        "is_external_val", "pvs_ml", "tiv_ml", "npz_path", "stage1_ok",
        "npz_te_ms", "npz_b_low", "npz_b_mid", "wm_vox", "wmh_vox",
        "wm_fw_med", "wm_fw_mean", "wm_fw_iqr", "wm_fw_p90",
        "wm_fat_med", "wm_fat_mean", "wm_fat_iqr",
        "wm_fa_med", "wm_fa_mean", "wm_md_med", "wm_mdt_med", "wm_adt_med", "wm_rdt_med",
        "nawm_fw_med", "nawm_fat_med", "wmh_fw_med", "wmh_fat_med", "brain_fw_med",
    ]
    fieldnames = base_keys + [c for c in extra_cols if c not in base_keys]
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)

    ok = [r for r in results if r.get("stage1_ok") == 1]
    fail = [r for r in results if r.get("stage1_ok") != 1]
    by_coh = {}
    for r in ok:
        c = r["cohort"]
        by_coh.setdefault(c, []).append((float(r["wm_fw_med"]), float(r["wm_fat_med"]), float(r["wm_fa_med"]), float(r["wm_mdt_med"])))
    summary = {"total": len(results), "ok": len(ok), "fail": len(fail), "elapsed_sec": round(time.time()-t0, 1), "cohorts": {}}
    print(f"\nDONE Stage 1 in {summary['elapsed_sec']}s | ok={len(ok)} fail={len(fail)}")
    print("%-16s %5s %7s %7s %7s %7s" % ('Cohort', 'N', 'WM_FW', 'WM_FA', 'WM_FAt', 'WM_MDt'))
    for c in sorted(by_coh):
        arr = np.array(by_coh[c])
        med = np.median(arr, axis=0)
        summary["cohorts"][c] = {"n": len(arr), "wm_fw_med": round(float(med[0]), 4), "wm_fat_med": round(float(med[1]), 4), "wm_fa_med": round(float(med[2]), 4), "wm_mdt_med": round(float(med[3]), 4)}
        print(f"{c:16s} {len(arr):5d} {med[0]:7.4f} {med[2]:7.4f} {med[1]:7.4f} {med[3]:7.4f}")
    with open(OUT_JSON, "w") as f:
        json.dump(summary, f, indent=2)

def bench_dipy_mni():
    print("\n=== BENCHMARKING PURE-DIPY AFFINE + SyN -> JHU-ICBM-FA-2mm ===")
    from dipy.align.imaffine import (
        transform_centers_of_mass, AffineMap, MutualInformationMetric, AffineRegistration
    )
    from dipy.align.transforms import TranslationTransform3D, RigidTransform3D, AffineTransform3D
    from dipy.align.imwarp import SymmetricDiffeomorphicRegistration
    from dipy.align.metrics import CCMetric

    atlas = np.load(os.path.join(os.environ.get("FWBC_ATLAS_DIR", "./atlases"), "mni2mm_atlases_v2.npz"))
    static = atlas["fa_template"].astype(np.float32)
    static_aff = atlas["affine"].astype(np.float64)
    wm_tmpl = atlas["wm_template"].astype(bool)

    affreg = AffineRegistration(
        metric=MutualInformationMetric(32, None),
        level_iters=[1000, 200, 50],
        sigmas=[3.0, 1.0, 0.0],
        factors=[4, 2, 1],
        verbosity=0,
    )
    sdr = SymmetricDiffeomorphicRegistration(CCMetric(3), [15, 10, 5])

    samples = [
        ("mrishare", sorted(glob.glob(f"{OPEN_CACHE}/mrishare/*.npz"))[0], 1000.0),
        ("adni4",    sorted(glob.glob(f"{OPEN_CACHE}/adni4/*.npz"))[0], 1000.0),
        ("wand",     sorted(glob.glob(f"{OPEN_CACHE}/wand/*.npz"))[0], 1200.0),
        ("shiva",    sorted(glob.glob(f"{ORIG_CACHE}/shiva/*.npz"))[0], 1000.0),
    ]
    for c, p, bm in samples:
        t0 = time.time()
        z = np.load(p, allow_pickle=True)
        feats, fw, mask, mov_aff = z["feats"], z["fw_target"].astype(np.float32), z["mask"].astype(bool), z["affine"].astype(np.float64)
        fa = (feats[3].astype(np.float32) * mask)
        fat, _, _, _, _ = compute_fw_corrected_tensor(feats, fw, mask, bm)

        c_of_mass = transform_centers_of_mass(static, static_aff, fa, mov_aff)
        trans = affreg.optimize(static, fa, TranslationTransform3D(), None, static_aff, mov_aff, starting_affine=c_of_mass.affine)
        rigid = affreg.optimize(static, fa, RigidTransform3D(), None, static_aff, mov_aff, starting_affine=trans.affine)
        aff_map = affreg.optimize(static, fa, AffineTransform3D(), None, static_aff, mov_aff, starting_affine=rigid.affine)
        fa_aff = aff_map.transform(fa).astype(np.float32)
        fw_aff = aff_map.transform(fw * mask).astype(np.float32)
        fat_aff = aff_map.transform(fat).astype(np.float32)
        t_aff = time.time() - t0
        r_aff = float(np.corrcoef(fa_aff[wm_tmpl], static[wm_tmpl])[0, 1])

        t1 = time.time()
        mapping = sdr.optimize(static, fa_aff)
        fa_syn = mapping.transform(fa_aff)
        fw_syn = np.clip(mapping.transform(fw_aff), 0.0, 1.0)
        fat_syn = np.clip(mapping.transform(fat_aff), 0.0, 1.0)
        t_syn = time.time() - t1
        r_syn = float(np.corrcoef(fa_syn[wm_tmpl], static[wm_tmpl])[0, 1])
        print(f"[{c:10s}] DIPY_aff={t_aff:4.1f}s (r_aff={r_aff:.3f}) | DIPY_SyN={t_syn:4.1f}s (r_syn={r_syn:.3f}) | MNI WM med FW={np.median(fw_syn[wm_tmpl]):.4f}, FA_t={np.median(fat_syn[wm_tmpl]):.4f}")

if __name__ == "__main__":
    run_stage1()
    bench_dipy_mni()
