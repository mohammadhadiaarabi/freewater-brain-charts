#!/usr/bin/env python3
"""Stage 2 (Sharded): Pure-DIPY 12-DOF Affine + SyN nonlinear registration of native FA -> JHU-ICBM-FA-2mm,
warping FW, FA_t, MD_t into MNI152 2mm (91x109x91) space.
Extracts:
  - Global MNI WM, Depth (PV 0-10mm, Distal >10mm), Lobar (6), Arterial (ACA/MCA/PCA/VB), JHU-48 tracts (FW & FA_t)
  - Compact float16 WM-voxel arrays (28,241 WM voxels) for exact voxelwise vTRM-FW & FA_t mapping
  - Full-brain 91x109x91 running sums by CN (age_band, sex) & clinical group for 3-plane MNI152 Brain Viewer!
"""
import argparse
import csv
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np

warnings.filterwarnings("ignore")

STAGE1_CSV = os.path.join(os.environ.get("FWBC_NORM_ROOT", "./workspace/normative"), "stage1_global_fw_fat.csv")
ATLAS_NPZ  = os.path.join(os.environ.get("FWBC_ATLAS_DIR", "./atlases"), "mni2mm_atlases_v2.npz")
OUT_DIR    = os.path.join(os.environ.get("FWBC_NORM_ROOT", "./workspace/normative"), "mni2mm")

# Worker globals (initialized once per process)
_G = {}

def _init_worker():
    from dipy.align.imaffine import MutualInformationMetric, AffineRegistration
    from dipy.align.imwarp import SymmetricDiffeomorphicRegistration
    from dipy.align.metrics import CCMetric

    a = np.load(ATLAS_NPZ)
    wm = a["wm_template"].astype(bool)
    depth = a["depth"]
    lobe = a["lobe"]
    art = a["arterial"]
    jhu = a["jhu48"]
    brain_mask = (a["fa_template"] > 0.05) | (lobe > 0) | (art > 0)

    # Precompute flat indices inside (91,109,91) for fast extraction
    rois = {}
    rois["mni_wm"] = wm
    rois["pv"] = (depth == 1)
    rois["distal"] = (depth == 2)
    for k, name in [(3, "frontal"), (6, "parietal"), (5, "occipital"), (8, "temporal"), (4, "insula"), (2, "cerebellum")]:
        rois[f"lobe_{name}"] = (lobe == k) & wm
    for k, name in [(1, "aca"), (2, "mca"), (3, "pca"), (4, "vb")]:
        rois[f"art_{name}"] = (art == k) & wm
    for idx in range(1, 49):
        m = (jhu == idx) & wm
        if m.sum() >= 5:
            rois[f"jhu{idx:02d}"] = m

    # Left vs Right hemisphere WM in FSL MNI152 2mm (x=45 is midline: x>45 Left, x<45 Right in LAS)
    x_idx = np.arange(91)[:, None, None]
    rois["wm_left"] = wm & (x_idx > 45)
    rois["wm_right"] = wm & (x_idx < 45)

    _G["static"] = a["fa_template"].astype(np.float32)
    _G["static_aff"] = a["affine"].astype(np.float64)
    _G["wm"] = wm
    _G["brain_mask"] = brain_mask
    _G["rois"] = rois
    _G["affreg"] = AffineRegistration(
        metric=MutualInformationMetric(nbins=32, sampling_proportion=None),
        level_iters=[250, 100, 25],
        sigmas=[3.0, 1.0, 0.0],
        factors=[4, 2, 1],
        verbosity=0,
    )
    _G["sdr"] = SymmetricDiffeomorphicRegistration(CCMetric(3), level_iters=[20, 15, 5])

def compute_fw_corrected_tensor(feats, fw, mask, b_mid_s_mm2):
    b = float(b_mid_s_mm2) / 1000.0
    if not (0.4 <= b <= 2.0):
        b = 1.0
    s_iso = np.exp(-b * 3.0)
    s_min = np.exp(-b * 2.8)
    s_max = np.exp(-b * 0.05)

    f = np.clip(fw.astype(np.float32), 0.0, 0.99)
    valid = (mask > 0) & (f < 0.85) & np.isfinite(f)
    denom = np.maximum(1.0 - f[valid], 0.15)
    out_l = []
    for ch in (5, 7, 8):
        lv = np.clip(feats[ch].astype(np.float32)[valid], 0.02, 3.2)
        si = np.exp(-b * lv)
        st = np.clip((si - f[valid] * s_iso) / denom, s_min, s_max)
        out_l.append(-np.log(st) / b)

    lt = np.sort(np.stack(out_l, axis=0), axis=0)
    lt3, lt2, lt1 = lt[0], lt[1], lt[2]
    mdt_v = (lt1 + lt2 + lt3) / 3.0
    num = (lt1 - mdt_v)**2 + (lt2 - mdt_v)**2 + (lt3 - mdt_v)**2
    den = lt1**2 + lt2**2 + lt3**2 + 1e-12
    fat_v = np.clip(np.sqrt(1.5 * num / den), 0.0, 1.0).astype(np.float32)

    fat = np.zeros(fw.shape, dtype=np.float32)
    mdt = np.zeros(fw.shape, dtype=np.float32)
    fat[valid] = fat_v
    mdt[valid] = mdt_v
    return fat, mdt

def age_band_key(age_val):
    if age_val is None or not np.isfinite(age_val):
        return None
    if age_val < 25:   return "lt25"
    if age_val < 35:   return "25_34"
    if age_val < 50:   return "35_49"
    if age_val < 60:   return "50_59"
    if age_val < 70:   return "60_69"
    if age_val < 80:   return "70_79"
    return "80plus"

def process_one(item):
    idx_row, row = item
    from dipy.align.imaffine import transform_centers_of_mass
    from dipy.align.transforms import TranslationTransform3D, RigidTransform3D, AffineTransform3D

    cohort = row["cohort"]
    scan_id = row["scan_id"]
    p = row["npz_path"]
    rec = {"cohort": cohort, "scan_id": scan_id, "stage2_ok": 0}
    if not p or not os.path.exists(p):
        return idx_row, rec, None, None, None, None

    try:
        z = np.load(p, allow_pickle=True)
        feats = z["feats"]
        fw = z["fw_target"].astype(np.float32)
        mask = z["mask"].astype(bool)
        mov_aff = z["affine"].astype(np.float64)
        b_mid = float(row["npz_b_mid"]) if row.get("npz_b_mid") else 1000.0

        fa = (feats[3].astype(np.float32) * mask)
        fat, mdt = compute_fw_corrected_tensor(feats, fw, mask, b_mid)

        static = _G["static"]
        static_aff = _G["static_aff"]
        affreg = _G["affreg"]
        wm = _G["wm"]

        com = transform_centers_of_mass(static, static_aff, fa, mov_aff)
        trans = affreg.optimize(static, fa, TranslationTransform3D(), None,
                                static_grid2world=static_aff, moving_grid2world=mov_aff,
                                starting_affine=com.affine)
        rigid = affreg.optimize(static, fa, RigidTransform3D(), None,
                                static_grid2world=static_aff, moving_grid2world=mov_aff,
                                starting_affine=trans.affine)
        aff_map = affreg.optimize(static, fa, AffineTransform3D(), None,
                                  static_grid2world=static_aff, moving_grid2world=mov_aff,
                                  starting_affine=rigid.affine)

        fa_aff = aff_map.transform(fa).astype(np.float32)
        fw_aff = aff_map.transform(fw * mask).astype(np.float32)
        fat_aff = aff_map.transform(fat).astype(np.float32)
        mdt_aff = aff_map.transform(mdt).astype(np.float32)
        msk_aff = aff_map.transform(mask.astype(np.float32)).astype(np.float32)

        r_aff = float(np.corrcoef(fa_aff[wm], static[wm])[0, 1])

        mapping = _G["sdr"].optimize(static, fa_aff)
        fa_mni = np.clip(mapping.transform(fa_aff), 0.0, 1.0).astype(np.float32)
        fw_mni = np.clip(mapping.transform(fw_aff), 0.0, 1.0).astype(np.float32)
        fat_mni = np.clip(mapping.transform(fat_aff), 0.0, 1.0).astype(np.float32)
        mdt_mni = np.clip(mapping.transform(mdt_aff), 0.0, 3.0).astype(np.float32)
        msk_mni = (mapping.transform(msk_aff) > 0.5)

        r_syn = float(np.corrcoef(fa_mni[wm], static[wm])[0, 1])
        cov_wm = float((wm & msk_mni).sum() / wm.sum())

        rec["stage2_ok"] = 1
        rec["reg_r_aff"] = f"{r_aff:.4f}"
        rec["reg_r_syn"] = f"{r_syn:.4f}"
        rec["reg_wm_cov"] = f"{cov_wm:.4f}"

        rois = _G["rois"]
        def med(arr, m):
            mm = m & msk_mni
            if mm.sum() < 5:
                return ""
            v = arr[mm]
            v = v[np.isfinite(v) & (v > 0)]
            return f"{float(np.median(v)):.5f}" if len(v) >= 5 else ""

        # Core compartments
        for rn in ["mni_wm", "pv", "distal",
                   "lobe_frontal", "lobe_parietal", "lobe_occipital", "lobe_temporal", "lobe_insula", "lobe_cerebellum",
                   "art_aca", "art_mca", "art_pca", "art_vb",
                   "wm_left", "wm_right"]:
            m = rois[rn]
            rec[f"{rn}_fw"] = med(fw_mni, m)
            rec[f"{rn}_fat"] = med(fat_mni, m)
            if rn in ("mni_wm", "pv", "distal"):
                rec[f"{rn}_fa"] = med(fa_mni, m)
                rec[f"{rn}_mdt"] = med(mdt_mni, m)

        # All 48 JHU-ICBM tracts
        for idx in range(1, 49):
            rn = f"jhu{idx:02d}"
            if rn in rois:
                m = rois[rn]
                rec[f"{rn}_fw"] = med(fw_mni, m)
                rec[f"{rn}_fat"] = med(fat_mni, m)

        # Compact WM voxel vectors (float16) for exact vTRM-FW & FA_t voxelwise modeling
        fw_wm_vec = np.where(msk_mni[wm], fw_mni[wm], np.nan).astype(np.float16)
        fat_wm_vec = np.where(msk_mni[wm], fat_mni[wm], np.nan).astype(np.float16)

        # Return full-brain masked float16 ONLY for QC-passing scans (r_syn >= 0.55) to accumulate 3D atlases
        if r_syn >= 0.55 and cov_wm >= 0.85:
            bm = _G["brain_mask"] & msk_mni
            fw_full = np.where(bm, fw_mni, 0.0).astype(np.float16)
            fat_full = np.where(bm, fat_mni, 0.0).astype(np.float16)
        else:
            fw_full = None
            fat_full = None

        return idx_row, rec, fw_wm_vec, fat_wm_vec, fw_full, fat_full
    except Exception as e:
        rec["stage2_err"] = str(e)[:120]
        return idx_row, rec, None, None, None, None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--nshards", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    with open(STAGE1_CSV, newline="") as f:
        all_rows = list(csv.DictReader(f))

    shard_items = [(i, all_rows[i]) for i in range(args.shard, len(all_rows), args.nshards)]
    print(f"Shard {args.shard}/{args.nshards}: {len(shard_items)} scans | workers={args.workers}")

    records = []
    wm_ids = []
    wm_fw_list = []
    wm_fat_list = []

    # Full-brain accumulators for CN (age_band, sex) + clinical dx_groups
    accum_fw = {}
    accum_fat = {}
    accum_cnt = {}

    def add_accum(key, fw_vol, fat_vol):
        if key not in accum_fw:
            accum_fw[key] = np.zeros((91, 109, 91), dtype=np.float32)
            accum_fat[key] = np.zeros((91, 109, 91), dtype=np.float32)
            accum_cnt[key] = np.zeros((91, 109, 91), dtype=np.int32)
        valid = (fw_vol > 0)
        accum_fw[key][valid] += fw_vol[valid].astype(np.float32)
        accum_fat[key][valid] += fat_vol[valid].astype(np.float32)
        accum_cnt[key][valid] += 1

    done = 0
    ok_cnt = 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
        for idx_row, rec, fw_vec, fat_vec, fw_full, fat_full in ex.map(process_one, shard_items, chunksize=2):
            records.append(rec)
            done += 1
            if rec.get("stage2_ok") == 1:
                ok_cnt += 1
                wm_ids.append(rec["cohort"] + "|" + rec["scan_id"])
                wm_fw_list.append(fw_vec)
                wm_fat_list.append(fat_vec)
                if fw_full is not None:
                    row = all_rows[idx_row]
                    is_cn = (str(row.get("is_cn", "0")) == "1") and (str(row.get("is_external_val", "0")) == "0")
                    age_binned = (str(row.get("age_is_binned", "0")) == "1")
                    sex = str(row.get("sex", "")).strip().upper()
                    dx = str(row.get("dx_group", "")).strip()
                    if is_cn and (not age_binned) and row.get("age"):
                        try:
                            ab = age_band_key(float(row["age"]))
                        except Exception:
                            ab = None
                        if ab and sex in ("M", "F"):
                            add_accum(f"CN_{ab}_{sex}", fw_full, fat_full)
                    if dx in ("MCI", "AD", "Dementia", "PD", "Epilepsy", "Glioma", "Meningioma", "Tumor", "SHIVA_cSVD", "SHIVA_Control"):
                        dx_k = "AD" if dx in ("AD", "Dementia") else ("Tumor" if dx in ("Glioma", "Meningioma", "Tumor") else dx)
                        add_accum(f"DX_{dx_k}", fw_full, fat_full)
            if done % 25 == 0 or done == len(shard_items):
                elap = time.time() - t0
                print(f"  [shard {args.shard:02d}] {done}/{len(shard_items)} ok={ok_cnt} elap={elap:.1f}s ({elap/done:.1f}s/scan eff)")

    # Write shard CSV
    csv_out = os.path.join(OUT_DIR, f"shard_{args.shard:02d}_rois.csv")
    all_keys = []
    seen = set()
    for r in records:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                all_keys.append(k)
    with open(csv_out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=all_keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(records)

    # Write compact WM-voxel arrays (float16)
    wm_out = os.path.join(OUT_DIR, f"shard_{args.shard:02d}_wm_vecs.npz")
    np.savez_compressed(
        wm_out,
        ids=np.array(wm_ids),
        fw=np.stack(wm_fw_list, axis=0) if wm_fw_list else np.zeros((0, 28241), dtype=np.float16),
        fat=np.stack(wm_fat_list, axis=0) if wm_fat_list else np.zeros((0, 28241), dtype=np.float16),
    )

    # Write 3D full-brain atlas accumulators
    acc_out = os.path.join(OUT_DIR, f"shard_{args.shard:02d}_atlas_accum.npz")
    save_dict = {}
    for k in sorted(accum_fw):
        save_dict[f"fw__{k}"] = accum_fw[k]
        save_dict[f"fat__{k}"] = accum_fat[k]
        save_dict[f"cnt__{k}"] = accum_cnt[k]
    np.savez_compressed(acc_out, **save_dict)

    print(f"SHARD {args.shard:02d} COMPLETE in {time.time()-t0:.1f}s | ok={ok_cnt}/{len(shard_items)} | keys={sorted(accum_fw.keys())}")

if __name__ == "__main__":
    main()
