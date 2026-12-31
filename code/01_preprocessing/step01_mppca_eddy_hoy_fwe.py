#!/usr/bin/env python3
"""Step 1 Preprocessing: MP-PCA Denoising (MRtrix3 dwidenoise) before Gibbs Removal
across all major non-MP-PCA aging training cohorts (ds007522 N=290, ADNI-3 N=204, MCSA N=427).

Controlled single-variable change matching the validated ADNI-4 Step 1 pilot (302/302, aff_diff=0):
  1. MRtrix3 `dwidenoise` on FULL raw 4D multi-shell DWI inside a 5-voxel dilated baseline brain mask.
  2. Strip b > b_mid_max -> native C++ MRtrix3 `mrdegibbs` -> FSL `topup` (if rev-PE exists) ->
     exact baseline brain mask -> FSL `eddy_cuda` (on GPU) or `eddy_cpu` (on CPU) with
     `--repol --data_is_shelled` -> bit-exact parallel DIPY `FreeWaterTensorModel` (Hoy 2-shell) +
     single-shell 9-ch float16 feature extraction.
  3. Preserves exact metadata keys (`age`, `wmh_mask`, `wmh_frac`, `b_low`, `b_mid`, `te_ms`) from
     baseline `cache/{cohort}/{uid}.npz`, asserts shape match, writes atomically to
     `cache_step1_mppca/{cohort}/{uid}.npz` + per-subject QC JSON in `cache_step1_mppca/qc_{cohort}/`.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
import shutil
import sys
import tempfile
import time

import nibabel as nib
import numpy as np
from dipy.core.gradients import gradient_table
from dipy.reconst import fwdti
from dipy.reconst.dti import TensorModel
from scipy.ndimage import binary_dilation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fwe_cache_lib import load_bvals_bvecs
from preproc_and_cache_hybrid import (
    BASE,
    PE_MAP,
    run_cmd,
    load_json,
    get_trt,
    find_rev_pe,
    extract_first_b0,
)

MRTRIX_SIF = os.environ.get("MRTRIX_SIF", "")


def _fit_hoy_chunk(args):
    bvals_ms, bvecs_ms, chunk_2d = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    gtab_ms = gradient_table(bvals_ms, bvecs=bvecs_ms)
    fw_fit = fwdti.FreeWaterTensorModel(gtab_ms).fit(chunk_2d.astype(np.float64))
    return np.clip(np.nan_to_num(fw_fit.model_params[..., 12], nan=0.0), 0.0, 1.0).astype(np.float32)


def fit_ms_fw_and_extract_ss_parallel(
    dwi_4d, bvals, bvecs, mask, affine, zooms, nthreads=8,
    b_low_min=150.0, b_low_max=800.0, b_mid_min=850.0, b_mid_max=1250.0,
    wm_mask=None,
):
    b_clean = np.where(bvals < 50.0, 0.0, bvals)
    is_b0 = (b_clean == 0.0)
    is_low = (b_clean >= b_low_min) & (b_clean <= b_low_max)
    is_mid = (b_clean >= b_mid_min) & (b_clean <= b_mid_max)
    if is_b0.sum() < 1 or is_low.sum() < 4 or is_mid.sum() < 6:
        raise ValueError(f"Insufficient shells: b0={is_b0.sum()}, low={is_low.sum()}, mid={is_mid.sum()}")

    keep_ms = is_b0 | is_low | is_mid
    bvals_ms = b_clean[keep_ms]
    bvecs_ms = bvecs[keep_ms]
    vox_ms = dwi_4d[..., keep_ms][mask]
    n_workers = max(1, min(int(nthreads), max(1, len(vox_ms) // 500)))
    if n_workers == 1:
        fw_vox = _fit_hoy_chunk((bvals_ms, bvecs_ms, vox_ms))
    else:
        chunks = [c for c in np.array_split(vox_ms, n_workers * 2) if len(c) > 0]
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            parts = list(ex.map(_fit_hoy_chunk, [(bvals_ms, bvecs_ms, c) for c in chunks]))
        fw_vox = np.concatenate(parts, axis=0)
    fw = np.zeros(mask.shape, dtype=np.float32)
    fw[mask] = fw_vox

    keep_ss = is_b0 | is_mid
    dwi_ss = dwi_4d[..., keep_ss].astype(np.float32, copy=False)
    b0 = dwi_4d[..., is_b0].mean(axis=-1).astype(np.float32)
    b1000 = dwi_4d[..., is_mid].astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        att = b1000 / np.maximum(b0[..., None], 1e-6)
    att = np.clip(np.nan_to_num(att, nan=0.0, posinf=1.5, neginf=0.0), 0.0, 1.5)
    s1000_mean = att.mean(axis=-1)
    s1000_std = att.std(axis=-1)

    gtab_ss = gradient_table(b_clean[keep_ss], bvecs=bvecs[keep_ss])
    dt_fit = TensorModel(gtab_ss, fit_method="WLS").fit(dwi_ss, mask=mask)
    fa = np.clip(np.nan_to_num(dt_fit.fa, nan=0.0), 0.0, 1.0).astype(np.float32)
    evals = np.clip(np.nan_to_num(dt_fit.evals, nan=0.0), 0.0, 5.0e-3).astype(np.float32)
    l1 = evals[..., 0] * 1e3
    l2 = evals[..., 1] * 1e3
    l3 = evals[..., 2] * 1e3
    rd = 0.5 * (l2 + l3)
    md = (l1 + l2 + l3) / 3.0

    wm_ref = mask & (fa > 0.55) & (md < 1.2) & (b0 > 0)
    if wm_ref.sum() < 50:
        wm_ref = mask & (b0 > 0)
    s_wm = float(np.median(b0[wm_ref]))
    csf_ref = mask & (md > 2.2) & (b0 > s_wm)
    if csf_ref.sum() >= 50:
        s_csf = float(np.percentile(b0[csf_ref], 90))
    else:
        s_csf = float(np.percentile(b0[mask & (b0 > 0)], 98))
    b0_norm = np.clip((b0 - s_wm) / max(s_csf - s_wm, 1e-6), -1.0, 3.0).astype(np.float32)

    feats = np.stack([b0_norm, s1000_mean, s1000_std, fa, md, l1, rd, l2, l3], axis=0)
    feats[:, ~mask] = 0.0
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16)

    if wm_mask is None:
        wm_mask = (fa > 0.25) & (md < 1.2) & mask
    else:
        wm_mask = wm_mask & mask

    return {
        "feats": feats,
        "fw_target": fw.astype(np.float16),
        "mask": mask.astype(np.uint8),
        "wm_mask": wm_mask.astype(np.uint8),
        "wmh_mask": np.zeros(mask.shape, dtype=np.uint8),
        "affine": np.asarray(affine, dtype=np.float32),
        "zooms": np.asarray(zooms[:3], dtype=np.float32),
        "b_low_med": np.float32(np.median(b_clean[is_low])),
        "b_mid_med": np.float32(np.median(b_clean[is_mid])),
    }


def _corr_mae_bias(a, b, m):
    if m.sum() < 20:
        return None, None, None
    va = a[m].astype(np.float64)
    vb = b[m].astype(np.float64)
    r = float(np.corrcoef(va, vb)[0, 1]) if (va.std() > 1e-8 and vb.std() > 1e-8) else np.nan
    mae = float(np.mean(np.abs(va - vb)))
    bias = float(np.mean(va - vb))
    return round(r, 5), round(mae, 5), round(bias, 5)


def process_one(row, nthreads=8):
    coh = row["cohort"]
    uid = row["uid"]
    dwi_p = row["dwi_path"]
    bval_p = row.get("bval_path") or dwi_p.replace(".nii.gz", ".bval")
    bvec_p = row.get("bvec_path") or dwi_p.replace(".nii.gz", ".bvec")
    json_p = row.get("json_path") or dwi_p.replace(".nii.gz", ".json")
    b_low_min = float(row.get("b_low_min") or 150.0)
    b_low_max = float(row.get("b_low_max") or 800.0)
    b_mid_min = float(row.get("b_mid_min") or 850.0)
    b_mid_max = float(row.get("b_mid_max") or 1250.0)

    orig_p = os.path.join(BASE, "cache", coh, f"{uid}.npz")
    out_dir = os.path.join(BASE, "cache_step1_mppca", coh)
    qc_dir = os.path.join(BASE, "cache_step1_mppca", f"qc_{coh}")
    out_p = os.path.join(out_dir, f"{uid}.npz")
    qc_p = os.path.join(qc_dir, f"{uid}.json")
    if os.path.isfile(out_p) and os.path.isfile(qc_p):
        return {"cohort": coh, "uid": uid, "status": "cached"}

    if not (os.path.isfile(dwi_p) and os.path.isfile(bval_p) and os.path.isfile(bvec_p) and os.path.isfile(orig_p)):
        raise FileNotFoundError(f"Missing input files for {coh}/{uid}")

    bvals, bvecs = load_bvals_bvecs(bval_p, bvec_p)
    b_clean = np.where(bvals < 50.0, 0.0, bvals)
    is_b0 = b_clean == 0.0
    is_low = (b_clean >= b_low_min) & (b_clean <= b_low_max)
    is_mid = (b_clean >= b_mid_min) & (b_clean <= b_mid_max)
    idx_keep = np.where(is_b0 | is_low | is_mid)[0]
    if is_b0.sum() < 1 or is_low.sum() < 4 or is_mid.sum() < 6:
        raise ValueError(f"{coh}/{uid}: insufficient shells b0={is_b0.sum()} low={is_low.sum()} mid={is_mid.sum()}")

    orig = dict(np.load(orig_p))
    orig_mask = orig["mask"] > 0
    orig_fw = orig["fw_target"].astype(np.float32)
    orig_wm = orig["wm_mask"] > 0
    orig_wmh = (orig["wmh_mask"] > 0) if "wmh_mask" in orig else np.zeros_like(orig_mask)
    orig_topup = int(orig["used_topup"]) if "used_topup" in orig else 0

    dwi_meta = load_json(json_p) if os.path.isfile(json_p) else {}
    pe = dwi_meta.get("PhaseEncodingDirection", "j-")
    if pe not in PE_MAP:
        pe = "j-"
    trt = get_trt(dwi_meta)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(nthreads)
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["FSLOUTPUTTYPE"] = "NIFTI_GZ"

    work = tempfile.mkdtemp(prefix=f"s1sc_{coh}_{uid}_", dir=os.environ.get("TMPDIR", "/tmp"))
    t_all = time.time()
    try:
        mask_p = os.path.join(work, "orig_mask.nii.gz")
        mask_dil_p = os.path.join(work, "orig_mask_dil5.nii.gz")
        dwi_hdr = nib.load(dwi_p)
        nib.save(nib.Nifti1Image(orig_mask.astype(np.uint8), dwi_hdr.affine), mask_p)
        mask_dil = binary_dilation(orig_mask, iterations=5).astype(np.uint8)
        nib.save(nib.Nifti1Image(mask_dil, dwi_hdr.affine), mask_dil_p)

        # 1. MP-PCA on FULL raw 4D multi-shell DWI inside 5-voxel dilated brain mask
        t0 = time.time()
        den_nii = os.path.join(work, "dwi_mppca.nii.gz")
        noise_nii = os.path.join(work, "mppca_noise.nii.gz")
        binds = ["-B", f"{BASE}:{BASE}", "-B", f"{work}:{work}"]
        run_cmd([
            "apptainer", "exec", *binds, MRTRIX_SIF,
            "dwidenoise", dwi_p, den_nii, "-mask", mask_dil_p, "-noise", noise_nii,
            "-nthreads", str(nthreads), "-force",
        ], env=env)
        t_mppca = round(time.time() - t0, 2)

        den_img = nib.load(den_nii)
        noise_vol = nib.load(noise_nii).get_fdata(dtype=np.float32)
        sigma_med = float(np.median(noise_vol[orig_mask])) if orig_mask.any() else np.nan

        # 2. Strip b > b_mid_max -> MRtrix3 C++ mrdegibbs
        t0 = time.time()
        sub_4d = np.stack(
            [np.asarray(den_img.dataobj[..., int(i)], dtype=np.float32) for i in idx_keep],
            axis=-1,
        )
        b0_sub_idx = np.where(b_clean[idx_keep] == 0.0)[0]
        b0_med_wm = float(np.median(sub_4d[..., b0_sub_idx].mean(axis=-1)[orig_wm])) if orig_wm.any() else np.nan
        snr_b0 = round(b0_med_wm / max(sigma_med, 1e-6), 2) if np.isfinite(sigma_med) else None

        sub_pre_dg = os.path.join(work, "dwi_sub_predg.nii.gz")
        sub_nii = os.path.join(work, "dwi_sub.nii.gz")
        sub_bval = os.path.join(work, "dwi_sub.bval")
        sub_bvec = os.path.join(work, "dwi_sub.bvec")
        nib.save(nib.Nifti1Image(sub_4d, den_img.affine), sub_pre_dg)
        run_cmd([
            "apptainer", "exec", *binds, MRTRIX_SIF,
            "mrdegibbs", sub_pre_dg, sub_nii, "-nthreads", str(nthreads), "-force",
        ], env=env)
        os.remove(sub_pre_dg)
        os.remove(den_nii)
        sub_4d = nib.load(sub_nii).get_fdata(dtype=np.float32)
        np.savetxt(sub_bval, bvals[idx_keep][None, :], fmt="%.1f")
        np.savetxt(sub_bvec, bvecs[idx_keep].T, fmt="%.6f")
        t_gibbs = round(time.time() - t0, 2)

        # 3. Optional topup (strictly matching baseline topup usage!)
        acqp_p = os.path.join(work, "acqparams.txt")
        idx_p = os.path.join(work, "index.txt")
        with open(idx_p, "w") as f:
            f.write(" ".join(["1"] * len(idx_keep)) + "\n")

        use_topup = False
        if orig_topup:
            rev_p = row.get("rev_b0_path") or None
            rev_meta = load_json(row["rev_json_path"]) if (row.get("rev_json_path") and os.path.isfile(row["rev_json_path"])) else None
            if not (rev_p and os.path.isfile(rev_p)):
                rev_p, rev_meta = find_rev_pe(dwi_p, dwi_meta, den_img.shape[:3], den_img.header.get_zooms()[:3])
            if rev_p is not None and rev_meta is not None:
                try:
                    b0_main = sub_4d[..., b0_sub_idx[0]]
                    b0_rev = extract_first_b0(rev_p)
                    pair_p = os.path.join(work, "b0_pair.nii.gz")
                    nib.save(nib.Nifti1Image(np.stack([b0_main, b0_rev], axis=-1), den_img.affine), pair_p)
                    pe_v = PE_MAP[pe]
                    rev_pe_v = PE_MAP[rev_meta["PhaseEncodingDirection"]]
                    rev_trt = get_trt(rev_meta)
                    with open(acqp_p, "w") as f:
                        f.write(f"{pe_v[0]} {pe_v[1]} {pe_v[2]} {trt:.6f}\n")
                        f.write(f"{rev_pe_v[0]} {rev_pe_v[1]} {rev_pe_v[2]} {rev_trt:.6f}\n")
                    cnf = "b02b0.cnf" if all(d % 2 == 0 for d in den_img.shape[:3]) else "b02b0_1.cnf"
                    run_cmd([
                        "topup", f"--imain={pair_p}", f"--datain={acqp_p}", f"--config={cnf}",
                        f"--out={work}/topup_res", f"--iout={work}/hifi_b0", f"--nthr={nthreads}",
                    ], env=env)
                    use_topup = True
                except Exception as e_top:
                    print(f"  WARN topup {coh}/{uid}: {e_top}", flush=True)
                    use_topup = False
        if not use_topup:
            pe_v = PE_MAP[pe]
            with open(acqp_p, "w") as f:
                f.write(f"{pe_v[0]} {pe_v[1]} {pe_v[2]} {trt:.6f}\n")

        # 4. FSL eddy_cuda (GPU) or eddy_cpu (CPU)
        t0 = time.time()
        use_cuda = os.environ.get("CUDA_VISIBLE_DEVICES", "") not in ("", "NoDevFiles") and shutil.which("eddy_cuda") is not None
        eddy_bin = "eddy_cuda" if use_cuda else "eddy_cpu"
        eddy_cmd = [
            eddy_bin, f"--imain={sub_nii}", f"--mask={mask_p}",
            f"--acqp={acqp_p}", f"--index={idx_p}",
            f"--bvecs={sub_bvec}", f"--bvals={sub_bval}",
            "--repol", "--data_is_shelled",
            f"--out={work}/eddy_corr",
        ]
        if not use_cuda:
            eddy_cmd.append(f"--nthr={nthreads}")
        if use_topup:
            eddy_cmd.append(f"--topup={work}/topup_res")
        run_cmd(eddy_cmd, env=env)
        t_eddy = round(time.time() - t0, 2)

        # 5. Bit-exact parallel DIPY Hoy 2-shell FWE + single-shell 9-ch features
        t0 = time.time()
        eddy_img = nib.load(f"{work}/eddy_corr.nii.gz")
        eddy_4d = eddy_img.get_fdata(dtype=np.float32)
        rot_bv = f"{work}/eddy_corr.eddy_rotated_bvecs"
        bv, bg = load_bvals_bvecs(sub_bval, rot_bv if os.path.isfile(rot_bv) else sub_bvec)
        res = fit_ms_fw_and_extract_ss_parallel(
            eddy_4d, bv, bg, orig_mask, eddy_img.affine, eddy_img.header.get_zooms()[:3],
            nthreads=nthreads, b_low_min=b_low_min, b_low_max=b_low_max,
            b_mid_min=b_mid_min, b_mid_max=b_mid_max, wm_mask=None,
        )
        t_hoy = round(time.time() - t0, 2)

        assert res["fw_target"].shape == orig_fw.shape, f"{coh}/{uid}: shape mismatch {res['fw_target'].shape} vs {orig_fw.shape}"
        aff_diff = float(np.max(np.abs(res["affine"] - orig["affine"])))
        res["used_topup"] = np.uint8(1 if use_topup else 0)
        for keep_k in ("age", "wmh_mask", "wmh_frac", "b_low", "b_mid", "te_ms"):
            if keep_k in orig:
                res[keep_k] = orig[keep_k]

        os.makedirs(out_dir, exist_ok=True)
        os.makedirs(qc_dir, exist_ok=True)
        tmp = f"{out_p}.tmp.{os.getpid()}.npz"
        np.savez_compressed(tmp, **res)
        os.replace(tmp, out_p)

        fw_new = res["fw_target"].astype(np.float32)
        wm_both = orig_wm & (res["wm_mask"] > 0)
        r_wm, mae_wm, bias_wm = _corr_mae_bias(fw_new, orig_fw, wm_both)

        qc = {
            "cohort": coh, "uid": uid, "status": "ok",
            "n_vols_raw": int(len(bvals)), "n_vols_kept": int(len(idx_keep)),
            "used_topup": int(use_topup), "orig_topup": int(orig_topup), "eddy_bin": eddy_bin,
            "aff_diff": round(aff_diff, 6),
            "sigma_med": round(sigma_med, 3) if np.isfinite(sigma_med) else None, "snr_b0_wm": snr_b0,
            "wm_r": r_wm, "wm_mae": mae_wm, "wm_bias": bias_wm,
            "wm_sd_orig": round(float(orig_fw[wm_both].std()), 5) if wm_both.any() else None,
            "wm_sd_mppca": round(float(fw_new[wm_both].std()), 5) if wm_both.any() else None,
            "t_mppca_s": t_mppca, "t_gibbs_s": t_gibbs, "t_eddy_s": t_eddy, "t_hoy_s": t_hoy,
            "t_total_s": round(time.time() - t_all, 2),
        }
        with open(qc_p, "w") as fh:
            json.dump(qc, fh, indent=2)
        return qc
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--slice-start", type=int, default=0)
    ap.add_argument("--slice-end", type=int, default=0, help="0 = end of manifest")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--nthreads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.manifest), delimiter="\t"))
    end = args.slice_end if args.slice_end > 0 else len(rows)
    sub = rows[args.slice_start : end]
    shard = sub[args.shard_idx :: args.num_shards]
    if args.limit > 0:
        shard = shard[: args.limit]
    print(f"[Step1-Scale-MPPCA] slice=[{args.slice_start}:{end}] shard {args.shard_idx}/{args.num_shards}: {len(shard)} / {len(rows)} scans", flush=True)

    n_ok, n_skip, n_fail = 0, 0, 0
    for i, r in enumerate(shard):
        try:
            qc = process_one(r, nthreads=args.nthreads)
            if qc["status"] == "cached":
                n_skip += 1
            else:
                n_ok += 1
                print(
                    f"[{i+1}/{len(shard)}] {qc['cohort']}/{qc['uid']} ({qc['eddy_bin']}) | snr={qc['snr_b0_wm']} | "
                    f"wm_r={qc['wm_r']} mae={qc['wm_mae']} bias={qc['wm_bias']} | {qc['t_total_s']}s",
                    flush=True,
                )
        except Exception as e:
            n_fail += 1
            print(f"[{i+1}/{len(shard)}] {r['cohort']}/{r['uid']} FAILED -> {e}", file=sys.stderr, flush=True)
    print(f"[Step1-Scale-MPPCA] shard {args.shard_idx} DONE: ok={n_ok}, skip={n_skip}, fail={n_fail}", flush=True)
    if n_fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
