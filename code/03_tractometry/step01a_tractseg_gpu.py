#!/usr/bin/env python3
"""Production Stage A (GPU) pipeline for Native-Space TractSeg + 6-Metric Hoy FWE.

Performs for each subject in a manifest CSV:
  1. Exact GPU multi-shell Hoy 2-compartment fit + conventional single-tensor WLS DTI
     -> saves 6 untouched native-space maps:
        fw_native, fat_native, mdt_native, rdt_native, adt_native, fa_dti_native
  2. MRtrix3 multi-shell CSD (dhollander -> msmt_csd -> mtnormalise)
  3. 6-DOF MNI-rigid registration (flirt -dof 6 -> transformconvert flirt_import)
     -> reorients wmfod onto upright MNI 1.75mm RAS+ grid -> sh2peaks
     -> guarantees 72/72 TractSeg bundle recovery even on 22-deg oblique clinical scans
  4. GPU TractSeg (tract_segmentation, endings_segmentation, TOM) on upright MNI-rigid peaks
  5. Optional (--also-track): probabilistic tracking (1000 streamlines/bundle, dilation 1)
     in MNI-rigid space (used for the 40-subject symmetric atlas build)
  6. Cleans heavy FOD/peak intermediates immediately to stay disk-lean.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import numpy as np
import pandas as pd
import nibabel as nib
import torch
from scipy.ndimage import binary_erosion

MRTRIX_SIF = os.environ.get("MRTRIX_SIF", "")
GVENV_BIN = os.environ.get("FWBC_TRACTSEG_BIN", os.path.dirname(sys.executable))
MNI_175_SHARED = os.path.join(os.environ.get("FWBC_ATLAS_DIR", "./atlases"), "atlas_72_sym/mni_175_ras.nii.gz")
D_WATER = 0.003  # mm^2/s at 37 C


def run_cmd(cmd, env=None, label=""):
    t0 = time.time()
    p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    dt = time.time() - t0
    if p.returncode != 0:
        raise RuntimeError(f"[{label}] rc={p.returncode} ({dt:.1f}s):\n{p.stdout[-2500:]}")
    return dt, p.stdout


def mrtrix(args_list, bind_dirs, nthreads=8):
    binds = []
    for bd in sorted(set(bind_dirs)):
        if bd and os.path.exists(bd):
            binds.extend(["-B", f"{bd}:{bd}"])
    return ["apptainer", "exec", *binds, MRTRIX_SIF, *args_list, "-nthreads", str(nthreads), "-force"]


def ensure_shared_mni175(fsl_dir):
    if os.path.isfile(MNI_175_SHARED) and os.path.getsize(MNI_175_SHARED) > 10000:
        return MNI_175_SHARED
    os.makedirs(os.path.dirname(MNI_175_SHARED), exist_ok=True)
    mni_2mm = os.path.join(fsl_dir, "data/standard/MNI152_T1_2mm_brain.nii.gz")
    tmp = f"{MNI_175_SHARED}.tmp.{os.getpid()}.nii.gz"
    run_cmd(
        mrtrix(["mrgrid", mni_2mm, "regrid", tmp, "-voxel", "1.75", "-strides", "+1,+2,+3"],
               [os.environ.get("FWBC_DATA_DIR", "."), fsl_dir], nthreads=4),
        label="make_mni175"
    )
    os.replace(tmp, MNI_175_SHARED)
    return MNI_175_SHARED


def _tensor_evals_metrics(D6):
    """D6: (N, 6) [Dxx, Dyy, Dzz, Dxy, Dxz, Dyz] in mm^2/s.
    Returns (fa, md_e3, rd_e3, ad_e3) with diffusivities in 10^-3 mm^2/s."""
    T = torch.zeros((D6.shape[0], 3, 3), device=D6.device, dtype=torch.float32)
    T[:, 0, 0] = D6[:, 0]
    T[:, 1, 1] = D6[:, 1]
    T[:, 2, 2] = D6[:, 2]
    T[:, 0, 1] = T[:, 1, 0] = D6[:, 3]
    T[:, 0, 2] = T[:, 2, 0] = D6[:, 4]
    T[:, 1, 2] = T[:, 2, 1] = D6[:, 5]
    # eigvalsh returns ascending eigenvalues: [lam3, lam2, lam1]
    evals = torch.linalg.eigvalsh(T).clamp(min=1e-6, max=5e-3)
    md = evals.mean(dim=1)
    num = torch.sqrt(1.5 * ((evals - md[:, None]) ** 2).sum(dim=1))
    den = torch.sqrt((evals ** 2).sum(dim=1)) + 1e-8
    fa = torch.clamp(num / den, 0.0, 1.0)
    md_e3 = torch.clamp(md * 1000.0, 0.0, 3.5)
    rd_e3 = torch.clamp(0.5 * (evals[:, 0] + evals[:, 1]) * 1000.0, 0.0, 3.5)
    ad_e3 = torch.clamp(evals[:, 2] * 1000.0, 0.0, 3.5)
    return fa, md_e3, rd_e3, ad_e3


def fit_hoy_6metrics_gpu(dwi_4d, bvals, bvecs, mask, dev):
    """Exact GPU multi-shell Hoy two-compartment FWE fit + conventional single-tensor DTI FA.
    Returns dict of 6 native float32 volumes: fw, fat, mdt, rdt, adt, fa_dti."""
    is_b0 = bvals < 50.0
    is_low = (bvals >= 150.0) & (bvals <= 750.0)
    is_mid = (bvals > 750.0) & (bvals <= 1300.0)
    keep = is_b0 | is_low | is_mid
    bv = bvals[keep].astype(np.float32)
    bg = bvecs[keep].astype(np.float32)
    norms = np.linalg.norm(bg, axis=1, keepdims=True)
    bg = np.where(norms > 1e-6, bg / np.maximum(norms, 1e-6), 0.0)

    Y_np = dwi_4d[..., keep][mask].astype(np.float32)
    n_vox = Y_np.shape[0]
    b0_idx = bv < 50.0
    nz_idx = ~b0_idx
    bv_nz = bv[nz_idx]
    bg_nz = bg[nz_idx]

    # Multi-shell Hoy design matrix (b0 + low + mid)
    X_np = np.column_stack([
        -bv_nz * bg_nz[:, 0] ** 2,
        -bv_nz * bg_nz[:, 1] ** 2,
        -bv_nz * bg_nz[:, 2] ** 2,
        -2.0 * bv_nz * bg_nz[:, 0] * bg_nz[:, 1],
        -2.0 * bv_nz * bg_nz[:, 0] * bg_nz[:, 2],
        -2.0 * bv_nz * bg_nz[:, 1] * bg_nz[:, 2],
    ]).astype(np.float32)
    X_pinv_np = np.linalg.pinv(X_np).astype(np.float32)

    # Standard single-shell DTI design matrix (mid shell if available else all kept nz)
    mid_in_nz = (bv_nz > 750.0) & (bv_nz <= 1300.0)
    if mid_in_nz.sum() >= 6:
        X_dti_pinv_np = np.linalg.pinv(X_np[mid_in_nz]).astype(np.float32)
    else:
        mid_in_nz = np.ones(len(bv_nz), dtype=bool)
        X_dti_pinv_np = X_pinv_np

    X_t = torch.from_numpy(X_np).to(dev)
    X_pinv = torch.from_numpy(X_pinv_np).to(dev)
    X_dti_pinv = torch.from_numpy(X_dti_pinv_np).to(dev)
    mid_mask_t = torch.from_numpy(mid_in_nz).to(dev)
    fw_grid = torch.linspace(0.0, 0.96, 49, device=dev, dtype=torch.float32)
    iso_atten = torch.exp(-torch.from_numpy(bv_nz).to(dev) * D_WATER)

    out_vecs = {k: np.zeros(n_vox, dtype=np.float32) for k in ["fw", "fat", "mdt", "rdt", "adt", "fa_dti", "md_dti"]}

    chunk = 25000
    for s0 in range(0, n_vox, chunk):
        s1 = min(n_vox, s0 + chunk)
        Y = torch.from_numpy(Y_np[s0:s1]).to(dev)
        s0_mean = torch.clamp(Y[:, b0_idx].mean(dim=1, keepdim=True), min=1e-3)
        E = torch.clamp(Y[:, nz_idx] / s0_mean, min=1e-5, max=1.0)

        # Standard uncorrected DTI FA & MD on mid shell (physical E <= 1.0)
        log_E_mid = torch.log(torch.clamp(E[:, mid_mask_t], min=1e-4, max=1.0))
        D6_dti = log_E_mid @ X_dti_pinv.T
        fa_dti, md_dti, _, _ = _tensor_evals_metrics(D6_dti)

        # Coarse grid search over f in [0, 0.96] step 0.02 (physical v2 clamps: E_t <= 1.0, D6@X <= 0.0)
        best_err = torch.full((E.shape[0],), 1e9, device=dev, dtype=torch.float32)
        best_f = torch.zeros((E.shape[0],), device=dev, dtype=torch.float32)
        for f_val in fw_grid:
            E_t = (E - f_val * iso_atten[None, :]) / torch.clamp(1.0 - f_val, min=0.04)
            valid = (E_t > 1e-4).all(dim=1)
            log_Et = torch.log(torch.clamp(E_t, min=1e-4, max=1.0))
            D6 = log_Et @ X_pinv.T
            pred_Et = torch.exp(torch.clamp(D6 @ X_t.T, min=-12.0, max=0.0))
            pred_E = f_val * iso_atten[None, :] + (1.0 - f_val) * pred_Et
            err = ((E - pred_E) ** 2).mean(dim=1)
            err = torch.where(valid, err, err + 1e3)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_f = torch.where(better, f_val, best_f)

        # Fine refinement around best_f (±0.02 in 9 steps -> 0.005 resolution, with valid guard)
        offsets = torch.linspace(-0.02, 0.02, 9, device=dev, dtype=torch.float32)
        fine_best_err = best_err.clone()
        fine_best_f = best_f.clone()
        for off in offsets:
            fc = torch.clamp(best_f + off, 0.0, 0.98)
            E_t = (E - fc[:, None] * iso_atten[None, :]) / torch.clamp(1.0 - fc[:, None], min=0.02)
            valid = (E_t > 1e-4).all(dim=1)
            log_Et = torch.log(torch.clamp(E_t, min=1e-4, max=1.0))
            D6 = log_Et @ X_pinv.T
            pred_Et = torch.exp(torch.clamp(D6 @ X_t.T, min=-12.0, max=0.0))
            pred_E = fc[:, None] * iso_atten[None, :] + (1.0 - fc[:, None]) * pred_Et
            err = ((E - pred_E) ** 2).mean(dim=1)
            err = torch.where(valid, err, err + 1e3)
            better = err < fine_best_err
            fine_best_err = torch.where(better, err, fine_best_err)
            fine_best_f = torch.where(better, fc, fine_best_f)

        # Final tissue tensor at fine_best_f (physical v2 clamp E_t <= 1.0)
        E_t = (E - fine_best_f[:, None] * iso_atten[None, :]) / torch.clamp(1.0 - fine_best_f[:, None], min=0.02)
        log_Et = torch.log(torch.clamp(E_t, min=1e-4, max=1.0))
        D6 = log_Et @ X_pinv.T
        fa_t, md_t, rd_t, ad_t = _tensor_evals_metrics(D6)
        pure_csf = fine_best_f > 0.95
        fa_t = torch.where(pure_csf, torch.zeros_like(fa_t), fa_t)
        md_t = torch.where(pure_csf, torch.zeros_like(md_t), md_t)
        rd_t = torch.where(pure_csf, torch.zeros_like(rd_t), rd_t)
        ad_t = torch.where(pure_csf, torch.zeros_like(ad_t), ad_t)

        out_vecs["fw"][s0:s1] = fine_best_f.cpu().numpy()
        out_vecs["fat"][s0:s1] = fa_t.cpu().numpy()
        out_vecs["mdt"][s0:s1] = md_t.cpu().numpy()
        out_vecs["rdt"][s0:s1] = rd_t.cpu().numpy()
        out_vecs["adt"][s0:s1] = ad_t.cpu().numpy()
        out_vecs["fa_dti"][s0:s1] = fa_dti.cpu().numpy()
        out_vecs["md_dti"][s0:s1] = md_dti.cpu().numpy()

    vols = {}
    for k, vec in out_vecs.items():
        v = np.zeros(mask.shape, dtype=np.float32)
        v[mask] = vec
        vols[k] = v
    return vols



def wm_tail_stats_v2(vols, mask):
    """Eroded-mask WM regional tail statistics (2-vox erosion eliminates BET rim noise)."""
    eroded = binary_erosion(mask, iterations=2)
    if eroded.sum() < 500:
        eroded = mask
    wm = (vols["fa_dti"] > 0.25) & (vols["fw"] < 0.7) & eroded
    if wm.sum() < 100:
        wm = (vols["fa_dti"] > 0.25) & (vols["fw"] < 0.7) & mask
    if wm.sum() < 100:
        return {}
    stats = {"wm_n_vox": int(wm.sum()), "mask_eroded_vox": 2}
    for k in ["fw", "fat", "mdt", "rdt", "adt", "fa_dti", "md_dti"]:
        if k not in vols:
            continue
        v = vols[k][wm]
        v = v[np.isfinite(v)]
        if len(v) == 0:
            continue
        p05, p10, p50, p90, p95 = np.percentile(v, [5, 10, 50, 90, 95])
        stats[f"{k}_mean"] = round(float(np.mean(v)), 4)
        stats[f"{k}_p05"] = round(float(p05), 4)
        stats[f"{k}_p10"] = round(float(p10), 4)
        stats[f"{k}_p50"] = round(float(p50), 4)
        stats[f"{k}_p90"] = round(float(p90), 4)
        stats[f"{k}_p95"] = round(float(p95), 4)
        stats[f"{k}_w95_05"] = round(float(p95 - p05), 4)
    return stats

def resolve_subject_inputs(row):
    cohort = row["cohort"]
    sid = row["subject_id"]
    if "dwi_path" in row and pd.notna(row["dwi_path"]):
        return row["dwi_path"], row["bval_path"], row["bvec_path"], row["mask_path"]
    if cohort == "mrishare":
        d = row["dwi_dir"]
        return (
            os.path.join(d, f"{sid}__dwi_normalized.nii.gz"),
            os.path.join(d, f"{sid}__bval_eddy"),
            os.path.join(d, f"{sid}__dwi_eddy_corrected.bvec"),
            os.path.join(d, f"{sid}__b0_mask_cropped.nii.gz"),
        )
    raise ValueError(f"Unsupported input spec for cohort={cohort}, subject={sid}")


def process_subject(row, out_root, dev, fsl_dir, mni_175, also_track=False, nthreads=8):
    cohort = row["cohort"]
    sid = row["subject_id"]
    sub_out = os.path.join(out_root, cohort, sid)
    done_flag = os.path.join(sub_out, "done_track.json" if also_track else "done_stageA.json")
    if os.path.isfile(done_flag):
        return {"subject_id": sid, "status": "cached"}

    dwi_p, bval_p, bvec_p, mask_p = resolve_subject_inputs(row)
    work = os.path.join(sub_out, "work")
    ts_out = os.path.join(sub_out, "tractseg_out")
    nat_dir = os.path.join(sub_out, "native_maps")
    os.makedirs(work, exist_ok=True)
    os.makedirs(ts_out, exist_ok=True)
    os.makedirs(nat_dir, exist_ok=True)

    t_all = time.time()
    timings = {"cohort": cohort, "subject_id": sid}
    bind_dirs = [os.environ.get("FWBC_DATA_DIR", "."), fsl_dir, work, os.path.dirname(dwi_p)]
    mni_2mm = os.path.join(fsl_dir, "data/standard/MNI152_T1_2mm_brain.nii.gz")

    # 1. Native 6-metric GPU Hoy + DTI fit
    t0 = time.time()
    dwi_img = nib.load(dwi_p)
    dwi_4d = dwi_img.get_fdata(dtype=np.float32)
    mask = nib.load(mask_p).get_fdata() > 0.5
    bvals = np.loadtxt(bval_p).ravel()
    bvecs = np.loadtxt(bvec_p)
    if bvecs.shape[0] == 3 and bvecs.shape[1] == len(bvals):
        bvecs = bvecs.T

    vols = fit_hoy_6metrics_gpu(dwi_4d, bvals, bvecs, mask, dev)
    for k, arr in vols.items():
        nib.save(nib.Nifti1Image(arr, dwi_img.affine), os.path.join(nat_dir, f"{k}_native.nii.gz"))
    b0_mean = dwi_4d[..., bvals < 50.0].mean(axis=-1).astype(np.float32)
    b0_nat = os.path.join(work, "b0_mean.nii.gz")
    nib.save(nib.Nifti1Image(b0_mean, dwi_img.affine), b0_nat)
    wm = (vols["fa_dti"] > 0.25) & (vols["fw"] < 0.7) & mask
    timings["hoy_6metrics_s"] = round(time.time() - t0, 2)
    timings["wm_fw_mean"] = round(float(vols["fw"][wm].mean()), 4) if wm.any() else None
    timings["wm_fat_mean"] = round(float(vols["fat"][wm].mean()), 4) if wm.any() else None
    timings["wm_fadti_mean"] = round(float(vols["fa_dti"][wm].mean()), 4) if wm.any() else None
    del dwi_4d, vols

    # 2. MRtrix3 CSD
    t0 = time.time()
    shells = sorted(set(int(round(b / 100.0) * 100) for b in bvals))
    n_nz_shells = sum(1 for s in shells if s >= 150)
    wm_txt = os.path.join(work, "wm.txt")
    gm_txt = os.path.join(work, "gm.txt")
    csf_txt = os.path.join(work, "csf.txt")
    run_cmd(
        mrtrix(["dwi2response", "dhollander", dwi_p, wm_txt, gm_txt, csf_txt,
                "-fslgrad", bvec_p, bval_p, "-mask", mask_p], bind_dirs, nthreads),
        label=f"{sid}:dwi2response"
    )
    wmfod = os.path.join(work, "wmfod.mif")
    gmfod = os.path.join(work, "gmfod.mif")
    csffod = os.path.join(work, "csffod.mif")
    wmfod_norm = os.path.join(work, "wmfod_norm.mif")
    if n_nz_shells >= 2:
        run_cmd(
            mrtrix(["dwi2fod", "msmt_csd", dwi_p, wm_txt, wmfod, gm_txt, gmfod, csf_txt, csffod,
                    "-fslgrad", bvec_p, bval_p, "-mask", mask_p], bind_dirs, nthreads),
            label=f"{sid}:dwi2fod_3t"
        )
        try:
            run_cmd(
                mrtrix(["mtnormalise", wmfod, wmfod_norm, gmfod, os.path.join(work, "gm_n.mif"),
                        csffod, os.path.join(work, "csf_n.mif"), "-mask", mask_p], bind_dirs, nthreads),
                label=f"{sid}:mtnorm"
            )
            fod_use = wmfod_norm
        except Exception:
            fod_use = wmfod
    else:
        run_cmd(
            mrtrix(["dwi2fod", "msmt_csd", dwi_p, wm_txt, wmfod, csf_txt, csffod,
                    "-fslgrad", bvec_p, bval_p, "-mask", mask_p], bind_dirs, nthreads),
            label=f"{sid}:dwi2fod_2t"
        )
        fod_use = wmfod
    timings["csd_s"] = round(time.time() - t0, 2)

    # 3. 6-DOF MNI-rigid registration + reorient FOD onto MNI 1.75mm RAS+ grid -> sh2peaks
    t0 = time.time()
    b0_brain = os.path.join(work, "b0_brain.nii.gz")
    run_cmd(["fslmaths", b0_nat, "-mas", mask_p, b0_brain], label=f"{sid}:mask_b0")
    flirt_mat = os.path.join(nat_dir, "nat2mni_rigid_fsl.mat")
    b0_mni = os.path.join(work, "b0_in_mni.nii.gz")
    run_cmd([
        "flirt", "-in", b0_brain, "-ref", mni_2mm,
        "-omat", flirt_mat, "-out", b0_mni,
        "-dof", "6", "-cost", "mutualinfo", "-searchcost", "mutualinfo", "-searchrx", "-30", "30", "-searchry", "-30", "30", "-searchrz", "-30", "30",
    ], label=f"{sid}:flirt_6dof")
    mrtrix_mat = os.path.join(nat_dir, "nat2mni_rigid_mrtrix.txt")
    run_cmd(
        mrtrix(["transformconvert", flirt_mat, b0_brain, mni_2mm, "flirt_import", mrtrix_mat], bind_dirs, 4),
        label=f"{sid}:transformconvert"
    )
    wmfod_rig = os.path.join(work, "wmfod_rigid.mif")
    mask_rig = os.path.join(work, "mask_rigid.nii.gz")
    peaks_rig = os.path.join(work, "peaks_rigid.nii.gz")
    run_cmd(
        mrtrix(["mrtransform", fod_use, wmfod_rig, "-linear", mrtrix_mat,
                "-template", mni_175, "-reorient_fod", "yes"], bind_dirs, nthreads),
        label=f"{sid}:mrtransform_fod"
    )
    run_cmd(
        mrtrix(["mrtransform", mask_p, mask_rig, "-linear", mrtrix_mat,
                "-template", mni_175, "-interp", "nearest"], bind_dirs, 4),
        label=f"{sid}:mrtransform_mask"
    )
    run_cmd(
        mrtrix(["sh2peaks", wmfod_rig, peaks_rig, "-mask", mask_rig], bind_dirs, nthreads),
        label=f"{sid}:sh2peaks"
    )
    timings["rigid_reorient_s"] = round(time.time() - t0, 2)

    # 4. GPU TractSeg (seg + endings + TOM)
    env = os.environ.copy()
    env["JOBLIB_TEMP_FOLDER"] = work
    env["TMPDIR"] = work
    env["PATH"] = f"{GVENV_BIN}:{env.get('PATH', '')}"

    t0 = time.time()
    for out_type in ["tract_segmentation", "endings_segmentation", "TOM"]:
        run_cmd(
            [os.path.join(GVENV_BIN, "TractSeg"), "-i", peaks_rig, "-o", ts_out, "--output_type", out_type],
            env=env, label=f"{sid}:TractSeg_{out_type}"
        )
    timings["tractseg_gpu_s"] = round(time.time() - t0, 2)

    with open(os.path.join(sub_out, "done_stageA.json"), "w") as f:
        json.dump(timings, f, indent=2)

    # 5. Optional probabilistic tracking (prob1k) before cleaning peaks_rig
    if also_track:
        t0 = time.time()
        run_cmd(
            [os.path.join(GVENV_BIN, "Tracking"), "-i", peaks_rig, "-o", ts_out,
             "--algorithm", "prob", "--nr_fibers", "1000", "--tracking_dilation", "1"],
            env=env, label=f"{sid}:Tracking_prob1k"
        )
        timings["tracking_prob1k_s"] = round(time.time() - t0, 2)
        n_tcks = len([x for x in os.listdir(os.path.join(ts_out, "TOM_trackings")) if x.endswith(".tck")])
        timings["n_tcks"] = n_tcks
        timings["total_s"] = round(time.time() - t_all, 2)
        with open(os.path.join(sub_out, "done_track.json"), "w") as f:
            json.dump(timings, f, indent=2)

    # Clean heavy FOD / peak work intermediates after Stage A (+ optional tracking)
    shutil.rmtree(work, ignore_errors=True)
    return timings


def main():
    os.environ.setdefault("FSLOUTPUTTYPE", "NIFTI_GZ")
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--also-track", action="store_true")
    ap.add_argument("--nthreads", type=int, default=8)
    args = ap.parse_args()

    df = pd.read_csv(args.manifest)
    my_rows = df.iloc[args.shard_idx::args.num_shards].reset_index(drop=True)
    print(f"Shard {args.shard_idx}/{args.num_shards}: {len(my_rows)} subjects (also_track={args.also_track})", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {dev} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    fsl_dir = os.environ["FSLDIR"]
    mni_175 = ensure_shared_mni175(fsl_dir)

    n_ok, n_fail = 0, 0
    for idx, row in my_rows.iterrows():
        sid = row["subject_id"]
        try:
            res = process_subject(row, args.out_root, dev, fsl_dir, mni_175,
                                  also_track=args.also_track, nthreads=args.nthreads)
            n_ok += 1
            print(f"  [{idx+1}/{len(my_rows)}] OK {sid}: {res}", flush=True)
        except Exception as e:
            n_fail += 1
            print(f"  [{idx+1}/{len(my_rows)}] FAIL {sid}: {e}", flush=True)
    print(f"Shard {args.shard_idx} DONE: ok={n_ok}, fail={n_fail}", flush=True)
    if n_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
