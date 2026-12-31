import os
import numpy as np
import nibabel as nib
from dipy.core.gradients import gradient_table
from dipy.reconst import fwdti
from dipy.reconst.dti import TensorModel


def load_bvals_bvecs(bval_p, bvec_p):
    bvals = np.ravel(np.loadtxt(bval_p, dtype=np.float64))
    bvecs = np.loadtxt(bvec_p, dtype=np.float64)
    if bvecs.shape[0] == 3 and bvecs.shape[1] != 3:
        bvecs = bvecs.T
    return bvals, bvecs


def fit_ms_fw_and_extract_ss(dwi_4d, bvals, bvecs, mask, affine, zooms,
                             b_low_min=150.0, b_low_max=800.0,
                             b_mid_min=900.0, b_mid_max=1150.0,
                             wm_mask=None):
    """
    Zero-leakage pipeline:
      1. Ground truth fw_target: dipy FreeWaterTensorModel (Hoy) fitted on
         b0 + low-b [b_low_min, b_low_max] + b1000 [b_mid_min, b_mid_max].
         Strictly excludes b > b_mid_max (no kurtosis bias!).
      2. Input features (9-ch float16): computed STRICTLY from b0 + b1000 ONLY!
         Channels: [b0_norm, s1000_mean, s1000_std, fa, md, l1, rd, l2, l3]
    """
    b_clean = np.where(bvals < 50.0, 0.0, bvals)
    is_b0 = (b_clean == 0.0)
    is_low = (b_clean >= b_low_min) & (b_clean <= b_low_max)
    is_mid = (b_clean >= b_mid_min) & (b_clean <= b_mid_max)
    if is_b0.sum() < 1 or is_low.sum() < 4 or is_mid.sum() < 6:
        raise ValueError(
            f"Insufficient shells: b0={is_b0.sum()}, low={is_low.sum()}, mid={is_mid.sum()}"
        )

    # 1. Multi-shell ground truth Hoy FWE
    keep_ms = is_b0 | is_low | is_mid
    gtab_ms = gradient_table(b_clean[keep_ms], bvecs=bvecs[keep_ms])
    dwi_ms = dwi_4d[..., keep_ms]
    fw_fit = fwdti.FreeWaterTensorModel(gtab_ms).fit(dwi_ms[mask].astype(np.float64))
    fw = np.zeros(mask.shape, dtype=np.float32)
    fw[mask] = np.clip(np.nan_to_num(fw_fit.model_params[..., 12], nan=0.0), 0.0, 1.0)

    # 2. Single-shell (b0 + b1000 ONLY) 9-channel rotation-invariant features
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

    # Robust subject-normalized b0 (WM ~ 0, CSF ~ 1)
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
