#!/usr/bin/env python3
"""Shard worker: Register native T1w -> FSL MNI152_T1_2mm (91x109x91) via DIPY Affine + SyN,
and warp SHiVAi WMH & PVS masks (volume-preserving 0.65 mm prefilter + linear warp) into MNI152 2mm space.
Outputs ONLY aggregate shard sums (zero individual warped masks kept on disk).
"""
import argparse
import glob
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import nibabel as nib
from nibabel.processing import resample_to_output
from scipy.ndimage import gaussian_filter

warnings.filterwarnings('ignore')
import logging
logging.getLogger().setLevel(logging.WARNING)
logging.getLogger('dipy').setLevel(logging.WARNING)

FSL_STD = os.path.join(os.environ.get('FSLDIR', '/usr/local/fsl'), 'data/standard')
T1_TEMPLATE = f'{FSL_STD}/MNI152_T1_2mm.nii.gz'
BM_TEMPLATE = f'{FSL_STD}/MNI152_T1_2mm_brain_mask.nii.gz'

_G = {}


def _norm_t1(arr):
    a = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    pos = a[a > 0]
    if len(pos) < 100:
        return a
    p99 = float(np.percentile(pos, 99.5))
    if p99 > 0:
        a = np.clip(a / p99, 0.0, 1.2)
    return a


def _init_worker():
    from dipy.align.imaffine import MutualInformationMetric, AffineRegistration
    from dipy.align.imwarp import SymmetricDiffeomorphicRegistration
    from dipy.align.metrics import CCMetric

    im_t = nib.load(T1_TEMPLATE)
    bm = nib.load(BM_TEMPLATE).get_fdata() > 0.5
    _G['static'] = _norm_t1(im_t.get_fdata())
    _G['static_aff'] = im_t.affine.astype(np.float64)
    _G['static_shape'] = im_t.shape[:3]
    _G['bm'] = bm
    _G['affreg'] = AffineRegistration(
        metric=MutualInformationMetric(nbins=32, sampling_proportion=0.25),
        level_iters=[100, 50, 15],
        sigmas=[3.0, 1.0, 0.0],
        factors=[4, 2, 1],
        verbosity=0,
    )
    _G['sdr'] = SymmetricDiffeomorphicRegistration(CCMetric(3), level_iters=[15, 10, 5])


def _find_t1(cohort, sid):
    if cohort == 'adni4':
        raw_root = os.environ.get('FWBC_RAW_DIR', './workspace/raw')
        base = f'{raw_root}/adni4_bids/{sid}'
    elif cohort == 'scan_dti':
        raw_root = os.environ.get('FWBC_RAW_DIR', './workspace/raw')
        base = f'{raw_root}/scan_dti_bids/{sid}'
    elif cohort == 'adni3':
        raw_root = os.environ.get('FWBC_RAW_DIR', './workspace/raw')
        base = f'{raw_root}/adni3_anat_bids/{sid}'
    elif cohort == 'clariti':
        raw_root = os.environ.get('FWBC_RAW_DIR', './workspace/raw')
        base = f'{raw_root}/clariti_anat_bids/{sid}'
    elif cohort == 'ds007522_pan':
        raw_root = os.environ.get('FWBC_RAW_DIR', './workspace/raw')
        base = f'{raw_root}/pan_anat_bids/{sid}'
    else:
        return None
    for pat in [f'{base}/anat/*T1w.nii.gz', f'{base}/*/anat/*T1w.nii.gz', f'{base}/anat/*T1*.nii.gz']:
        fs = sorted(glob.glob(pat))
        if fs:
            return fs[0]
    return None


def _find_masks(cohort, sid, aux_masks_dir):
    wmh_p, pvs_p = None, None
    if cohort == 'adni4':
        shivai_root = os.environ.get('FWBC_SHIVAI_DIR', './workspace/shivai')
        pw = f'{shivai_root}/adni4_wmh/{sid}/labelled_wmh_t1-native-space.nii.gz'
        pp = f'{shivai_root}/adni4_pvs/pvs/{sid}/labelled_pvs_t1-native-space.nii.gz'
        if os.path.exists(pw): wmh_p = pw
        if os.path.exists(pp): pvs_p = pp
    elif cohort == 'scan_dti':
        shivai_root = os.environ.get('FWBC_SHIVAI_DIR', './workspace/shivai')
        pw = f'{shivai_root}/scan_wmh_pvs/wmh/{sid}/labelled_wmh_t1-native-space.nii.gz'
        pp = f'{shivai_root}/scan_wmh_pvs/pvs/{sid}/labelled_pvs_t1-native-space.nii.gz'
        if os.path.exists(pw): wmh_p = pw
        if os.path.exists(pp): pvs_p = pp
    else:
        pw = f'{aux_masks_dir}/{cohort}/wmh/{sid}_labelled_wmh_t1.nii.gz'
        pp = f'{aux_masks_dir}/{cohort}/pvs/{sid}_labelled_pvs_t1.nii.gz'
        if os.path.exists(pw): wmh_p = pw
        if os.path.exists(pp): pvs_p = pp
    return wmh_p, pvs_p


def _process_one(task):
    cohort, sid, t1_p, wmh_p, pvs_p = task
    from dipy.align.imaffine import AffineMap, transform_centers_of_mass
    from dipy.align.transforms import TranslationTransform3D, RigidTransform3D, AffineTransform3D

    try:
        im_t1 = nib.load(t1_p)
        im_t1_2mm = resample_to_output(im_t1, voxel_sizes=(2.0, 2.0, 2.0), order=1)
        mov = _norm_t1(im_t1_2mm.get_fdata())
        mov_aff = im_t1_2mm.affine.astype(np.float64)

        static = _G['static']
        static_aff = _G['static_aff']
        affreg = _G['affreg']

        c_of_mass = transform_centers_of_mass(static, static_aff, mov, mov_aff)
        t_trans = affreg.optimize(static, mov, TranslationTransform3D(), None, static_aff, mov_aff, starting_affine=c_of_mass.affine)
        t_rigid = affreg.optimize(static, mov, RigidTransform3D(), None, static_aff, mov_aff, starting_affine=t_trans.affine)
        t_aff   = affreg.optimize(static, mov, AffineTransform3D(), None, static_aff, mov_aff, starting_affine=t_rigid.affine)

        mov_aff_img = t_aff.transform(mov)
        mapping = _G['sdr'].optimize(static, mov_aff_img)
        warped_t1 = mapping.transform(mov_aff_img).astype(np.float32)

        bm = _G['bm']
        r_qc = float(np.corrcoef(warped_t1[bm], static[bm])[0, 1])
        if not np.isfinite(r_qc) or r_qc < 0.45:
            return (cohort, False, r_qc, None, None, None)

        def _warp_mask(mp):
            if mp is None:
                return None
            im_m = nib.load(mp)
            d = (im_m.get_fdata() > 0.5).astype(np.float32)
            zooms = tuple(float(z) for z in im_m.header.get_zooms()[:3])
            sig = tuple(0.65 / max(z, 0.25) for z in zooms)
            d_filt = gaussian_filter(d, sigma=sig)
            amap = AffineMap(
                t_aff.affine,
                domain_grid_shape=_G['static_shape'],
                domain_grid2world=static_aff,
                codomain_grid_shape=d_filt.shape,
                codomain_grid2world=im_m.affine.astype(np.float64),
            )
            m_aff = amap.transform(d_filt, interpolation='linear')
            m_syn = mapping.transform(m_aff, interpolation='linear')
            return np.clip(m_syn.astype(np.float32), 0.0, 1.0)

        w_out = _warp_mask(wmh_p)
        p_out = _warp_mask(pvs_p)
        return (cohort, True, r_qc, warped_t1, w_out, p_out)
    except Exception:
        return (cohort, False, np.nan, None, None, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--aux-masks', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--shard', type=int, required=True)
    ap.add_argument('--nshards', type=int, required=True)
    ap.add_argument('--workers', type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    df = pd.read_csv(args.manifest).drop_duplicates(['cohort', 'bids_id']).reset_index(drop=True)
    sub_df = df.iloc[args.shard::args.nshards].reset_index(drop=True)

    tasks = []
    n_missing_t1 = 0
    for _, row in sub_df.iterrows():
        coh = str(row['cohort'])
        sid = str(row['bids_id'])
        t1_p = _find_t1(coh, sid)
        wmh_p, pvs_p = _find_masks(coh, sid, args.aux_masks)
        if t1_p is None or (wmh_p is None and pvs_p is None):
            n_missing_t1 += 1
            continue
        tasks.append((coh, sid, t1_p, wmh_p, pvs_p))

    print(f'[Shard {args.shard}/{args.nshards}] queued={len(tasks)}, missing_t1_or_masks={n_missing_t1}', flush=True)

    im_t = nib.load(T1_TEMPLATE)
    shp = im_t.shape[:3]
    cohorts = sorted(df['cohort'].unique().tolist())
    sum_wmh = {c: np.zeros(shp, dtype=np.float64) for c in cohorts}
    sum_pvs = {c: np.zeros(shp, dtype=np.float64) for c in cohorts}
    sum_t1  = np.zeros(shp, dtype=np.float64)
    n_wmh   = {c: 0 for c in cohorts}
    n_pvs   = {c: 0 for c in cohorts}
    n_t1    = 0
    n_fail  = 0
    r_list  = []

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
        for done_i, (coh, ok, r_qc, wt1, wm, pm) in enumerate(ex.map(_process_one, tasks, chunksize=1), 1):
            if not ok:
                n_fail += 1
                continue
            r_list.append(r_qc)
            sum_t1 += wt1
            n_t1 += 1
            if wm is not None:
                sum_wmh[coh] += wm
                n_wmh[coh] += 1
            if pm is not None:
                sum_pvs[coh] += pm
                n_pvs[coh] += 1
            if done_i % 20 == 0 or done_i == len(tasks):
                print(f'  [Shard {args.shard}] {done_i}/{len(tasks)} done ({time.time()-t0:.1f}s), ok={n_t1}, fail={n_fail}, med_r={np.median(r_list):.3f}', flush=True)

    save_d = {
        'affine': im_t.affine.astype(np.float64),
        'sum_t1': sum_t1,
        'n_t1': np.int64(n_t1),
        'n_fail': np.int64(n_fail),
        'r_list': np.array(r_list, dtype=np.float32),
    }
    for c in cohorts:
        save_d[f'sum_wmh__{c}'] = sum_wmh[c]
        save_d[f'sum_pvs__{c}'] = sum_pvs[c]
        save_d[f'n_wmh__{c}'] = np.int64(n_wmh[c])
        save_d[f'n_pvs__{c}'] = np.int64(n_pvs[c])

    out_p = f'{args.out_dir}/shard_{args.shard:02d}.npz'
    np.savez_compressed(out_p, **save_d)
    print(f'[Shard {args.shard}] saved {out_p} in {time.time()-t0:.1f}s | n_wmh={n_wmh} | n_pvs={n_pvs}', flush=True)


if __name__ == '__main__':
    main()
