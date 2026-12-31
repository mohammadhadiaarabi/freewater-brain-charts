#!/usr/bin/env python3
"""Fix Item 4 (drop duplicate ls-harmonized ss_dti_raw_fa, add exact MarkVCID MD_m=0.60 from mni_v08_audit_summary.json)
and minimum-control-count sensitivity refit (re-harmonize strictly with primary v06.fit_apply_combat_gam
excluding any contributing cohort with fewer than MIN_CN_PER_COHORT=5 CN reference scans).
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import combat_gam_harmonization as v06
from fit_normative_ncs_and_vtrm import (
    AGE_GRID,
    QUANTILES,
    _bootstrap_one_region,
    compute_milestones_v08,
    fit_ncs_qr_curves,
)

ROOT = os.environ.get('FWBC_NORM_ROOT', './workspace/normative')
OUT_DIR = f'{ROOT}/results_v04_mppca100'
NC_OUT = f'{ROOT}/nc_export'


def _boot_worker(args):
    tag, ages, sex_m, uids, vals, is_dec = args
    ok = np.isfinite(vals)
    _, qm, _ = fit_ncs_qr_curves(ages[ok & sex_m], vals[ok & sex_m])
    _, qf, _ = fit_ncs_qr_curves(ages[ok & (~sex_m)], vals[ok & (~sex_m)])
    ms = compute_milestones_v08(qm, qf, is_declining=is_dec)
    bt = _bootstrap_one_region(ages[ok], sex_m[ok], uids[ok], vals[ok], n_boot=200, seed=42, is_declining=is_dec)
    return tag, int(ok.sum()), qm, qf, ms, bt


def main():
    t0 = time.time()
    df = pd.read_csv(f'{OUT_DIR}/master_mni2mm_scored_v08_PRIVATE.csv', low_memory=False)
    with open(f'{OUT_DIR}/mni_v08_audit_summary.json') as f:
        audit = json.load(f)

    # 1. Patch Item 4 CSV: remove duplicate ss_dti_raw_fa and insert exact ss_markvcid_md060 if present in audit
    i4_path = f'{NC_OUT}/delta_50_to_85_bootstrap_cis.csv'
    df_i4 = pd.read_csv(i4_path)
    df_i4 = df_i4[df_i4['key'] != 'ss_dti_raw_fa'].copy()
    # Clean ss_dti_raw NaN fw row
    df_i4 = df_i4[~((df_i4['key'] == 'ss_dti_raw') & (df_i4['metric'] == 'fw'))].copy()

    # Extract MarkVCID from audit['ss_vs_ms_lifespan'] if stored under markvcid_audit
    mk = audit.get('ss_vs_ms_lifespan', {}).get('markvcid_audit') or audit.get('ss_vs_ms_lifespan', {}).get('ss_markvcid_audit')
    if mk is not None and not (df_i4['key'] == 'ss_markvcid_md060').any():
        extra_rows = []
        for metric in ('fw', 'fat'):
            if f'delta_{metric}_50_85_abs' in mk:
                ci_abs = mk.get(f'delta_{metric}_50_85_abs_ci', [None, None])
                ci_pct = mk.get(f'delta_{metric}_50_85_pct_ci', [None, None])
                ci_25_85_abs = mk.get(f'delta_{metric}_25_85_abs_ci', [None, None])
                ci_25_85_pct = mk.get(f'delta_{metric}_25_85_pct_ci', [None, None])
                extra_rows.append({
                    'category': 'ss_vs_ms_method', 'key': 'ss_markvcid_md060',
                    'label': mk.get('label', 'Single-Shell MarkVCID (MD_m = 0.60)'),
                    'metric': metric, 'n_cn': int(mk.get('n_cn', 3297)),
                    'val_25': mk.get(f'age25_{metric}'), 'val_50': mk.get(f'age50_{metric}'), 'val_85': mk.get(f'age85_{metric}'),
                    'delta_50_85_abs': mk.get(f'delta_{metric}_50_85_abs'),
                    'delta_50_85_abs_ci_low': ci_abs[0], 'delta_50_85_abs_ci_high': ci_abs[1],
                    'delta_50_85_pct': mk.get(f'delta_{metric}_50_85_pct'),
                    'delta_50_85_pct_ci_low': ci_pct[0], 'delta_50_85_pct_ci_high': ci_pct[1],
                    'delta_25_85_abs': mk.get(f'delta_{metric}_25_85_abs'),
                    'delta_25_85_abs_ci_low': ci_25_85_abs[0], 'delta_25_85_abs_ci_high': ci_25_85_abs[1],
                    'delta_25_85_pct': mk.get(f'delta_{metric}_25_85_pct'),
                    'delta_25_85_pct_ci_low': ci_25_85_pct[0], 'delta_25_85_pct_ci_high': ci_25_85_pct[1],
                    'n_boot': 200,
                })
        if extra_rows:
            df_i4 = pd.concat([df_i4[df_i4['category'] == 'ss_vs_ms_method'], pd.DataFrame(extra_rows), df_i4[df_i4['category'] != 'ss_vs_ms_method']], ignore_index=True)

    df_i4.to_csv(i4_path, index=False)
    print(f'Item 4 patched ({len(df_i4)} rows). SS methods:')
    print(df_i4[df_i4['category'] == 'ss_vs_ms_method'][['key','metric','delta_50_85_abs','delta_50_85_abs_ci_low','delta_50_85_abs_ci_high','delta_50_85_pct','delta_50_85_pct_ci_low','delta_50_85_pct_ci_high']].to_string(index=False), flush=True)

    # 2. Sensitivity refit using EXACT primary v06.fit_apply_combat_gam excluding cohorts with < MIN_CN_PER_COHORT CN scans
    df['sex'] = df['sex'].astype(str).str.strip().str.upper()
    df['age'] = pd.to_numeric(df['age'], errors='coerce')
    cn_ref_mask = (
        (pd.to_numeric(df['is_cn'], errors='coerce').fillna(0) == 1)
        & (pd.to_numeric(df['is_external_val'], errors='coerce').fillna(0) == 0)
        & (pd.to_numeric(df['age_is_binned'], errors='coerce').fillna(0) != 1)
        & df['age'].between(15.0, 98.0)
        & df['sex'].isin(['M', 'F'])
        & (df['reg_qc_pass'] == 1)
    ).values
    MIN_CN_PER_COHORT = 5
    _cn_counts = df.loc[cn_ref_mask, 'cohort'].astype(str).value_counts()
    _keep_cohorts = set(_cn_counts[_cn_counts >= MIN_CN_PER_COHORT].index)
    cn_min5_mask = cn_ref_mask & df['cohort'].astype(str).isin(_keep_cohorts).values
    shiva_hc_mask = ((df['cohort'] == 'shiva_ext') & (df['clin_group'] == 'SHIVA_Control') & (df['reg_qc_pass'] == 1) & df['age'].notna()).values
    ideas_hc_mask = ((df['cohort'] == 'ds007401_ideas') & (pd.to_numeric(df['is_cn'], errors='coerce').fillna(0) == 1) & (df['reg_qc_pass'] == 1) & df['age'].notna()).values
    ctrl_anchors = {'shiva_ext': shiva_hc_mask, 'ds007401_ideas': ideas_hc_mask}

    # Include all 61 ROI columns per metric exactly as fit_normative_ncs_and_vtrm does (so EB shrinkage across 61 ROIs matches Table 3 identically!)
    core_keys = ['mni_wm', 'pv', 'distal', 'lobe_frontal', 'lobe_parietal', 'lobe_occipital', 'lobe_temporal', 'lobe_insula', 'lobe_cerebellum', 'art_aca', 'art_mca', 'art_pca', 'art_vb']
    jhu_keys = [f'jhu{i:02d}' for i in range(1, 49) if f'jhu{i:02d}_fw' in df.columns]
    all_keys = core_keys + jhu_keys
    assert len(all_keys) == 61

    ages_all = df['age'].to_numpy(float)
    sex_all = df['sex'].fillna('U').to_numpy(str)
    sex_m_all = (sex_all == 'M')
    cohs_all = df['cohort'].astype(str).to_numpy()
    tes_all = pd.to_numeric(df['te_eff'], errors='coerce').fillna(75.0).to_numpy(float)
    uids_all = df['uid'].astype(str).to_numpy()

    tasks = []
    with_results = {}
    for metric, is_dec in [('fw', False), ('fat', True)]:
        cols = [f'{k}_{metric}' for k in all_keys]
        Y_raw = df[cols].apply(pd.to_numeric, errors='coerce').to_numpy(float)
        Y_with, _ = v06.fit_apply_combat_gam(Y_raw, ages_all, sex_all, cohs_all, tes_all, cn_ref_mask, ctrl_anchor_masks=ctrl_anchors, clip_bounds=(0.0, 1.0))
        Y_no, _   = v06.fit_apply_combat_gam(Y_raw, ages_all, sex_all, cohs_all, tes_all, cn_min5_mask, ctrl_anchor_masks=ctrl_anchors, clip_bounds=(0.0, 1.0))
        # Verify exact match with master *_harm column on mni_wm!
        chk_diff = float(np.nanmax(np.abs(Y_with[cn_ref_mask, 0] - pd.to_numeric(df.loc[cn_ref_mask, f'mni_wm_{metric}_harm'], errors='coerce').to_numpy(float))))
        print(f'  Exact v06 ComBat-GAM unity check ({metric}): max|Y_with - master_harm| = {chk_diff:.6f}', flush=True)

        for rkey in ('mni_wm', 'pv', 'distal'):
            j = all_keys.index(rkey)
            v_w = Y_with[cn_ref_mask, j]
            ok_w = np.isfinite(v_w)
            a_w, sm_w = ages_all[cn_ref_mask], sex_m_all[cn_ref_mask]
            _, qm_w, _ = fit_ncs_qr_curves(a_w[ok_w & sm_w], v_w[ok_w & sm_w])
            _, qf_w, _ = fit_ncs_qr_curves(a_w[ok_w & (~sm_w)], v_w[ok_w & (~sm_w)])
            with_results[(rkey, metric)] = (int(ok_w.sum()), 0.5 * (qm_w + qf_w), compute_milestones_v08(qm_w, qf_w, is_declining=is_dec))
            tasks.append(((rkey, metric), ages_all[cn_min5_mask], sex_m_all[cn_min5_mask], uids_all[cn_min5_mask], Y_no[cn_min5_mask, j], is_dec))

    with ProcessPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(_boot_worker, tasks))

    curve_rows, summary_rows = [], []
    q_names = [f'q{int(round(q*100)):02d}' for q in QUANTILES]
    for (rkey, metric), n_ok, qm, qf, ms, bt in results:
        n_w, qavg_w, ms_w = with_results[(rkey, metric)]
        qavg_n = 0.5 * (qm + qf)
        summary_rows.append({
            'region': rkey, 'metric': metric, 'n_cn_full_cn': n_w, 'n_cn_min5_cohorts': n_ok,
            'max_abs_diff_q50_18_92': round(float(np.max(np.abs(qavg_n[3] - qavg_w[3]))), 6),
            'max_abs_diff_all_quantiles_18_92': round(float(np.max(np.abs(qavg_n - qavg_w))), 6),
            'val_25_full_cn': ms_w['val_at_25'], 'val_25_min5_cohorts': ms['val_at_25'],
            'val_50_full_cn': ms_w['val_at_50'], 'val_50_min5_cohorts': ms['val_at_50'],
            'val_85_full_cn': ms_w['val_at_85'], 'val_85_min5_cohorts': ms['val_at_85'],
            'delta_25_85_abs_full_cn': ms_w['delta_25_85_abs'], 'delta_25_85_abs_min5_cohorts': ms['delta_25_85_abs'],
            'delta_25_85_abs_ci_low': bt['delta_25_85_abs_ci'][0], 'delta_25_85_abs_ci_high': bt['delta_25_85_abs_ci'][1],
            'delta_25_85_pct_full_cn': ms_w['delta_25_85_pct'], 'delta_25_85_pct_min5_cohorts': ms['delta_25_85_pct'],
            'delta_25_85_pct_ci_low': bt['delta_25_85_pct_ci'][0], 'delta_25_85_pct_ci_high': bt['delta_25_85_pct_ci'][1],
            'delta_50_85_abs_full_cn': ms_w['delta_50_85_abs'], 'delta_50_85_abs_min5_cohorts': ms['delta_50_85_abs'],
            'delta_50_85_abs_ci_low': bt['delta_50_85_abs_ci'][0], 'delta_50_85_abs_ci_high': bt['delta_50_85_abs_ci'][1],
            'delta_50_85_pct_full_cn': ms_w['delta_50_85_pct'], 'delta_50_85_pct_min5_cohorts': ms['delta_50_85_pct'],
            'delta_50_85_pct_ci_low': bt['delta_50_85_pct_ci'][0], 'delta_50_85_pct_ci_high': bt['delta_50_85_pct_ci'][1],
        })
        for sex_lbl, arr in [('sex_avg', qavg_n), ('female', qf), ('male', qm)]:
            for ai, age_val in enumerate(AGE_GRID):
                rec = {'region': rkey, 'metric': metric, 'sex': sex_lbl, 'age': int(age_val), 'n_cn_ref': n_ok}
                for qi, qn in enumerate(q_names):
                    rec[qn] = round(float(arr[qi, ai]), 6)
                curve_rows.append(rec)

    pd.DataFrame(curve_rows).to_csv(f'{NC_OUT}/curves_min5_cohorts_cn.csv', index=False)
    pd.DataFrame(summary_rows).to_csv(f'{NC_OUT}/curves_min5_cohorts_cn_comparison.csv', index=False)
    print('\n=== SENSITIVITY REFIT: EXACT v06 ComBat-GAM (FULL CN VS >=5 CN/COHORT) ===', flush=True)
    print(pd.DataFrame(summary_rows)[['region','metric','n_cn_full_cn','n_cn_min5_cohorts','max_abs_diff_q50_18_92','delta_25_85_pct_full_cn','delta_25_85_pct_min5_cohorts','delta_50_85_abs_full_cn','delta_50_85_abs_min5_cohorts']].to_string(index=False), flush=True)
    print(f'Done in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
