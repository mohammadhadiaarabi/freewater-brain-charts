#!/usr/bin/env python3
"""Compute 6-cohort pooled WMH and PVS along-tract effects (72 tracts x 100 nodes)
in the exact schema of shiva-mri-report's tract_profile_stats.csv:
  tract,metric,node,contrast,estimate,ci_low,ci_high,p,p_fdr,model
Uses uniform AP-only PreQual v2.0.0 SHIVA (N=220 age/sex complete) combined with
ADNI-3, ADNI-4, PAN (ds007522_pan), NACC SCAN, and NACC CLARiTI from tractometry_v2_4211.h5.
Strictly aggregate, zero participant IDs, MIN_N=10 enforced per node & cohort.
"""
import glob
import os
import time
import warnings
import h5py
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings('ignore')

t0 = time.time()
BASE = os.environ.get('FWBC_DATA_DIR', './workspace')
OUT = f'{BASE}/tractometry/analysis_v3'
SHIVA_ROOT = os.environ.get('FWBC_SHIVA_TRACT_DIR', './workspace/shiva_tractometry_ap')
SHIVA_META = f'{BASE}/meta/shiva_dec2026'
NC_OUT = f'{OUT}/nc_export'
os.makedirs(NC_OUT, exist_ok=True)

# 1. Load non-SHIVA 5 WMH/PVS cohorts from master_phenotypes_v2_4211_enriched.csv + tractometry_v2_4211.h5
df = pd.read_csv(f'{OUT}/master_phenotypes_v2_4211_enriched.csv', low_memory=False).sort_values('h5_row_idx').reset_index(drop=True)
FIVE = ['adni3', 'adni4', 'ds007522_pan', 'scan_dti', 'clariti']
m5 = (
    df['cohort'].isin(FIVE)
    & (df['qc_pass_all'] == 1)
    & (df['is_baseline_scan'] == 1)
    & df['age'].notna()
    & df['sex_num'].notna()
    & (df['wmh_ml'].notna() | df['pvs_ml'].notna())
).values
df5 = df.loc[m5, ['h5_row_idx', 'cohort', 'protocol_id', 'age', 'sex_num', 'wmh_ml', 'pvs_ml']].copy().reset_index(drop=True)
print('5 non-SHIVA cohorts selected:', df5['cohort'].value_counts().to_dict(), 'total=', len(df5), flush=True)

with h5py.File(f'{OUT}/tractometry_v2_4211.h5', 'r') as hr:
    tract_names = [x.decode() if isinstance(x, bytes) else str(x) for x in hr['tract_names'][:]]
    metric_names = [x.decode() if isinstance(x, bytes) else str(x) for x in hr['metric_names'][:]]
    idx5 = df5['h5_row_idx'].to_numpy(int)
    W5 = hr['wmean'][idx5].astype(np.float32)  # (N5, 72, 6, 100)

print('H5 metrics:', metric_names, 'W5 shape:', W5.shape, flush=True)

# 2. Load fresh AP-only PreQual v2.0.0 SHIVA (221 processed -> 220 complete age/sex/centre)
npz_paths = sorted(glob.glob(f'{SHIVA_ROOT}/subjects/*/buan_bw_6metrics_wmhf_100.npz'))
shiva_sids = [os.path.basename(os.path.dirname(p)) for p in npz_paths]
# Verify metric order in first SHIVA NPZ
with np.load(npz_paths[0], allow_pickle=True) as z0:
    print('SHIVA NPZ keys:', list(z0.keys()), 'wmean shape:', z0['wmean'].shape, flush=True)
    if 'metric_names' in z0:
        print('SHIVA NPZ metric_names:', list(z0['metric_names']), flush=True)

sp = pd.read_csv(f'{SHIVA_META}/participants.tsv', sep='\t')
wmh_sh = pd.read_csv(f'{SHIVA_META}/2026Dec_SHIVA_WMH_stats_264.csv')
pvs_sh = pd.read_csv(f'{SHIVA_META}/2026Dec_SHIVA_PVS_stats_264.csv')
w_map = dict(zip(wmh_sh['participant_id'], pd.to_numeric(wmh_sh['Whole brain - Total Biomarker volume'], errors='coerce') / 1000.0))
p_map = dict(zip(pvs_sh['participant_id'], pd.to_numeric(pvs_sh['Whole brain - Total Biomarker volume'], errors='coerce') / 1000.0))

sh = sp[sp['participant_id'].isin(shiva_sids)].copy()
sh['scan_id'] = sh['participant_id']
sh['cohort'] = 'shiva'
sh['sex_num'] = sh['sex'].map({'M': 1.0, 'F': 0.0})
sh['wmh_ml'] = sh['scan_id'].map(w_map)
sh['pvs_ml'] = sh['scan_id'].map(p_map)
sh['centre'] = pd.to_numeric(sh['centre'], errors='coerce')
sh['protocol_id'] = np.where(sh['centre'] == 1, 'shiva_c1_ap_pqv2', 'shiva_c23_ap_pqv2')
sh = sh.dropna(subset=['age', 'sex_num', 'centre']).sort_values('scan_id').reset_index(drop=True)
sh = sh[sh['wmh_ml'].notna() | sh['pvs_ml'].notna()].reset_index(drop=True)
print(f'SHIVA AP-only selected: N={len(sh)}, WMH_nn={int(sh["wmh_ml"].notna().sum())}, PVS_nn={int(sh["pvs_ml"].notna().sum())}', flush=True)

W_sh = np.full((len(sh), 72, 6, 100), np.nan, dtype=np.float32)
for i, sid in enumerate(sh['scan_id']):
    with np.load(f'{SHIVA_ROOT}/subjects/{sid}/buan_bw_6metrics_wmhf_100.npz') as d:
        W_sh[i] = d['wmean']

# 3. Combine into unified 6-cohort dataset
meta_all = pd.concat([
    df5[['cohort', 'protocol_id', 'age', 'sex_num', 'wmh_ml', 'pvs_ml']],
    sh[['cohort', 'protocol_id', 'age', 'sex_num', 'wmh_ml', 'pvs_ml']],
], ignore_index=True)
W_all = np.concatenate([W5, W_sh], axis=0)  # (N_all, 72, 6, 100)
print(f'Combined 6-cohort tractometry: N={len(meta_all)}, WMH_nn={int(meta_all["wmh_ml"].notna().sum())}, PVS_nn={int(meta_all["pvs_ml"].notna().sum())}', flush=True)
print('Per-cohort counts:', meta_all.groupby('cohort')[['wmh_ml', 'pvs_ml']].count().to_dict(), flush=True)

# Collapse tiny protocols (<10 scans) into cohort-level protocol to prevent rank issues & privacy
pc = meta_all['protocol_id'].value_counts()
meta_all['prot_grp'] = np.where(meta_all['protocol_id'].map(pc) >= 10, meta_all['protocol_id'], meta_all['cohort'] + '_other')

# Map internal metric names to tract_profile_stats.csv labels
METRIC_MAP = {'fw': 'FWF', 'fat': 'FA_t', 'mdt': 'MD_t', 'rdt': 'RD_t', 'adt': 'AD_t', 'fa_dti': 'FA_dti'}

def fit_node_ols_std(y_mat, x_vec, cov_mat, extra_node_mat=None):
    """Standardized OLS per node (72*100) with exact 95% CI and two-sided p.
    y_mat: (N, 7200), x_vec: (N,), cov_mat: (N, K), optional extra_node_mat: (N, 7200) (e.g. node FWF).
    Returns beta, ci_lo, ci_hi, pval (each shape 7200) and n_used (shape 7200).
    """
    N, M = y_mat.shape
    beta = np.full(M, np.nan, dtype=np.float64)
    ci_lo = np.full(M, np.nan, dtype=np.float64)
    ci_hi = np.full(M, np.nan, dtype=np.float64)
    pval = np.full(M, np.nan, dtype=np.float64)
    n_used = np.zeros(M, dtype=np.int32)

    base_ok = np.isfinite(x_vec) & np.all(np.isfinite(cov_mat), axis=1)
    if base_ok.sum() < 30:
        return beta, ci_lo, ci_hi, pval, n_used

    # Standardize x across base_ok
    if extra_node_mat is None:
        # Fast vectorized path for nodes with complete or near-complete data; handle per-node NaNs accurately
        for j in range(M):
            yv = y_mat[:, j]
            ok = base_ok & np.isfinite(yv)
            n = int(ok.sum())
            if n < 30:
                continue
            y_s = yv[ok].astype(np.float64)
            x_s = x_vec[ok].astype(np.float64)
            sy = np.std(y_s)
            sx = np.std(x_s)
            if sy < 1e-12 or sx < 1e-12:
                continue
            y_s = (y_s - y_s.mean()) / sy
            x_s = (x_s - x_s.mean()) / sx
            X = np.column_stack([np.ones(n), x_s, cov_mat[ok]])
            # Drop any constant covariate columns inside this subset
            keep = np.ones(X.shape[1], dtype=bool)
            for c in range(2, X.shape[1]):
                if np.std(X[:, c]) < 1e-12:
                    keep[c] = False
            X = X[:, keep]
            dof = n - X.shape[1]
            if dof < 10:
                continue
            XtX_inv = np.linalg.pinv(X.T @ X)
            b = XtX_inv @ (X.T @ y_s)
            resid = y_s - X @ b
            s2 = float(np.sum(resid ** 2)) / dof
            se = float(np.sqrt(max(s2 * XtX_inv[1, 1], 1e-30)))
            tval = b[1] / se
            tcrit = float(stats.t.ppf(0.975, dof))
            beta[j] = b[1]
            ci_lo[j] = b[1] - tcrit * se
            ci_hi[j] = b[1] + tcrit * se
            pval[j] = max(float(2.0 * stats.t.sf(abs(tval), dof)), 1e-300)
            n_used[j] = n
    else:
        for j in range(M):
            yv = y_mat[:, j]
            ev = extra_node_mat[:, j]
            ok = base_ok & np.isfinite(yv) & np.isfinite(ev)
            n = int(ok.sum())
            if n < 30:
                continue
            y_s = yv[ok].astype(np.float64)
            x_s = x_vec[ok].astype(np.float64)
            e_s = ev[ok].astype(np.float64)
            sy, sx, se_ = np.std(y_s), np.std(x_s), np.std(e_s)
            if sy < 1e-12 or sx < 1e-12 or se_ < 1e-12:
                continue
            y_s = (y_s - y_s.mean()) / sy
            x_s = (x_s - x_s.mean()) / sx
            e_s = (e_s - e_s.mean()) / se_
            X = np.column_stack([np.ones(n), x_s, e_s, cov_mat[ok]])
            keep = np.ones(X.shape[1], dtype=bool)
            for c in range(3, X.shape[1]):
                if np.std(X[:, c]) < 1e-12:
                    keep[c] = False
            X = X[:, keep]
            dof = n - X.shape[1]
            if dof < 10:
                continue
            XtX_inv = np.linalg.pinv(X.T @ X)
            b = XtX_inv @ (X.T @ y_s)
            resid = y_s - X @ b
            s2 = float(np.sum(resid ** 2)) / dof
            se = float(np.sqrt(max(s2 * XtX_inv[1, 1], 1e-30)))
            tval = b[1] / se
            tcrit = float(stats.t.ppf(0.975, dof))
            beta[j] = b[1]
            ci_lo[j] = b[1] - tcrit * se
            ci_hi[j] = b[1] + tcrit * se
            pval[j] = max(float(2.0 * stats.t.sf(abs(tval), dof)), 1e-300)
            n_used[j] = n
    return beta, ci_lo, ci_hi, pval, n_used

# Build covariate matrix: age, sex_num, cohort dummies (matching export_wmh_pvs_summary.py & Paper 2 Table 5)
# Plus also check cohort+protocol adjustment! Use cohort dummies as primary (matching Paper 2) AND protocol dummies as sensitivity?
# Wait: protocol_id dummies strictly absorb both cohort and scanner/TE differences across all 6 cohorts!
age_v = meta_all['age'].to_numpy(float)
sex_v = meta_all['sex_num'].to_numpy(float)
coh_dum = pd.get_dummies(meta_all['cohort'], drop_first=True, dtype=float).to_numpy()
prot_dum = pd.get_dummies(meta_all['prot_grp'], drop_first=True, dtype=float).to_numpy()
cov_prot = np.column_stack([age_v, sex_v, prot_dum])

x_wmh = np.log1p(pd.to_numeric(meta_all['wmh_ml'], errors='coerce').to_numpy(float))
x_pvs = np.log1p(pd.to_numeric(meta_all['pvs_ml'], errors='coerce').to_numpy(float))

# Reshape FWF node matrix (N, 7200) for +FWF adjustment on non-FWF metrics
fw_idx = metric_names.index('fw')
Y_fw_flat = W_all[:, :, fw_idx, :].reshape(len(meta_all), 7200)

n_wmh_tot = int(np.isfinite(x_wmh).sum())
n_pvs_tot = int(np.isfinite(x_pvs).sum())
n_both_tot = int((np.isfinite(x_wmh) & np.isfinite(x_pvs)).sum())

contrasts = [
    ('Global Total WMH', x_wmh, cov_prot, None, f'std OLS(~age+sex+protocol+log(WMH+1)), global BH-FDR (6 cohorts, N={n_wmh_tot})'),
    ('Global Total PVS', x_pvs, cov_prot, None, f'std OLS(~age+sex+protocol+log(PVS+1)), global BH-FDR (6 cohorts, N={n_pvs_tot})'),
    ('Global Total WMH (+FWF)', x_wmh, cov_prot, Y_fw_flat, f'std OLS(~age+sex+protocol+node_FWF+log(WMH+1)), global BH-FDR (6 cohorts, N={n_wmh_tot})'),
    ('Global Total PVS (+FWF)', x_pvs, cov_prot, Y_fw_flat, f'std OLS(~age+sex+protocol+node_FWF+log(PVS+1)), global BH-FDR (6 cohorts, N={n_pvs_tot})'),
    ('Joint WMH (adj PVS)', x_wmh, np.column_stack([cov_prot, x_pvs]), None, f'std OLS(~age+sex+protocol+log(WMH+1)+log(PVS+1)), global BH-FDR (6 cohorts, N={n_both_tot})'),
    ('Joint PVS (adj WMH)', x_pvs, np.column_stack([cov_prot, x_wmh]), None, f'std OLS(~age+sex+protocol+log(WMH+1)+log(PVS+1)), global BH-FDR (6 cohorts, N={n_both_tot})'),
]

rows = []
summary_rows = []
tracts_rep = np.repeat(tract_names, 100)
nodes_rep = np.tile(np.arange(100), 72)

for mi, mkey in enumerate(metric_names):
    mlbl = METRIC_MAP[mkey]
    Y_flat = W_all[:, :, mi, :].reshape(len(meta_all), 7200)
    for cname, xvec, covm, extram, model_str in contrasts:
        if extram is not None and mkey == 'fw':
            continue
        b, lo, hi, pv, nu = fit_node_ols_std(Y_flat, xvec, covm, extra_node_mat=extram)
        qfdr = np.full(7200, np.nan)
        ok_p = np.isfinite(pv)
        if ok_p.sum() > 0:
            _, qfdr[ok_p], _, _ = multipletests(pv[ok_p], method='fdr_bh')

        # Collect tract-level summary (full 0..99 and core 5..94)
        q2d = qfdr.reshape(72, 100)
        b2d = b.reshape(72, 100)
        sig_all = int(np.sum(q2d < 0.05))
        sig_core = int(np.sum(q2d[:, 5:95] < 0.05))
        tr_sig = int(np.sum(np.any(q2d[:, 5:95] < 0.05, axis=1)))
        med_b = float(np.nanmedian(b2d[:, 5:95]))
        summary_rows.append({
            'metric': mlbl, 'contrast': cname, 'n_max': int(nu.max()),
            'sig_nodes_all_7200': sig_all, 'sig_nodes_core_6480': sig_core,
            'sig_tracts_core_72': tr_sig, 'median_beta_core': round(med_b, 4),
            'model': model_str,
        })
        print(f'  [{mlbl:6s}] {cname:26s}: sig_all={sig_all:4d}/7200, sig_core={sig_core:4d}/6480 ({tr_sig:2d}/72 tracts), med_beta={med_b:+.4f}', flush=True)

        for j in range(7200):
            if not np.isfinite(b[j]) or nu[j] < 10:
                continue
            rows.append({
                'tract': tracts_rep[j],
                'metric': mlbl,
                'node': int(nodes_rep[j]),
                'contrast': cname,
                'estimate': round(float(b[j]), 4),
                'ci_low': round(float(lo[j]), 4),
                'ci_high': round(float(hi[j]), 4),
                'p': float(f'{pv[j]:.4g}'),
                'p_fdr': float(f'{qfdr[j]:.4g}'),
                'model': model_str,
            })

out_stats = f'{NC_OUT}/pooled6_tract_profile_stats.csv'
out_sum = f'{NC_OUT}/pooled6_tract_summary.csv'
pd.DataFrame(rows).to_csv(out_stats, index=False)
pd.DataFrame(summary_rows).to_csv(out_sum, index=False)

# Also write aggregate 6-cohort per-cohort scan counts (zero IDs, n>=10)
coh_tbl = meta_all.groupby('cohort', as_index=False).agg(
    n_scans=('age', 'size'),
    n_wmh=('wmh_ml', lambda s: int(s.notna().sum())),
    n_pvs=('pvs_ml', lambda s: int(s.notna().sum())),
    median_age=('age', lambda s: round(float(s.median()), 1)),
    pct_female=('sex_num', lambda s: round(100.0 * float((s == 0).mean()), 1)),
)
coh_tbl.to_csv(f'{NC_OUT}/pooled6_tract_cohorts.csv', index=False)
print(f'Wrote {len(rows)} rows to {out_stats} in {time.time()-t0:.1f}s', flush=True)
