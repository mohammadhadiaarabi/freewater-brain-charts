# FreeWater Brain Charts — Analysis Code

End-to-end processing, harmonization, lifespan normative modeling, and along-tract analysis code for:

> **Lifespan Normative Brain Charts and Interactive Web Resource for Multi-Shell White Matter Free-Water and Tissue Microstructure**
> Mohammad Hadi Aarabi, Ami Tsuchida, and Collaborating Investigators (GIN / IMN UMR 5293, University of Bordeaux, CHU Bordeaux, Vascular Brain Health Institute).

All scripts are parameterized via environment variables (see [`common_paths.py`](common_paths.py)) and contain **no participant identifiers, no institution-specific server paths, no small-cell counts (`n < 5`), and no restricted cohort data**.

---

## Directory Structure & Execution Order

### `01_preprocessing/` — Diffusion Preprocessing, Multi-Shell Hoy FWE, & MNI152 Registration
| Script | Purpose |
|---|---|
| `fwe_cache_lib.py` | Core DIPY `FreeWaterTensorModel` (Hoy multi-shell, `b ≤ 1,200 s/mm²`) and single-shell tensor extraction library |
| `preproc_and_cache_hybrid.py` | Shared BIDS/NIfTI preprocessing helpers (shell filtering, brain masking, eddy/topup wrapper, cache serialization) |
| `step01_mppca_eddy_hoy_fwe.py` | Uniform MP-PCA denoising (`dwidenoise`), Gibbs unringing (`mrdegibbs`), eddy/motion correction, and multi-shell Hoy FWE fitting |
| `step02_extract_stage1_global_fw_fat.py` | Native-space global WM / NAWM extraction, analytical FW-corrected tissue tensor (`FA_t`, `MD_t`, `AD_t`, `RD_t`), and paired single-shell comparators |
| `step03_extract_stage2_mni_syn.py` | DIPY 12-DOF affine + SyN nonlinear registration (`FA → JHU-ICBM-FA-2mm`), 61-target parcellation, and MNI152 2-mm voxelwise matrices |
| `step04_build_mni2mm_atlases.py` | Construction of MNI152 2-mm WM template, all-CSF Euclidean distance map, lobar, arterial territory, and JHU-48 atlas masks |
| `step05_warp_wmh_pvs_mni2mm.py` | Native T1w → FSL `MNI152_T1_2mm` Affine + SyN warping of SHiVAi WMH and PVS masks into strictly aggregate group prevalence maps |

### `02_harmonization_and_charts/` — ComBat-GAM Harmonization, Lifespan Charts, `vTRM-FW`, & Sensitivity Audits
| Script | Purpose |
|---|---|
| `normative_helpers.py` | Shared spline/quantile helpers, centile scoring, and GAMLSS comparator utilities |
| `combat_gam_harmonization.py` | Empirical-Bayes ComBat-GAM location-and-scale harmonization with local control anchoring (ROI and voxelwise MNI152 2-mm) |
| `fit_normative_ncs_and_vtrm.py` | Primary 61-target natural cubic spline (NCS) quantile regression (`q05–q95`, 50/50 sex-averaged milestones, 200 subject-clustered bootstraps), ComBatLS heteroscedastic audit, 5-fold subject-clustered CV, unified single-shell vs. multi-shell comparison, bipolar `vTRM-FW`, clinical/biomarker/repeatability audits, and `data/normative_app_data.json` export |
| `sensitivity_nawm_meta_audits.py` | Within-cohort aging random-effects meta-analysis, strictly nested in-fold site-prediction audit, exact 2-mm dilated NAWM WMH/PVS sensitivity, Steiger dependent-correlation tests, patient-level brain tumor analysis, and onset uncertainty |
| `export_wmh_pvs_summary.py` | Strictly aggregate (`MIN_N = 10`) WMH and PVS group tables (age bands, clinical groups, age/sex/cohort-adjusted partial correlations, and 20-bin residual scatter summaries) |
| `bootstrap_50_85_and_min_cn_sensitivity.py` | Age `50 → 85 yr` subject-clustered bootstrap 95% CIs (single-shell comparators and 13 main regions) and exact 61-ROI ComBat-GAM sensitivity refit restricting reference fitting to cohorts with `≥ 5` CN reference scans |

### `03_tractometry/` — 72-Bundle × 100-Node TractSeg + BundleWarp/BUAN & Empirical-Bayes SHASHo Modeling
| Script | Purpose |
|---|---|
| `step01a_tractseg_gpu.py` | Multi-shell CSD FOD estimation, TractSeg (`2.10`) 72-bundle segmentation, and tract orientation maps |
| `step01b_bundlewarp_buan_cpu.py` | BundleWarp streamline-based nonlinear registration and 100-node BUAN profiling (`FW`, `FA_t`, `MD_t`, `RD_t`, `AD_t`, `FA_dti`) |
| `step02_build_master_tractometry.py` | Unified `72 × 100` HDF5 tensor aggregation, protocol normalization, and quantitative QC gating |
| `step03_normative_hbr_shasho.py` | Custom Python Empirical-Bayes MAP hierarchical SHASHo (Jones & Pewsey 2009) along-tract normative models (`43,200` node models via alternating L-BFGS-B with analytic gradients; cubic B-spline location, linear-in-age log-scale, hierarchical protocol random effects; does **not** use `PCNtoolkit`) |
| `step04_combat_lmm_benchmark.py` | 4-method along-tract harmonization benchmark across 72 bundles |
| `step05_validation_asymmetry_clustering.py` | Along-tract clinical contrasts, hemispheric asymmetry indices, and exploratory continuum clustering |
| `step06_eb_adaptation_and_webapp_export.py` | Empirical-Bayes control-anchored site adaptation, diffuse-disease continuum analysis, strict `N ≥ 5` / zero-PII verification, and `data/normative_tractometry_v2.json.gz` export |
| `step07_pooled6_wmh_pvs_tract_ols.py` | 6-cohort pooled standardized node-wise OLS for WMH and PVS (`72 × 100` nodes, global BH-FDR) |
| `step08_tractometry_review_audits.py` | Strictly nested 5-fold 14-protocol site-prediction audits (with 200-permutation null) and Ward stability/gap checks |
| `step09_pattern_tests.py` | Compares tract patterns of ageing with disease, WMH and PVS (Spearman, spatial null test; group-level maps only) |

### `04_figures/` — Reproducible Main & Supplementary Figures
The **seven main figures** (`make_figures.py`) and **Supplementary Figures 1, 2, 3, 5, 6, and 7** (`make_supplementary_figures.py`; Supplementary Figure 4 consists of screenshots of the live web platform `index.html`) can be reproduced directly from the repository using only the aggregate data in `data/` and `code/04_figures/inputs/` (no individual scan or participant data required).

| Script / File | Purpose |
|---|---|
| `make_figures.py` | Reproduces all 7 main manuscript figures (`--figures`, `--out`, `--format`) |
| `make_supplementary_figures.py` | Reproduces Supplementary Figures 1, 2, 3, 5, 6, and 7 |
| `figure_library.py` | Shared layout, typography, brain-slice, and surface-rendering utilities |
| `requirements-figures.txt` | Additional figure-rendering dependencies (`scikit-image`, `cmcrameri`) |
| `inputs/` | Strictly aggregate group-level tables and MNI152 2-mm prevalence maps (`n ≥ 10` per voxel) |

```bash
pip install -r code/04_figures/requirements-figures.txt
python code/04_figures/make_figures.py
python code/04_figures/make_supplementary_figures.py
```

See [`04_figures/README.md`](04_figures/README.md) for the figure-by-figure input map and font notes.

---

## Configuration & Data Governance

Set portable environment variables (or edit defaults in [`common_paths.py`](common_paths.py)):

```bash
export FWBC_DATA_DIR=/path/to/workspace
export FWBC_RAW_DIR=/path/to/raw_bids
export FWBC_ATLAS_DIR=/path/to/atlases
export FWBC_OUT_DIR=/path/to/outputs
export FSLDIR=/path/to/fsl
```

Reproducing participant-level stages (`01_preprocessing`, `02_harmonization_and_charts`, `03_tractometry`) requires independent access to the contributing neuroimaging cohorts under each study's governing ethics approval and Data Use Agreement (DUA). Running the interactive web platform (`index.html`) requires only the four aggregate JSON/gzip payloads in `data/`.

---

## Verified Runtime Software Versions

These exact environments executed the final published analyses (verified directly from runtime SLURM scripts and active compute environments):

| Package / Tool | MNI Stage 1–2 & ComBat-GAM Env | Final NCS Charts & Audits Env | Preprocessing & Tractometry Env |
|---|---|---|---|
| Python | `3.10.18` | `3.11.15` | `3.11.3` |
| `numpy` | `2.2.6` | `2.3.5` | `2.4.6` |
| `scipy` | `1.15.3` | `1.17.1` | `1.17.1` |
| `pandas` | `2.3.3` | `3.0.3` | `3.1.2` |
| `scikit-learn` | `1.7.2` | `1.9.0` | `1.9.1` |
| `statsmodels` | — | — | `0.15.0` |
| `dipy` | `1.11.0` | — | `1.12.1` |
| `nibabel` | `5.4.2` | `5.3.3` | `5.5.0` |
| `h5py` | — | — | `3.16.0` |
| `joblib` | `1.6.0` | `1.5.3` | — |
| `torch` | `2.6.0+cu124` | — | `2.7.1+cu118` |
| `TractSeg` | — | — | `2.10` |

### External Neuroimaging Software (Executed in Final Results)
- **MRtrix3:** `3.0.8` (`dwidenoise`, `mrdegibbs`, `dwi2response`, `dwi2fod`)
- **FSL:** `6.0.4` (MNI anatomical alignment utilities) and `6.0.7.22` (`topup`, `eddy`, `flirt`, `MNI152_T1_2mm`, `JHU-ICBM-FA-2mm`)
- **PreQual:** `v2.0.0` (uniform AP-only SHIVA diffusion preprocessing)
- **ANTs:** `2.6.5` (`antsRegistrationSyN.sh` for SHIVA MNI lesion density maps)
- **TractSeg:** `2.10` (72-bundle white-matter segmentation, PyTorch `2.7.1+cu118` backend)
- **SHiVAi:** 3D deep-learning WMH and PVS segmentation (`SHIVA-WMH` & `SHIVA-PVS`)
