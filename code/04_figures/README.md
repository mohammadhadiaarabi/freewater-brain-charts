# Figures (`code/04_figures/`)

`make_figures.py` draws the seven main figures of the paper, and `make_supplementary_figures.py` draws Supplementary Figures 1, 2, 3, 5, 6 and 7, from group-level data. Supplementary Figure 4 shows screenshots of the web tool (`index.html`). No individual scan or participant record is needed or included.

```bash
pip install -r code/04_figures/requirements-figures.txt
python code/04_figures/make_figures.py                  # all seven figures
python code/04_figures/make_figures.py --figures 4 6    # some of them
python code/04_figures/make_figures.py --out figures --format pdf
python code/04_figures/make_supplementary_figures.py    # Supplementary Figures 1, 2, 3, 5, 6 and 7
```

Figures are 180 mm wide. Files go to `figures/`, or to `FWBC_FIG_DIR` if it is set. The published figures use Liberation Sans; with Arial installed, letter shapes and spacing differ slightly.

| Figure | Content | Data |
|---|---|---|
| 1 | Workflow | `data/`, `fig1a` values, `fig4a`, `fig7d` |
| 2 | Centile charts and maps by age | `data/` |
| 3 | Where white matter changes with age | `data/` |
| 4 | Robustness and repeatability | `fig4a`, `fig4b` to `fig4d` values |
| 5 | Clinical groups and external validation | `data/`, `fig5b` to `fig5d` values |
| 6 | Fluid and tissue in ageing and disease | `data/`, `pattern_maps.csv`, `pattern_tests.csv`, `fig7d` |
| 7 | White matter hyperintensities (WMH) and perivascular spaces (PVS) | `data/`, `fig7a` to `fig7f`, `mni152_t1_slices.npz` |
| S1 | Average maps by age group | `data/`, `mni152_t1_slices.npz` |
| S2 | Surface maps of clinical groups | `data/` |
| S3 | Exploratory clustering | `supplementary_figure_values.json` |
| S5 | Biomarkers and the pattern score | `supplementary_figure_values.json` |
| S6 | Single-shell and multi-shell estimates | `data/`, `figS6d` to `figS6f` values |
| S7 | Extreme values by tract and controls needed at a new site | `data/`, `extreme_values_by_tract.csv`, `site_adaptation_curve.csv` |

In Supplementary Figure 6a, the signal curves are calculated and show no measured data. In Figure 1, the signal curves, the aligned state after harmonization and the point in the web tool drawing are schematic.

## Files in `inputs/`

| File | Content |
|---|---|
| `figure_values.json` | Values from published tables, with their source |
| `supplementary_figure_values.json` | Values behind Supplementary Figures 3 and 5 |
| `fig4a_within_cohort_slopes.csv` | Raw age slope per decade in eight cohorts, with 95% interval |
| `pattern_maps.csv`, `pattern_tests.csv` | Tract values and spatial tests behind Figure 6, written by `code/03_tractometry/step09_pattern_tests.py` |
| `fig7a_prevalence_maps.npz` | Share of people with WMH (1,457 scans) or PVS (1,467 scans) at each voxel, MNI152 2 mm, 91 x 109 x 91. Voxels with fewer than 10 people are set to 0 |
| `fig7b_volumes_by_age.csv`, `fig7c_volumes_by_group.csv` | Volume percentiles in mL |
| `fig7d_tract_effects.csv` | Standardized effects of log WMH and PVS volume at 100 points of 72 tracts, adjusted for each other, age, sex and protocol (1,463 scans) |
| `fig7e_adjusted_bins.csv` | Means of 20 equal groups of scans after adjustment |
| `fig7f_native_correlations.csv` | Partial correlations in native space, with and without WMH |
| `extreme_values_by_tract.csv` | Share of people beyond z = 1.96 and 2.58 in 72 tracts, one scan per person; shares from 1 to 4 people are given as `<5` |
| `site_adaptation_curve.csv` | Error in centile points by number of local controls in ten left-out sites |
| `mni152_t1_slices.npz` | Five axial (`z = -8, 6, 20, 22, 34` mm) and one sagittal (`x = -26` mm) 1 mm slices and filled intracranial brain masks from the public FSL `MNI152_T1_1mm` template, used as the anatomical underlay for Figure 1c/f, Figure 7a, and Supplementary Figure 1 |

Every summarized group holds at least 43 people. The exception is Figure 4d, whose reliability values come from three small repeatability samples (22, 10 and 8 scan pairs), as published in Supplementary Table 8.
