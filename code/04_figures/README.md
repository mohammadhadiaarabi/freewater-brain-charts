# Figures (`code/04_figures/`)

`make_figures.py` draws the seven main figures of the paper, and `make_supplementary_figures.py` draws Supplementary Figures 1, 2, 3 and 5, from group-level data. Supplementary Figure 4 shows screenshots of the web tool (`index.html`). No individual scan or participant record is needed or included.

```bash
pip install -r code/04_figures/requirements-figures.txt
python code/04_figures/make_figures.py                  # all seven figures
python code/04_figures/make_figures.py --figures 4 6    # some of them
python code/04_figures/make_figures.py --out figures --format pdf
python code/04_figures/make_supplementary_figures.py    # Supplementary Figures 1, 2, 3 and 5
```

Figures are 180 mm wide. Files go to `figures/`, or to `FWBC_FIG_DIR` if it is set. The published figures use Liberation Sans; with Arial installed, letter shapes and spacing differ slightly.

| Figure | Content | Data |
|---|---|---|
| 1 | Workflow | `data/`, `fig1a` values, `fig4a`, `fig6d` |
| 2 | Centile charts and maps by age | `data/` |
| 3 | Where white matter changes with age | `data/` |
| 4 | Robustness and repeatability | `fig4a`, `fig4b` to `fig4d` values |
| 5 | Clinical groups and external validation | `data/`, `fig5b` to `fig5d` values |
| 6 | White matter hyperintensities (WMH) and perivascular spaces (PVS) | `data/`, `fig6a` to `fig6f`, `mni152_t1_slices.npz` |
| 7 | Single-shell and multi-shell estimates | `data/`, `fig7b` and `fig7c` values |
| S1 | Average maps by age group | `data/`, `mni152_t1_slices.npz` |
| S2 | Surface maps of clinical groups | `data/` |
| S3 | Exploratory clustering | `supplementary_figure_values.json` |
| S5 | Biomarkers and the pattern score | `supplementary_figure_values.json` |

In Figure 1, the signal curves, the aligned state after harmonization and the point in the web tool drawing are schematic.

## Files in `inputs/`

| File | Content |
|---|---|
| `figure_values.json` | Values from published tables, with their source |
| `supplementary_figure_values.json` | Values behind Supplementary Figures 3 and 5 |
| `fig4a_within_cohort_slopes.csv` | Raw age slope per decade in eight cohorts, with 95% interval |
| `fig6a_prevalence_maps.npz` | Share of people with WMH (1,457 scans) or PVS (1,467 scans) at each voxel, MNI152 2 mm, 91 x 109 x 91. Voxels with fewer than 10 people are set to 0 |
| `fig6b_volumes_by_age.csv`, `fig6c_volumes_by_group.csv` | Volume percentiles in mL |
| `fig6d_tract_effects.csv` | Standardized effects of log WMH and PVS volume at 100 points of 72 tracts, adjusted for each other, age, sex and protocol (1,463 scans) |
| `fig6e_adjusted_bins.csv` | Means of 20 equal groups of scans after adjustment |
| `fig6f_native_correlations.csv` | Partial correlations in native space, with and without WMH |
| `mni152_t1_slices.npz` | Four axial 1 mm slices (`z = -8, 6, 20, 34` mm) and filled intracranial brain masks from the public FSL `MNI152_T1_1mm` template, used as the anatomical underlay for Figure 6a and Supplementary Figure 1 |

Every summarized group holds at least 43 people. The exception is Figure 4d, whose reliability values come from three small repeatability samples (22, 10 and 8 scan pairs), as published in Supplementary Table 8.
