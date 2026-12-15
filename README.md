# FreeWater Brain Charts (v0.1 Preliminary)

Interactive lifespan normative reference charts for white-matter **Free Water (`FW`)**, **Free-Water-Corrected Fractional Anisotropy (`FA_t`)**, and **Voxelwise Topographic Reference Modelling (`vTRM-FW`)** across ages **15.6–95.5 years** (`N = 3,088` cognitively normal reference scans; `4,208` total multi-shell & external validation scans across 19 cohorts).

**Live App:** https://mohammadhadiaarabi.github.io/freewater-brain-charts/

## Features
- **Overview:** Lifespan `FW` vs. `FA_t` divergence, CN decade coverage, sensitivity/repeatability metrics, Wave-4 universal single-shell `DL-FWE` bridge, and 19-cohort QC summary.
- **3D MNI152 Brain Viewer:** Interactive Axial/Coronal/Sagittal slices of group-averaged CN age-decade (`<25` to `80+` yr) and clinical MNI152 2 mm atlases, with **Compare / Diff (A − B)** mode, an interactive **All-CSF Distance Filter (`1–5 mm`)**, and live JHU/Lobar/Arterial/CSF-distance crosshair readout.
- **Normative Brain Charts:** CDC-style 5th–95th quantile regression curves (+ GAMLSS comparator & 95% bootstrap CIs) across **52 anatomical targets** (Global WM, 6 Lobes, 4 Arterial Territories, 41 JHU-ICBM tracts).
- **Patient Lookup, Longitudinal & Batch CSV:** Client-side TE-harmonized single-patient scorer, multi-visit longitudinal trajectory tracker, and zero-upload client-side Batch CSV scorer.
- **Clinical Staging & Biomarkers:** Interactive anonymized clinical archetypes driving both **Microstructural Stage (`FW × FA_t`)** and **Spatial Atypicality (`FW × vTRM-FW`)** quadrants, Top 10 JHU-ICBM tracts, printable 1-page research summary, and cognitive/PET/plasma/WMH/PVS validation.

## Privacy & Research Notice
Strictly for academic research use (not a diagnostic device). Zero individual participant records, subject IDs, or DUA-restricted data are included — all embedded assets are strictly aggregate curves, group statistics, and group-averaged (`N ≥ 25`) atlases.
