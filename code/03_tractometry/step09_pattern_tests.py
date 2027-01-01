#!/usr/bin/env python3
"""Compare the tract pattern of ageing with the patterns of disease, WMH and PVS.

Reads group-level maps only (data/normative_tractometry_v2.json.gz and
code/04_figures/inputs/fig7d_tract_effects.csv) and writes two tables to code/04_figures/inputs/.
Each tract is the mean of points 5 to 94; left and right tracts are averaged (41 units).
P values come from Moran spectral randomization, which keeps the spatial autocorrelation of the
ageing map; intervals come from resampling the 41 units. Exploratory analysis.
"""

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common_paths import APP_DIR

INPUTS = Path(__file__).resolve().parents[1] / "04_figures" / "inputs"
N_NULL, N_BOOT = 10000, 10000
rng = np.random.default_rng(2027)

with gzip.open(Path(APP_DIR) / "data" / "normative_tractometry_v2.json.gz", "rt") as f:
    tract = json.load(f)
names = tract["tract_names"]
stem = [n.replace("_left", "").replace("_right", "") for n in names]
units = sorted(set(stem))
members = [[i for i, s in enumerate(stem) if s == u] for u in units]


def per_unit(profile):
    """Mean of points 5 to 94, then of left and right."""
    value = np.nanmean(np.asarray(profile, float)[:, 5:95], axis=1)
    return np.array([value[i].mean() for i in members])


decade = {k: np.array(v) for k, v in tract["decade_combat_2"].items()}
contrast = {k: np.array(v["beta"]) for k, v in tract["contrasts"].items()}
slope_50 = np.array(tract["cn_slope_50plus"])
ageing = {
    "80+ vs 18-29": 100 * (decade["80+"] - decade["18-29"]) / decade["18-29"],
    "slope in people 50+": 100 * slope_50 / decade["60-69"],
    "standardized age effect": contrast["CN_Age"],
}
effects = pd.read_csv(INPUTS / "fig7d_tract_effects.csv")


def effect(column):
    order = effects["tract"].map(names.index)
    out = np.full((72, 100), np.nan)
    out[order, effects["node"]] = effects[column]
    return out


patterns = {
    "MCI": contrast["MCI_vs_CN"],
    "Dementia": contrast["Dementia_vs_CN"],
    "Focal epilepsy": np.array(tract["group_mean_z_4"]["Epilepsy"]),
    "Small vessel disease": contrast["SHIVA_ext_vs_min"],
    "WMH volume": np.stack([effect("wmh_free_water"), effect("wmh_anisotropy")], 1),
    "PVS volume": np.stack([effect("pvs_free_water"), effect("pvs_anisotropy")], 1),
}

# distance between units: mean closest distance of their centre lines, both hemispheres folded together
line = np.array(tract["centroids_100"], float)
line[:, :, 0] = np.abs(line[:, :, 0])
line = np.stack([line[i].mean(0) for i in members])[:, 5:95:5]
n = len(units)
distance = np.zeros((n, n))
for i in range(n):
    for j in range(i):
        d = np.linalg.norm(line[i][:, None] - line[j][None], axis=2)
        distance[i, j] = distance[j, i] = (d.min(0).mean() + d.min(1).mean()) / 2
weight = 1 / np.where(distance > 0, distance, np.inf)
centre = np.eye(n) - 1 / n
values, vectors = np.linalg.eigh(centre @ weight @ centre)
vectors = vectors[:, np.abs(values) > 1e-10 * np.abs(values).max()]


def compare(x, y):
    rho = stats.spearmanr(x, y)[0]
    z = stats.rankdata(x) - (n + 1) / 2
    signs = rng.choice([-1, 1], (N_NULL, vectors.shape[1]))
    null = np.argsort(np.argsort((signs * (vectors.T @ z)) @ vectors.T, axis=1), axis=1) - (n - 1) / 2
    target = stats.rankdata(y) - (n + 1) / 2
    null_rho = null @ target / np.sqrt((null[0] ** 2).sum() * (target**2).sum())
    p = (1 + (np.abs(null_rho) >= abs(rho)).sum()) / (N_NULL + 1)
    boot = [stats.spearmanr(x[k], y[k])[0] for k in rng.integers(0, n, (N_BOOT, n))]
    low, high = np.nanpercentile(boot, [2.5, 97.5])
    return dict(rho=rho, ci_low=low, ci_high=high, p_spatial=p)


rows = []
for age_name, age_map in ageing.items():
    age = [per_unit(age_map[:, k]) for k in (0, 1)]
    for pattern, effect_map in patterns.items():
        for k, measure in enumerate(("free water", "tissue anisotropy")):
            rows.append(
                dict(
                    ageing_map=age_name,
                    comparison=pattern,
                    measure=measure,
                    **compare(age[k], per_unit(effect_map[:, k])),
                )
            )
    rows.append(
        dict(ageing_map=age_name, comparison="Free water against tissue anisotropy", measure="ageing", **compare(*age))
    )
    dementia = per_unit(patterns["Dementia"][:, 1])
    for other in ("Small vessel disease", "WMH volume"):
        second = per_unit(patterns[other][:, 1])
        draws = rng.integers(0, n, (N_BOOT, n))
        gap = [stats.spearmanr(age[1][k], dementia[k])[0] - stats.spearmanr(age[1][k], second[k])[0] for k in draws]
        low, high = np.nanpercentile(gap, [2.5, 97.5])
        value = stats.spearmanr(age[1], dementia)[0] - stats.spearmanr(age[1], second)[0]
        rows.append(
            dict(
                ageing_map=age_name,
                comparison=f"Dementia minus {other}",
                measure="tissue anisotropy",
                rho=value,
                ci_low=low,
                ci_high=high,
            )
        )
svd, wmh = (per_unit(patterns[p][:, 1]) for p in ("Small vessel disease", "WMH volume"))
rows.append(
    dict(
        ageing_map="none",
        comparison="Small vessel disease against WMH volume",
        measure="tissue anisotropy",
        **compare(svd, wmh),
    )
)
table = pd.DataFrame(rows)
table["q_fdr"] = np.nan
for age_name in ageing:
    index = table.index[(table.ageing_map == age_name) & table.comparison.isin(list(patterns))]
    table.loc[index, "q_fdr"] = stats.false_discovery_control(table.loc[index, "p_spatial"])
table.round(4).to_csv(INPUTS / "pattern_tests.csv", index=False)

maps = {
    "tract": units,
    "ageing_free_water": per_unit(ageing["80+ vs 18-29"][:, 0]),
    "ageing_anisotropy": per_unit(ageing["80+ vs 18-29"][:, 1]),
}
for pattern, effect_map in patterns.items():
    key = pattern.lower().replace(" ", "_")
    maps[key + "_free_water"], maps[key + "_anisotropy"] = (per_unit(effect_map[:, k]) for k in (0, 1))
pd.DataFrame(maps).round(4).to_csv(INPUTS / "pattern_maps.csv", index=False)
print(table.round(3).to_string())
