"""
Group summaries of WMH and PVS for the FreeWater Brain Charts paper.
Run on your local workspace or HPC environment. It writes group results only: no IDs, no rows for single people,
and nothing for any group with fewer than 10 scans.

Step 1, see which columns the table has (prints names only, no data):
    python export_wmh_pvs_summary.py MASTER.csv --columns
Step 2, make the summaries:
    python export_wmh_pvs_summary.py MASTER.csv --out nc_export

Needs numpy and pandas.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

# ---- Edit the names on the right if your table uses others --------------------
COL = {
    "cohort": "cohort",
    "subject": "uid",
    "age": "age",
    "sex": "sex",             # F / M
    "group": "clin_group",
    "wmh": "wmh_ml",          # total WMH volume in mL
    "pvs": "pvs_ml",          # total PVS volume in mL
    "fw": "mni_wm_fw_pct",    # global free water centile
    "fat": "mni_wm_fat_pct",  # global tissue anisotropy centile
    "score": "vtrm_fw_pct",   # pattern score centile
}
# -------------------------------------------------------------------------------
MIN_N = 10
AGE_EDGES = [18, 30, 40, 50, 60, 70, 80, 100]


def quantiles(x):
    q = np.nanpercentile(x, [10, 25, 50, 75, 90])
    return dict(zip(["p10", "p25", "p50", "p75", "p90"], q.round(4)))


def count(x):
    """Number of values, or '<10' when it is small."""
    n = int(x.notna().sum())
    return n if n == 0 or n >= MIN_N else f"<{MIN_N}"


def residual(y, X):
    """Part of y that the covariates X do not explain."""
    X = np.column_stack([np.ones(len(X)), X])
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]


def covariates(d, extra=None):
    X = [d["age"].to_numpy(float), (d["sex"].astype(str).str.upper().str[0] == "M").to_numpy(float)]
    X += [c.to_numpy(float) for _, c in pd.get_dummies(d["cohort"], drop_first=True).items()]
    if extra:
        X.append(d[extra].to_numpy(float))
    return np.column_stack(X)


def pairs():
    """Marker, outcome, extra covariate. Anisotropy and score are adjusted for free water."""
    for marker in ("wmh", "pvs"):
        for outcome, extra in (("fw", None), ("fat", "fw"), ("score", "fw")):
            yield marker, outcome, extra


def main():
    p = argparse.ArgumentParser()
    p.add_argument("master")
    p.add_argument("--columns", action="store_true", help="only list the column names")
    p.add_argument("--out", default="nc_export")
    a = p.parse_args()

    if a.columns:
        print("\n".join(pd.read_csv(a.master, nrows=0).columns))
        return

    raw = pd.read_csv(a.master, low_memory=False)
    missing = [f"{k} -> {v}" for k, v in COL.items() if v not in raw.columns]
    if missing:
        sys.exit("These columns were not found. Edit COL at the top of the script:\n  " + "\n  ".join(missing))
    d = raw[list(COL.values())].copy()
    d.columns = list(COL)
    d = d[d["age"].notna() & d["sex"].notna() & (d["wmh"].notna() | d["pvs"].notna())]
    os.makedirs(a.out, exist_ok=True)
    sets = {"all_cohorts": d}
    sets.update({f"cohort:{c}": g for c, g in d.groupby("cohort")})

    # 1. Volumes by age and by clinical group
    by_age, by_group = [], []
    for name, g in sets.items():
        for m in ("wmh", "pvs"):
            v = g[g[m].notna()]
            for band, b in v.groupby(pd.cut(v["age"], AGE_EDGES, right=False), observed=True):
                if len(b) >= MIN_N:
                    by_age.append({"set": name, "marker": m, "age_from": band.left, "age_to": band.right, "n": len(b), **quantiles(b[m])})
            for grp, b in v.groupby("group"):
                if len(b) >= MIN_N:
                    by_group.append({"set": name, "marker": m, "group": grp, "n": len(b), "median_age": round(b["age"].median(), 1), **quantiles(b[m])})
    pd.DataFrame(by_age).to_csv(f"{a.out}/volumes_by_age.csv", index=False)
    pd.DataFrame(by_group).to_csv(f"{a.out}/volumes_by_group.csv", index=False)

    # 2. Partial correlations, for all cohorts together and for each one
    # 3. Averages in 20 equal bins of the marker, for an adjusted scatter plot
    corr, bins = [], []
    for name, g in sets.items():
        for m, y, extra in pairs():
            need = ["age", "sex", "cohort", m, y] + ([extra] if extra else [])
            b = g.dropna(subset=need)
            if len(b) < 30:
                continue
            X = covariates(b, extra)
            rm = residual(np.log1p(b[m].to_numpy(float)), X)
            ry = residual(b[y].to_numpy(float), X)
            r = np.corrcoef(rm, ry)[0, 1]
            half = 1.96 / np.sqrt(len(b) - X.shape[1] - 3)
            corr.append({"set": name, "marker": m, "outcome": y, "n": len(b), "r": round(r, 4),
                         "ci_low": round(np.tanh(np.arctanh(r) - half), 4), "ci_high": round(np.tanh(np.arctanh(r) + half), 4)})
            k = min(20, len(b) // MIN_N)
            for i, idx in enumerate(np.array_split(np.argsort(rm), k)):
                bins.append({"set": name, "marker": m, "outcome": y, "bin": i + 1, "n": len(idx),
                             "marker_mean": round(rm[idx].mean(), 5), "outcome_mean": round(ry[idx].mean(), 5),
                             "outcome_se": round(ry[idx].std(ddof=1) / np.sqrt(len(idx)), 5)})
    pd.DataFrame(corr).to_csv(f"{a.out}/partial_correlations.csv", index=False)
    pd.DataFrame(bins).to_csv(f"{a.out}/adjusted_scatter_bins.csv", index=False)

    # 4. Who is in the analysis
    who = []
    for name, g in sets.items():
        n_f = int((g["sex"].astype(str).str.upper().str[0] == "F").sum())
        if len(g) >= MIN_N:
            who.append({"set": name, "scans": len(g), "people": g[["cohort", "subject"]].drop_duplicates().shape[0],
                        "percent_women": round(100 * n_f / len(g), 1) if min(n_f, len(g) - n_f) >= MIN_N else None,
                        "median_age": round(g["age"].median(), 1), "with_wmh": count(g["wmh"]), "with_pvs": count(g["pvs"])})
    pd.DataFrame(who).to_csv(f"{a.out}/participants.csv", index=False)
    print(f"Wrote 5 files to {a.out}/")
    print(pd.DataFrame(corr).query("set == 'all_cohorts'").to_string(index=False))


if __name__ == "__main__":
    main()
