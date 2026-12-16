"""Combine all seeds into report-ready tables.

python training/MobileNet/summarize_seeds.py

Writes:
  results/MobileNet/summary_seeds.csv   mean ± std over seeds, per configuration and test set
  results/MobileNet/mcnemar_seeds.csv   CBAM vs no attention, McNemar test for every seed
"""
from pathlib import Path

import pandas as pd
from scipy.stats import chi2

RES = Path("results/MobileNet")
RUNS = Path("runs/MobileNet")
METRICS = ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc"]

df = pd.read_csv(RES / "results.csv")
df = df.drop_duplicates(subset=["run", "test_on"], keep="last")      # a re-run replaces the old row

# 1. mean ± std over seeds
keys = ["model", "attention", "variant", "train_on", "test_on"]
rows = []
for k, g in df.groupby(keys):
    row = dict(zip(keys, k), seeds=" ".join(str(s) for s in sorted(g.seed.unique())), n_seeds=g.seed.nunique())
    for m in METRICS:
        std = g[m].std() if len(g) > 1 else float("nan")
        row[m] = f"{g[m].mean():.3f} ± {std:.3f}" if len(g) > 1 else f"{g[m].mean():.3f}"
    rows.append(row)
summary = pd.DataFrame(rows)
summary.to_csv(RES / "summary_seeds.csv", index=False)
print(summary[["attention", "train_on", "test_on", "n_seeds", "f1", "roc_auc"]].to_string(index=False))


# 2. CBAM vs no attention, McNemar per seed
def mcnemar(a_csv, b_csv):
    j = pd.read_csv(a_csv).merge(pd.read_csv(b_csv), on="path", suffixes=("_a", "_b"))
    ca, cb = j.pred_a == j.label_a, j.pred_b == j.label_b
    b, c = int((ca & ~cb).sum()), int((~ca & cb).sum())
    if b + c == 0:
        return b, c, 1.0
    return b, c, float(1 - chi2.cdf((abs(b - c) - 1) ** 2 / (b + c), 1))


tests = []
for seed in sorted(df.seed.unique()):
    for test in ["noaa_test", "esahit_all"]:
        a = RUNS / f"mbv3_cbam_raw_noaa_s{seed}" / f"preds_{test}.csv"
        b = RUNS / f"mbv3_none_raw_noaa_s{seed}" / f"preds_{test}.csv"
        if a.exists() and b.exists():
            n01, n10, p = mcnemar(a, b)
            tests.append(dict(seed=seed, test_on=test, cbam_right_none_wrong=n01, cbam_wrong_none_right=n10,
                              p_value=round(p, 5), verdict="real difference" if p < 0.05 else "no real difference"))
if tests:
    t = pd.DataFrame(tests)
    t.to_csv(RES / "mcnemar_seeds.csv", index=False)
    print("\nCBAM vs no attention (McNemar):")
    print(t.to_string(index=False))
print(f"\nsaved -> {RES / 'summary_seeds.csv'}" + (f" and {RES / 'mcnemar_seeds.csv'}" if tests else ""))
