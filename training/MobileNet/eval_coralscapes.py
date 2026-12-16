"""Step 4: test the ALREADY TRAINED models on the new Red Sea dataset (CoralscapesV2 patches). No training.

For every saved raw-image run in runs/MobileNet_v2 (no-attention NOAA runs: runs/MobileNet) (MobileNetV3 with CBAM-multi, SE or no attention; NOAA- or
esahit-trained; 3 seeds) predict the Coralscapes patches (all splits = 'all', and the official test sites = 'test').

Writes  runs/MobileNet_v2/<run>/preds_coralscapes_{all,test}.csv   and   results/coralscapes/results.csv
Then    paired AUC difference CBAM-multi minus no-attention on the same patches -> results/coralscapes/attention_delta.csv

Run from the repo root (after preprocessing/make_coralscapes_patches.py):
    python training/MobileNet/eval_coralscapes.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from data import load_splits, select  # noqa: E402
from evaluate import evaluate_and_log  # noqa: E402
from models import CoralNet  # noqa: E402

RUNS = Path("runs/MobileNet_v2")
RUNS_V1 = Path("runs/MobileNet")  # no-attention NOAA runs live here (same recipe)
SPLITS = "splits/coralscapes.csv"
RESULTS = Path("results/coralscapes/results.csv")
SEEDS = [42, 7, 2026]


def find(att, tr, s):
    for root in (RUNS, RUNS_V1):
        r = root / f"mbv3_{att}_raw_{tr}_s{s}"
        if (r / "best.pt").exists():
            return r
    return None


def run_one(run, df_all, df_test, device):
    cfg = json.loads((run / "config.json").read_text())
    cfg["results_csv"] = str(RESULTS)
    model = CoralNet(cfg["backbone"], 2, cfg["attention"], pretrained=False).to(device)
    model.load_state_dict(torch.load(run / "best.pt", map_location=device, weights_only=True))
    print(f"== {run.name}")
    for name, df in (("coralscapes_all", df_all), ("coralscapes_test", df_test)):
        evaluate_and_log(model, df, name, cfg, run, device, workers=0)


def paired_delta(a_csv, b_csv, n_boot=2000, seed=0):
    a, b = pd.read_csv(a_csv), pd.read_csv(b_csv)
    j = a.merge(b, on="path", suffixes=("_a", "_b"))
    y, pa, pb = j.label_a.values, j.p_bleached_a.values, j.p_bleached_b.values
    d = roc_auc_score(y, pa) - roc_auc_score(y, pb)
    rng, ds = np.random.default_rng(seed), []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            ds.append(roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]))
    return d, np.percentile(ds, 2.5), np.percentile(ds, 97.5), len(y)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = load_splits(SPLITS)
    df_all, df_test = select(df, ["coralscapes"], "all"), select(df, ["coralscapes"], "test")
    print(f"patches: all={len(df_all)} (bleached {df_all.label.mean():.0%})  test={len(df_test)}")
    if RESULTS.exists():
        RESULTS.unlink()
    for att in ("cbam_multi", "none", "se"):
        for tr in ("noaa", "esahit"):
            for s in SEEDS:
                run = find(att, tr, s)
                if run and (run / "best.pt").exists():
                    run_one(run, df_all, df_test, device)
    rows = []
    for tr in ("noaa", "esahit"):
        for s in SEEDS:
            a, b = find("cbam_multi", tr, s), find("none", tr, s)
            if a and b and (b / "preds_coralscapes_all.csv").exists():
                d, lo, hi, n = paired_delta(a / "preds_coralscapes_all.csv", b / "preds_coralscapes_all.csv")
                rows.append(dict(train_on=tr, seed=s, n=n, dAUC_cbam_minus_none=round(d, 4), lo=round(lo, 4), hi=round(hi, 4)))
    pd.DataFrame(rows).to_csv(RESULTS.parent / "attention_delta.csv", index=False)
    r = pd.read_csv(RESULTS)
    print("\n", r.groupby(["attention", "train_on", "test_on"])[["roc_auc", "f1", "balanced_accuracy", "recall", "specificity"]]
          .agg(["mean", "std"]).round(3).to_string())
    print("\n", pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    main()
