"""Step 4 checks on the Coralscapes test: is the high AUC real, or just 'white = bleached'?

1. brightness-only AUC per dataset: how far a plain brightness rule gets on its own
2. photo-clustered 95% CI of each model's AUC (patches from the same photo are not independent)
3. brightness-matched AUC: only compare bleached/healthy pairs whose brightness differs by < 10 (0-255).
   Brightness cannot separate these pairs (a brightness rule scores 0.5), so whatever the model scores above 0.5
   comes from other features (texture, colour pattern, shape).

Run from the repo root after training/MobileNet/eval_coralscapes.py:
    python analysis/coralscapes_checks.py
"""
import glob
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "xai")
sys.path.insert(0, "training/MobileNet")
import explain as X  # noqa: E402
from data import load_splits, select  # noqa: E402

OUT = Path("results/coralscapes")
META = pd.read_csv("splits/coralscapes_all_patches.csv")


def brightness(paths):
    r = []
    for p in paths:
        im = cv2.cvtColor(cv2.resize(cv2.imread(str(p)), (224, 224)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        r.append(X.brightness_colourfulness(im))
    return np.array(r)


def load_preds(f, bright):
    p = pd.read_csv(f)
    p["rel_path"] = p.path.str.replace("data/raw/", "", regex=False)
    return p.merge(bright, on="rel_path")


def clustered_ci(p, n=1000, seed=0):
    rng, groups = np.random.default_rng(seed), p.groupby("image").indices
    imgs, a = list(groups), []
    for _ in range(n):
        idx = np.concatenate([groups[imgs[k]] for k in rng.choice(len(imgs), len(imgs))])
        s = p.iloc[idx]
        if s.label.nunique() == 2:
            a.append(roc_auc_score(s.label, s.p_bleached))
    return np.percentile(a, [2.5, 97.5])


def matched_auc(p, tol=10):
    B, H = p[p.label == 1], p[p.label == 0]
    close = np.abs(B.bright.values[:, None] - H.bright.values[None, :]) < tol
    d = B.p_bleached.values[:, None] - H.p_bleached.values[None, :]
    return ((d > 0) + 0.5 * (d == 0))[close].mean(), int(close.sum())


def main():
    rows, refs = [], {}
    sets = {"coralscapes_all": select(load_splits("splits/coralscapes.csv"), ["coralscapes"], "all"),
            "noaa_test": select(load_splits(), ["noaa"], "test"), "esahit_all": select(load_splits(), ["esahit"], "all")}
    for name, df in sets.items():
        f = brightness(df.path)
        refs[name] = pd.DataFrame({"rel_path": df.rel_path, "bright": f[:, 0]})
        rows.append(dict(dataset=name, n=len(df), auc_brightness_only=roc_auc_score(df.label, f[:, 0])))
    pd.DataFrame(rows).round(3).to_csv(OUT / "brightness_only_auc.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string())

    cs = refs["coralscapes_all"].merge(META[["rel_path", "image"]], on="rel_path")
    out = []
    for f in sorted(glob.glob("runs/MobileNet*/mbv3_*_raw_*_s*/preds_coralscapes_all.csv")):
        run = Path(f).parent.name
        p = load_preds(f, cs)
        lo, hi = clustered_ci(p)
        m, npairs = matched_auc(p)
        out.append(dict(run=run, attention=run.split("_raw_")[0][5:], train_on=run.split("_raw_")[1].rsplit("_s", 1)[0],
                        auc=roc_auc_score(p.label, p.p_bleached), ci_lo=lo, ci_hi=hi, matched_auc=m, matched_pairs=npairs))
    for s in (42, 7, 2026):   # in-dataset reference: NOAA model on NOAA test
        p = load_preds(f"runs/MobileNet_v2/mbv3_cbam_multi_raw_noaa_s{s}/preds_noaa_test.csv", refs["noaa_test"])
        m, npairs = matched_auc(p)
        out.append(dict(run=f"REFERENCE noaa_test s{s}", attention="cbam_multi", train_on="noaa",
                        auc=roc_auc_score(p.label, p.p_bleached), matched_auc=m, matched_pairs=npairs))
    o = pd.DataFrame(out)
    o.round(4).to_csv(OUT / "auc_ci_and_matched.csv", index=False)
    print(o.round(3).to_string())


if __name__ == "__main__":
    main()
