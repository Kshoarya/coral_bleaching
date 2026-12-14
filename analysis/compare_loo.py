"""Step 5 summary: does training on TWO datasets generalise better to the third than training on one?

Paired comparison on exactly the same images, per seed (bootstrap 95% CI of the AUC difference):
    unseen Coralscapes : NOAA+esahit model         vs  NOAA-only model   (and esahit-only)
    unseen esahit      : NOAA+Coralscapes model    vs  NOAA-only model
    unseen NOAA        : esahit+Coralscapes model  vs  esahit-only model
Plus: in-dataset scores split per dataset, and brightness-matched AUC on the unseen set (is it more than 'white = bleached'?).

Run from the repo root:   python analysis/compare_loo.py
Writes results/MobileNet_v4/{loo_paired.csv, loo_in_dataset.csv, loo_matched.csv}
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score

SEEDS = [42, 7, 2026]
V2, V4, OUT = Path("runs/MobileNet_v2"), Path("runs/MobileNet_v4"), Path("results/MobileNet_v4")
PAIRS = [  # unseen test, two-dataset run, single-dataset runs to compare with
    ("coralscapes_all", "noaa+esahit", ["noaa", "esahit"]),
    ("esahit_all", "noaa+coralscapes", ["noaa"]),
    ("noaa_all", "esahit+coralscapes", ["esahit"]),
]


def preds(run, test):
    p = pd.read_csv(run / f"preds_{test}.csv")
    p["rel_path"] = p.path.str.replace("\\", "/", regex=False).str.replace("data/raw/", "", regex=False)
    return p


def paired(a, b, n_boot=1000, seed=0):
    j = a.merge(b, on="rel_path", suffixes=("_a", "_b"))
    y, pa, pb = j.label_a.values, j.p_bleached_a.values, j.p_bleached_b.values
    d = roc_auc_score(y, pa) - roc_auc_score(y, pb)
    rng, ds = np.random.default_rng(seed), []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        ds.append(roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]))
    return roc_auc_score(y, pa), roc_auc_score(y, pb), d, *np.percentile(ds, [2.5, 97.5]), len(y)


def matched(p, bright, tol=10):
    p = p.merge(bright, on="rel_path")
    B, H = p[p.label == 1], p[p.label == 0]
    close = np.abs(B.bright.values[:, None] - H.bright.values[None, :]) < tol
    d = B.p_bleached.values[:, None] - H.p_bleached.values[None, :]
    return ((d > 0) + 0.5 * (d == 0))[close].mean()


def main():
    rows = []
    for test, two, singles in PAIRS:
        for single in singles:
            for s in SEEDS:
                a = preds(V4 / f"mbv3_cbam_multi_raw_{two}_s{s}", test)
                b = preds(V2 / f"mbv3_cbam_multi_raw_{single}_s{s}", test)
                auc2, auc1, d, lo, hi, n = paired(a, b)
                rows.append(dict(unseen=test, two_dataset=two, single=single, seed=s, n=n, auc_two=auc2,
                                 auc_single=auc1, dAUC=d, lo=lo, hi=hi,
                                 f1_two=f1_score(a.label, a.pred), f1_single=f1_score(b.label, b.pred)))
    pr = pd.DataFrame(rows)
    pr.round(4).to_csv(OUT / "loo_paired.csv", index=False)
    print("PAIRED (same images): two-dataset model minus single-dataset model")
    print(pr.round(3).to_string())
    print(pr.groupby(["unseen", "single"])[["auc_two", "auc_single", "dAUC", "f1_two", "f1_single"]].agg(["mean", "std"]).round(3).to_string())

    ins = []
    for two in ("noaa+esahit", "noaa+coralscapes", "esahit+coralscapes"):
        for s in SEEDS:
            p = preds(V4 / f"mbv3_cbam_multi_raw_{two}_s{s}", f"{two}_test")
            for ds in two.split("+"):
                g = p[p.rel_path.str.startswith(ds + "/")]
                ins.append(dict(trained_on=two, tested_on=f"{ds} test", seed=s, n=len(g), auc=roc_auc_score(g.label, g.p_bleached),
                                f1=f1_score(g.label, g.pred)))
    ins = pd.DataFrame(ins)
    ins.round(4).to_csv(OUT / "loo_in_dataset.csv", index=False)
    print("\nIN-DATASET test, split per dataset")
    print(ins.groupby(["trained_on", "tested_on"])[["auc", "f1"]].agg(["mean", "std"]).round(3).to_string())

    # brightness-matched AUC on the unseen set
    cs = pd.read_csv("results/coralscapes/brightness.csv") if Path("results/coralscapes/brightness.csv").exists() else None
    st = pd.read_csv("results/MobileNet_v3/image_stats.csv")
    st = st[st.variant == "raw"].rename(columns={"brightness": "bright"})[["rel_path", "bright", "dataset", "label"]]
    out = []
    for test, two, singles in PAIRS:
        ds = test.split("_")[0]
        if ds == "coralscapes":
            import cv2, sys
            sys.path.insert(0, "xai")
            import explain as X
            p0 = preds(V4 / f"mbv3_cbam_multi_raw_{two}_s42", test)
            br = []
            for rp in p0.rel_path:
                im = cv2.cvtColor(cv2.resize(cv2.imread("data/raw/" + rp), (224, 224)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
                br.append(X.brightness_colourfulness(im)[0])
            bright = pd.DataFrame({"rel_path": p0.rel_path, "bright": br})
            bonly = roc_auc_score(p0.label, br)
        else:
            bright = st[st.dataset == ds][["rel_path", "bright"]]
            g = st[st.dataset == ds]
            bonly = roc_auc_score(g.label, g.bright)
        for s in SEEDS:
            for name, run in [(two, V4 / f"mbv3_cbam_multi_raw_{two}_s{s}")] + \
                             [(sg, V2 / f"mbv3_cbam_multi_raw_{sg}_s{s}") for sg in singles]:
                out.append(dict(unseen=test, model=name, seed=s, matched_auc=matched(preds(run, test), bright),
                                brightness_only_auc=bonly))
    m = pd.DataFrame(out)
    m.round(4).to_csv(OUT / "loo_matched.csv", index=False)
    print("\nBRIGHTNESS-MATCHED AUC on the unseen set (0.5 = brightness only)")
    print(m.groupby(["unseen", "model"])[["matched_auc", "brightness_only_auc"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
