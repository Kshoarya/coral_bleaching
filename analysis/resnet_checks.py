"""ResNet50 baseline: brightness-matched AUC on the unseen datasets, next to the final MobileNetV3.

Is ResNet50's better cross-dataset AUC real coral understanding, or a stronger 'white = bleached' rule?
Matched AUC uses only bleached/healthy pairs within 10 brightness levels of each other (brightness alone = 0.5 there).

Run from the repo root (after training/ResNet50/run_resnet.py):   python analysis/resnet_checks.py
Writes results/ResNet50/matched.csv
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, "xai")
from compare_loo import matched, preds  # noqa: E402
import explain as X  # noqa: E402

SEEDS = [42, 7, 2026]
RN, MB = Path("runs/ResNet50"), Path("runs/MobileNet_v2")
TESTS = [("noaa", "esahit_all"), ("esahit", "noaa_all"), ("noaa", "coralscapes_all"), ("esahit", "coralscapes_all")]


def brightness(test):
    if test.startswith("coralscapes"):
        p0 = preds(RN / f"resnet50_cbam_multi_raw_noaa_s42", test)
        br = []
        for rp in p0.rel_path:
            im = cv2.cvtColor(cv2.resize(cv2.imread("data/raw/" + rp), (224, 224)), cv2.COLOR_BGR2RGB)
            br.append(X.brightness_colourfulness(im.astype(np.float32) / 255)[0])
        return pd.DataFrame({"rel_path": p0.rel_path, "bright": br})
    st = pd.read_csv("results/MobileNet_v3/image_stats.csv")
    st = st[(st.variant == "raw") & (st.dataset == test.split("_")[0])]
    return st.rename(columns={"brightness": "bright"})[["rel_path", "bright"]]


def main():
    rows, cache = [], {}
    for tr, test in TESTS:
        if test not in cache:
            cache[test] = brightness(test)
        for s in SEEDS:
            for model, run in (("ResNet50", RN / f"resnet50_cbam_multi_raw_{tr}_s{s}"),
                               ("MobileNetV3", MB / f"mbv3_cbam_multi_raw_{tr}_s{s}")):
                rows.append(dict(train_on=tr, test_on=test, model=model, seed=s,
                                 matched_auc=matched(preds(run, test), cache[test])))
    m = pd.DataFrame(rows)
    m.round(4).to_csv("results/ResNet50/matched.csv", index=False)
    print(m.groupby(["train_on", "test_on", "model"]).matched_auc.agg(["mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    main()
