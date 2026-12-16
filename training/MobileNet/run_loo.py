"""Step 5: leave-one-dataset-out. Train on TWO datasets, test on the THIRD one the model never saw.

    train NOAA + esahit        -> test all Coralscapes   (new region: Red Sea)
    train NOAA + Coralscapes   -> test all esahit        (new source: web / mixed photos)
    train esahit + Coralscapes -> test all NOAA          (new region: Hawaii)
x 3 seeds (42, 7, 2026) = 9 runs. MobileNetV3 + CBAM-multi, raw images, same recipe as every earlier run.

Run from the repo root (Anaconda prompt, env 'coral' active), AFTER the Coralscapes train split is downloaded and
preprocessing/make_coralscapes_patches.py has been re-run (it writes splits/three_datasets.csv):
    python training/MobileNet/run_loo.py

- Runs go to runs/MobileNet_v4/, numbers to results/MobileNet_v4/results.csv, full logs to logs/v4/<run>.txt
- shared/splits_share.csv is NOT changed: splits/three_datasets.csv = the team split + the Coralscapes rows
- Finished runs are skipped, so the script can be stopped (Ctrl+C) and started again.
- At the end a table compares each unseen-dataset AUC with the single-dataset models from before.
"""
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ATT, SEEDS = "cbam_multi", [42, 7, 2026]
PLAN = [(["noaa", "esahit"], "coralscapes"), (["noaa", "coralscapes"], "esahit"), (["esahit", "coralscapes"], "noaa")]
SPLITS = "splits/three_datasets.csv"
OUT, RES, LOG = Path("runs/MobileNet_v4"), Path("results/MobileNet_v4/results.csv"), Path("logs/v4")


def say(msg=""):
    print(msg, flush=True)


def train(train_on, cross, seed):
    run = f"mbv3_{ATT}_raw_{'+'.join(train_on)}_s{seed}"
    if (OUT / run / f"preds_{cross}_all.csv").exists():
        say(f"RUN  {run}: already done, skipped")
        return
    LOG.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    say(f"RUN  {run}: started {time.strftime('%H:%M')}  (progress: {LOG / (run + '.txt')})")
    with open(LOG / f"{run}.txt", "w") as f:
        rc = subprocess.run([sys.executable, "-u", "training/MobileNet/train.py", "--splits", SPLITS, "--train", *train_on,
                             "--cross", cross, "--attention", ATT, "--variant", "raw", "--seed", str(seed),
                             "--out", str(OUT), "--results-csv", str(RES)],
                            stdout=f, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        say(f"RUN  {run}: FAILED (exit {rc}) - see {LOG / (run + '.txt')}")
        sys.exit(rc)
    r = pd.read_csv(RES)
    r = r[r.run == run].drop_duplicates("test_on", keep="last")
    parts = [f"{t.test_on}: AUC {t.roc_auc:.3f} F1 {t.f1:.3f}" for t in r.itertuples()]
    say(f"RUN  {run}: done in {(time.time() - t0) / 60:.1f} min | " + " | ".join(parts))


def summary():
    r = pd.read_csv(RES).drop_duplicates(["run", "test_on"], keep="last")
    r = r[r.test_on.str.endswith("_all")]
    say("\nUnseen dataset, mean +- SD over seeds (trained on two datasets):")
    say(r.groupby(["train_on", "test_on"])[["roc_auc", "f1", "balanced_accuracy", "recall", "specificity"]]
        .agg(["mean", "std"]).round(3).to_string())
    say("\nFor comparison, single-dataset CBAM-multi models (earlier runs):")
    say("  noaa   -> esahit_all      AUC 0.557 +- 0.025      esahit -> noaa_all        AUC 0.655 +- 0.007")
    say("  noaa   -> coralscapes     see results/coralscapes/results.csv")


if __name__ == "__main__":
    if not Path(SPLITS).exists():
        sys.exit(f"{SPLITS} not found: run  python preprocessing/make_coralscapes_patches.py  first")
    if "train" not in set(pd.read_csv(SPLITS).query("dataset == 'coralscapes'").split):
        sys.exit("Coralscapes has no train patches yet: download data/train-* and re-run make_coralscapes_patches.py")
    for seed in SEEDS:
        for train_on, cross in PLAN:
            train(train_on, cross, seed)
    summary()
