"""Preprocessing run: MobileNetV3 + CBAM (cbam_multi) on 'wbclahe' images, 3 seeds, both directions.

Run from the repo root (Anaconda prompt, env 'coral' active), AFTER making the images:
    python preprocessing/enhance.py --method wbclahe
    python training/MobileNet/run_preproc.py

6 runs: per seed  train NOAA -> test NOAA test + all esahit   |   train esahit -> test esahit test + all NOAA
- Each run's full output goes to logs/v3/<run>.txt
- Runs go to runs/MobileNet_v3/, numbers to results/MobileNet_v3/results.csv (earlier files are never touched)
- After every seed a table compares wbclahe against the same model on raw images (runs/MobileNet_v2) and is
  saved to results/MobileNet_v3/preproc_summary.csv
- Finished runs are skipped, so the script can be stopped (Ctrl+C) and started again.
"""
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

VARIANT, ATT = "wbclahe", "cbam_multi"
SEEDS = [42, 7, 2026]
PLAN = [("noaa", "esahit"), ("esahit", "noaa")]
OUT, RAW_OUT = Path("runs/MobileNet_v3"), Path("runs/MobileNet_v2")
RES = Path("results/MobileNet_v3/results.csv")
LOG = Path("logs/v3")


def say(msg=""):
    print(msg, flush=True)


def name(variant, train_on, seed):
    return f"mbv3_{ATT}_{variant}_{train_on}_s{seed}"


def train(train_on, cross, seed):
    run = name(VARIANT, train_on, seed)
    if (OUT / run / f"preds_{cross}_all.csv").exists():
        say(f"RUN  {run}: already done, skipped")
        return
    LOG.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    say(f"RUN  {run}: started {time.strftime('%H:%M')}  (progress: {LOG / (run + '.txt')})")
    with open(LOG / f"{run}.txt", "w") as f:
        rc = subprocess.run([sys.executable, "-u", "training/MobileNet/train.py", "--train", train_on, "--cross", cross,
                             "--attention", ATT, "--variant", VARIANT, "--seed", str(seed), "--out", str(OUT),
                             "--results-csv", str(RES)], stdout=f, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        say(f"RUN  {run}: FAILED (exit {rc}) - see {LOG / (run + '.txt')}")
        sys.exit(rc)
    r = pd.read_csv(RES)
    r = r[r.run == run].drop_duplicates("test_on", keep="last")
    parts = [f"{t.test_on}: AUC {t.roc_auc:.3f} F1 {t.f1:.3f}" for t in r.itertuples()]
    say(f"RUN  {run}: done in {(time.time() - t0) / 60:.1f} min | " + " | ".join(parts))


def delta_auc(a_dir, b_dir, test, n_boot=500):
    """Paired bootstrap of AUC(a) - AUC(b) on the same images (matched by rel_path, not file path)."""
    a = pd.read_csv(a_dir / f"preds_{test}.csv")
    b = pd.read_csv(b_dir / f"preds_{test}.csv")
    for d in (a, b):   # wbclahe paths live under data/enhanced/..., raw under data/raw/... -> compare by file stem
        d["key"] = d.path.str.replace("\\", "/").str.split("/").str[-3:].str.join("/").str.rsplit(".", n=1).str[0]
    j = a.merge(b, on="key", suffixes=("_a", "_b"))
    y, pa, pb = j.label_a.values, j.p_bleached_a.values, j.p_bleached_b.values
    rng, d = np.random.default_rng(0), []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        d.append(roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]))
    return roc_auc_score(y, pa) - roc_auc_score(y, pb), np.percentile(d, 2.5), np.percentile(d, 97.5), len(y)


def summary(seeds):
    rows = []
    for tr, cross in PLAN:
        for test in (f"{tr}_test", f"{cross}_all"):
            for s in seeds:
                a, b = OUT / name(VARIANT, tr, s), RAW_OUT / name("raw", tr, s)
                if not (b / f"preds_{test}.csv").exists():
                    continue
                pa, pb = pd.read_csv(a / f"preds_{test}.csv"), pd.read_csv(b / f"preds_{test}.csv")
                d, lo, hi, n = delta_auc(a, b, test)
                rows.append(dict(train_on=tr, test_on=test, seed=s, n=n,
                                 auc_raw=roc_auc_score(pb.label, pb.p_bleached),
                                 auc_wbclahe=roc_auc_score(pa.label, pa.p_bleached), dAUC=d, lo=lo, hi=hi))
    t = pd.DataFrame(rows)
    RES.parent.mkdir(parents=True, exist_ok=True)
    t.round(4).to_csv(RES.parent / "preproc_summary.csv", index=False)
    say("=" * 100)
    say(f"SUMMARY after seeds {', '.join(map(str, seeds))}: MobileNetV3 + CBAM, raw images vs wbclahe images")
    say(f"    {'train -> test':26s} {'AUC raw':>16s} {'AUC wbclahe':>16s}   dAUC per seed [95% CI]")
    for (tr, te), g in t.groupby(["train_on", "test_on"], sort=False):
        sd = lambda v: f" +/- {v.std():.3f}" if len(v) > 1 else ""
        per = " ".join(f"{r.seed}:{r.dAUC:+.3f}[{r.lo:+.3f},{r.hi:+.3f}]" for r in g.itertuples())
        kind = "same dataset" if te.startswith(tr) else "NEW dataset"
        say(f"    {tr + ' -> ' + te:26s} {g.auc_raw.mean():6.3f}{sd(g.auc_raw):10s} {g.auc_wbclahe.mean():6.3f}{sd(g.auc_wbclahe):10s}"
            f"   {per}   ({kind})")
    say("    Read: preprocessing 'helps' where dAUC is above 0 with the whole CI above 0, in every seed.")
    say("=" * 100)


def main():
    if not Path(f"data/enhanced/{VARIANT}").exists():
        say(f"data/enhanced/{VARIANT}/ not found - first run:  python preprocessing/enhance.py --method {VARIANT}")
        sys.exit(1)
    say(f"Preprocessing run started {time.strftime('%Y-%m-%d %H:%M')} | python {sys.executable}")
    done = []
    for seed in SEEDS:
        say(f"\n##### SEED {seed} #####")
        for tr, cross in PLAN:
            train(tr, cross, seed)
        done.append(seed)
        summary(done)
    say(f"\nFINISHED {time.strftime('%Y-%m-%d %H:%M')} -> results/MobileNet_v3/preproc_summary.csv")


if __name__ == "__main__":
    main()
