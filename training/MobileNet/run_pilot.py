"""Pilot: does the improved CBAM (cbam_multi) or SE beat no attention?  Runs seed by seed.

Run from the repo root (Anaconda prompt, env active):
    python training/MobileNet/run_pilot.py

New runs (15):  per seed  NOAA: se, cbam_multi   |   esahit: none, se, cbam_multi
Reused (v1, same code path, results/MobileNet/results.csv):  NOAA: none, cbam   |   esahit: cbam

- Each run's full output goes to logs/v2/<run>.txt
- New runs go to runs/MobileNet_v2/ and results/MobileNet_v2/results.csv (v1 files are never touched)
- After every seed a comparison table is printed and saved to results/MobileNet_v2/pilot_summary.csv
- Already finished runs are skipped, so the script can be stopped and restarted.
"""
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SEEDS = [42, 7, 2026]
PLAN = [("noaa", "esahit", "se"), ("noaa", "esahit", "cbam_multi"),
        ("esahit", "noaa", "none"), ("esahit", "noaa", "se"), ("esahit", "noaa", "cbam_multi")]
OUT, V1_OUT = Path("runs/MobileNet_v2"), Path("runs/MobileNet")
RES, V1_RES = Path("results/MobileNet_v2/results.csv"), Path("results/MobileNet/results.csv")
LOG = Path("logs/v2")
ORDER = ["none", "se", "cbam", "cbam_multi"]


def say(msg=""):
    print(msg, flush=True)


def run_dir(run):
    return OUT / run if (OUT / run).exists() else V1_OUT / run


def train(train_on, cross, att, seed):
    run = f"mbv3_{att}_raw_{train_on}_s{seed}"
    if (OUT / run / f"preds_{cross}_all.csv").exists():
        say(f"RUN  {run}: already done, skipped")
        return
    LOG.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    say(f"RUN  {run}: started {time.strftime('%H:%M')}")
    with open(LOG / f"{run}.txt", "w") as f:
        rc = subprocess.run([sys.executable, "-u", "training/MobileNet/train.py", "--train", train_on, "--cross", cross,
                             "--attention", att, "--seed", str(seed), "--out", str(OUT),
                             "--results-csv", str(RES)], stdout=f, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        say(f"RUN  {run}: FAILED (exit {rc}) - see {LOG / (run + '.txt')}")
        sys.exit(rc)
    r = pd.read_csv(RES)
    r = r[r.run == run].drop_duplicates("test_on", keep="last")
    parts = [f"{t.test_on}: AUC {t.roc_auc:.3f} F1 {t.f1:.3f}" for t in r.itertuples()]
    say(f"RUN  {run}: done in {(time.time() - t0) / 60:.1f} min | " + " | ".join(parts))


def load_results(seeds):
    frames = [pd.read_csv(p) for p in (V1_RES, RES) if p.exists()]
    df = pd.concat(frames).drop_duplicates(["run", "test_on"], keep="last")
    df = df[(df.variant == "raw") & (df.seed.isin(seeds))]
    return df[df.model == "mobilenetv3_large_100"]


def delta_auc(run_a, run_b, test, n_boot=500):
    """Paired bootstrap of AUC(a) - AUC(b) on the same images."""
    a = pd.read_csv(run_dir(run_a) / f"preds_{test}.csv")
    b = pd.read_csv(run_dir(run_b) / f"preds_{test}.csv")
    j = a.merge(b, on="path", suffixes=("_a", "_b"))
    y, pa, pb = j.label_a.values, j.p_bleached_a.values, j.p_bleached_b.values
    rng, d = np.random.default_rng(0), []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        d.append(roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]))
    return roc_auc_score(y, pa) - roc_auc_score(y, pb), np.percentile(d, 2.5), np.percentile(d, 97.5)


def summary(seeds):
    df = load_results(seeds)
    rows = []
    for (tr, te), g in df.groupby(["train_on", "test_on"]):
        for att in ORDER:
            h = g[g.attention == att].sort_values("seed")
            if h.empty:
                continue
            row = dict(train_on=tr, test_on=te, attention=att, n_seeds=len(h),
                       auc_mean=h.roc_auc.mean(), auc_sd=h.roc_auc.std(), f1_mean=h.f1.mean(), f1_sd=h.f1.std(),
                       recall=h.recall.mean(), specificity=h.specificity.mean(),
                       auc_per_seed=" ".join(f"{s}:{v:.3f}" for s, v in zip(h.seed, h.roc_auc)))
            ds = []
            if att != "none":
                for s in h.seed:
                    a, b = f"mbv3_{att}_raw_{tr}_s{s}", f"mbv3_none_raw_{tr}_s{s}"
                    if (run_dir(b) / f"preds_{te}.csv").exists():
                        d, lo, hi = delta_auc(a, b, te)
                        ds.append((s, d, lo, hi))
            row["dAUC_vs_none"] = " ".join(f"{s}:{d:+.3f}[{lo:+.3f},{hi:+.3f}]" for s, d, lo, hi in ds)
            row["wins_vs_none"] = f"{sum(lo > 0 for _, _, lo, _ in ds)}/{len(ds)}" if ds else ""
            row["losses_vs_none"] = f"{sum(hi < 0 for _, _, _, hi in ds)}/{len(ds)}" if ds else ""
            rows.append(row)
    t = pd.DataFrame(rows)
    RES.parent.mkdir(parents=True, exist_ok=True)
    t.round(4).to_csv(RES.parent / "pilot_summary.csv", index=False)

    say("=" * 108)
    say(f"PILOT SUMMARY after seeds {', '.join(map(str, seeds))}   (mean +/- SD over seeds; "
        "dAUC = AUC minus no-attention on the same images, 95% CI)")
    for (tr, te), g in t.groupby(["train_on", "test_on"], sort=False):
        kind = "in-dataset" if te.startswith(tr) else "UNSEEN dataset"
        say(f"--- trained on {tr} -> tested on {te} ({kind})")
        say(f"    {'attention':11s} {'seeds':>5s} {'ROC-AUC':>17s} {'F1':>17s} {'recall':>7s} {'spec':>6s}   "
            "dAUC vs none per seed [95% CI]")
        for r in g.itertuples():
            sd = lambda v: "" if np.isnan(v) else f" +/- {v:.3f}"
            say(f"    {r.attention:11s} {r.n_seeds:5d} {r.auc_mean:7.3f}{sd(r.auc_sd):10s} {r.f1_mean:7.3f}{sd(r.f1_sd):10s} "
                f"{r.recall:7.3f} {r.specificity:6.3f}   {r.dAUC_vs_none or '(reference)'}")
    say("    Read: a variant 'helps' only if its dAUC CI is above 0 in every seed.")
    say("=" * 108)


def main():
    say(f"Pilot started {time.strftime('%Y-%m-%d %H:%M')} | python {sys.executable}")
    done = []
    for seed in SEEDS:
        say(f"\n##### SEED {seed} #####")
        for tr, cross, att in PLAN:
            train(tr, cross, att, seed)
        done.append(seed)
        summary(done)
    say(f"\nPILOT FINISHED {time.strftime('%Y-%m-%d %H:%M')} -> results/MobileNet_v2/pilot_summary.csv")


if __name__ == "__main__":
    main()
