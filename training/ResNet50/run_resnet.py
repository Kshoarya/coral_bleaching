"""ResNet50 baseline: the SAME recipe as the final MobileNetV3 model, only the backbone changes.

ResNet50 (ImageNet, timm) + residual CBAM after layer2, layer3, layer4 (28x28, 14x14, 7x7: the same three depths
as MobileNetV3's cbam_multi), raw images, same split, same training settings (training/MobileNet/train.py defaults),
seeds 42, 7, 2026.

Run from the repo root (Anaconda prompt, env active):
    python training/ResNet50/run_resnet.py

Per seed: train on NOAA (test NOAA test + all esahit), train on esahit (test esahit test + all NOAA),
then both models are also scored on all Coralscapes patches (no training on it).
- Runs go to runs/ResNet50/, full output of each run to logs/resnet/<run>.txt
- Results: results/ResNet50/results.csv (per run), coralscapes.csv
- After every seed: comparison with the final MobileNetV3 on the SAME images (paired bootstrap)
  -> results/ResNet50/vs_mobilenet.csv, plus size/speed -> results/ResNet50/efficiency.csv
- Finished runs are skipped, so the script can be stopped and started again.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

# data, evaluate and models come from training/MobileNet (same recipe), not from the files next to this script
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "MobileNet"))
from data import load_splits, select  # noqa: E402
from evaluate import evaluate_and_log  # noqa: E402
from models import CoralNet  # noqa: E402

SEEDS = [42, 7, 2026]
PLAN = [("noaa", "esahit"), ("esahit", "noaa")]
OUT, LOG, RES = Path("runs/ResNet50"), Path("logs/resnet"), Path("results/ResNet50")
MBV3 = Path("runs/MobileNet_v2")          # final MobileNetV3 + CBAM-multi runs (raw)


def say(msg=""):
    print(msg, flush=True)


def name(tr, s):
    return f"resnet50_cbam_multi_raw_{tr}_s{s}"


def train(tr, cross, s):
    run = name(tr, s)
    if (OUT / run / f"preds_{cross}_all.csv").exists():
        say(f"RUN  {run}: already done, skipped")
        return
    LOG.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    say(f"RUN  {run}: started {time.strftime('%H:%M')}")
    with open(LOG / f"{run}.txt", "w") as f:
        rc = subprocess.run([sys.executable, "-u", "training/MobileNet/train.py", "--backbone", "resnet50",
                             "--attention", "cbam_multi", "--train", tr, "--cross", cross, "--seed", str(s),
                             "--out", str(OUT), "--results-csv", str(RES / "results.csv")],
                            stdout=f, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        say(f"RUN  {run}: FAILED (exit {rc}) - see {LOG / (run + '.txt')}")
        sys.exit(rc)
    r = pd.read_csv(RES / "results.csv")
    r = r[r.run == run].drop_duplicates("test_on", keep="last")
    say(f"RUN  {run}: done in {(time.time() - t0) / 60:.0f} min | "
        + " | ".join(f"{t.test_on}: AUC {t.roc_auc:.3f} F1 {t.f1:.3f}" for t in r.itertuples()))


def coralscapes(tr, s, df_cs, device):
    run_dir = OUT / name(tr, s)
    if (run_dir / "preds_coralscapes_all.csv").exists():
        return
    cfg = json.loads((run_dir / "config.json").read_text())
    cfg["results_csv"] = str(RES / "coralscapes.csv")
    model = CoralNet("resnet50", 2, "cbam_multi", pretrained=False).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
    evaluate_and_log(model, df_cs, "coralscapes_all", cfg, run_dir, device, workers=0)
    say(f"     {name(tr, s)}: Coralscapes scored")


def paired(a_csv, b_csv, n_boot=1000):
    """AUC(ResNet) - AUC(MobileNet) on the same images, with a bootstrap 95% interval."""
    a, b = pd.read_csv(a_csv), pd.read_csv(b_csv)
    j = a.merge(b, on="path", suffixes=("_a", "_b"))
    y, pa, pb = j.label_a.values, j.p_bleached_a.values, j.p_bleached_b.values
    rng, d = np.random.default_rng(0), []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            d.append(roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]))
    return roc_auc_score(y, pa), roc_auc_score(y, pb), np.percentile(d, 2.5), np.percentile(d, 97.5), len(y)


def compare(seeds):
    rows = []
    for tr, cross in PLAN:
        for test in (f"{tr}_test", f"{cross}_all", "coralscapes_all"):
            for s in seeds:
                a = OUT / name(tr, s) / f"preds_{test}.csv"
                b = MBV3 / f"mbv3_cbam_multi_raw_{tr}_s{s}" / f"preds_{test}.csv"
                if a.exists() and b.exists():
                    ra, rb, lo, hi = paired(a, b)[:4]
                    rows.append(dict(train_on=tr, test_on=test, seed=s, auc_resnet=ra, auc_mobilenet=rb,
                                     diff=ra - rb, lo=lo, hi=hi))
    t = pd.DataFrame(rows)
    t.round(4).to_csv(RES / "vs_mobilenet.csv", index=False)
    say("=" * 100)
    say(f"ResNet50 vs MobileNetV3 (both + CBAM at 3 depths, same recipe), seeds {', '.join(map(str, seeds))}")
    say(f"   {'trained on':10s} {'tested on':16s} {'ResNet50 AUC':>13s} {'MobileNet AUC':>14s}   per-seed difference [95% CI]")
    for (tr, te), g in t.groupby(["train_on", "test_on"], sort=False):
        per = " ".join(f"{r.seed}:{r.diff:+.3f}[{r.lo:+.3f},{r.hi:+.3f}]" for r in g.itertuples())
        say(f"   {tr:10s} {te:16s} {g.auc_resnet.mean():13.3f} {g.auc_mobilenet.mean():14.3f}   {per}")
    say("   Read: a difference is real for a seed only if its interval does not include 0.")
    say("=" * 100)


def efficiency():
    """Parameters actually used and CPU time per image (batch 1), both models measured here, same machine."""
    torch.set_num_threads(max(1, torch.get_num_threads()))
    rows, x = [], torch.randn(1, 3, 224, 224)
    for bb, label in (("mobilenetv3_large_100", "MobileNetV3 + CBAM"), ("resnet50", "ResNet50 + CBAM")):
        m = CoralNet(bb, 2, "cbam_multi", pretrained=False).eval()
        unused = sum(p.numel() for p in getattr(m.backbone, "conv_head", torch.nn.Identity()).parameters())
        params = sum(p.numel() for p in m.parameters()) - unused     # MobileNet's conv_head is never called
        with torch.no_grad():
            for _ in range(10):
                m(x)
            t = time.perf_counter()
            for _ in range(50):
                m(x)
        rows.append(dict(model=label, params_M=round(params / 1e6, 2), size_MB=round(params * 4 / 2 ** 20, 1),
                         cpu_ms=round((time.perf_counter() - t) / 50 * 1000, 1)))
    pd.DataFrame(rows).to_csv(RES / "efficiency.csv", index=False)
    say(pd.DataFrame(rows).to_string(index=False))


def main():
    say(f"ResNet50 baseline started {time.strftime('%Y-%m-%d %H:%M')} | python {sys.executable}")
    RES.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df_cs = select(load_splits("splits/coralscapes.csv"), ["coralscapes"], "all")
    done = []
    for s in SEEDS:
        say(f"\n##### SEED {s} #####")
        for tr, cross in PLAN:
            train(tr, cross, s)
            coralscapes(tr, s, df_cs, device)
        done.append(s)
        compare(done)
    say("\nSize and speed (CPU, one image):")
    efficiency()
    say(f"\nFINISHED {time.strftime('%Y-%m-%d %H:%M')} -> results/ResNet50/")


if __name__ == "__main__":
    main()
