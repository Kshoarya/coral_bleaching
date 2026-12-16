"""Metrics, prediction files and the team results table.

Results row (shared format): run, model, attention, variant, train_on, test_on, seed, accuracy, precision,
recall, specificity, f1, roc_auc  (+ extras: balanced_accuracy, pr_auc, ece, f1_ci, auc_ci, n)
Predictions file: path, label, pred, p_bleached

Re-test a saved run on any data:   python training/MobileNet/evaluate.py --run runs/MobileNet/<run> --test esahit --split all
Is model A really better than B?   python training/MobileNet/evaluate.py --mcnemar <preds_A.csv> <preds_B.csv>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)


def ece(probs, y, bins=15):
    conf, pred = probs.max(1), probs.argmax(1)
    edges, e = np.linspace(0, 1, bins + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def compute_metrics(y, probs, n_boot=1000):
    pred, s = probs.argmax(1), probs[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    m = dict(n=len(y), accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
             precision=precision_score(y, pred, zero_division=0), recall=recall_score(y, pred, zero_division=0),
             specificity=tn / max(tn + fp, 1), f1=f1_score(y, pred, zero_division=0), ece=ece(probs, y),
             confusion_matrix=[[int(tn), int(fp)], [int(fn), int(tp)]])
    if len(np.unique(y)) == 2:
        m.update(roc_auc=roc_auc_score(y, s), pr_auc=average_precision_score(y, s))
        rng, f1s, aucs = np.random.default_rng(0), [], []
        for _ in range(n_boot):
            i = rng.integers(0, len(y), len(y))
            if len(np.unique(y[i])) == 2:
                f1s.append(f1_score(y[i], pred[i], zero_division=0))
                aucs.append(roc_auc_score(y[i], s[i]))
        m["f1_ci"] = [round(float(np.percentile(f1s, q)), 4) for q in (2.5, 97.5)]
        m["auc_ci"] = [round(float(np.percentile(aucs, q)), 4) for q in (2.5, 97.5)]
    return {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in m.items()}


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, ys, idx = [], [], []
    for x, y, i in loader:
        with torch.autocast(device_type=device, enabled=device == "cuda"):
            out = model(x.to(device, non_blocking=True))
        probs.append(torch.softmax(out.float(), 1).cpu())
        ys.append(y)
        idx.append(i)
    return torch.cat(probs).numpy(), torch.cat(ys).numpy(), torch.cat(idx).numpy()


def evaluate_and_log(model, df, test_name, cfg, run_dir, device, workers=4):
    from data import make_loader
    loader = make_loader(df, cfg["variant"], cfg["img_size"], False, cfg["bs"], workers,
                         enhanced_dir=cfg["enhanced_dir"])
    probs, y, idx = predict(model, loader, device)
    m = compute_metrics(y, probs)
    preds = pd.DataFrame({"path": df.path.values[idx], "label": y, "pred": probs.argmax(1), "p_bleached": probs[:, 1]})
    preds.to_csv(Path(run_dir) / f"preds_{test_name}.csv", index=False)
    row = dict(run=cfg["run"], model=cfg["backbone"], attention=cfg["attention"], variant=cfg["variant"],
               train_on=cfg["train_on"], test_on=test_name, seed=cfg["seed"],
               **{k: m.get(k) for k in ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc",
                                       "balanced_accuracy", "pr_auc", "ece", "f1_ci", "auc_ci", "n"]})
    res = Path(cfg["results_csv"])
    res.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(res, mode="a", header=not res.exists(), index=False)
    print(f"[{test_name}] acc={m['accuracy']:.4f} f1={m['f1']:.4f} auc={m.get('roc_auc', float('nan')):.4f} "
          f"recall={m['recall']:.4f} n={m['n']}")
    return m


def mcnemar(a_csv, b_csv):
    from scipy.stats import chi2
    j = pd.read_csv(a_csv).merge(pd.read_csv(b_csv), on="path", suffixes=("_a", "_b"))
    ca, cb = j.pred_a == j.label_a, j.pred_b == j.label_b
    n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    stat = 0.0 if n01 + n10 == 0 else (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    p = 1.0 if n01 + n10 == 0 else 1 - chi2.cdf(stat, 1)
    print(f"A right / B wrong = {n01}   A wrong / B right = {n10}   p = {p:.4f}  "
          f"({'real difference' if p < 0.05 else 'no significant difference'})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--test", nargs="*", default=["esahit"])
    ap.add_argument("--split", default="all")
    ap.add_argument("--mcnemar", nargs=2)
    a = ap.parse_args()
    if a.mcnemar:
        return mcnemar(*a.mcnemar)
    from data import load_splits, select
    from models import CoralNet
    cfg = json.loads((Path(a.run) / "config.json").read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CoralNet(cfg["backbone"], 2, cfg["attention"], pretrained=False).to(device)
    model.load_state_dict(torch.load(Path(a.run) / "best.pt", map_location=device, weights_only=True))
    df = select(load_splits(cfg["splits"]), a.test, a.split)
    evaluate_and_log(model, df, f"{'+'.join(a.test)}_{a.split}", cfg, a.run, device)


if __name__ == "__main__":
    main()
