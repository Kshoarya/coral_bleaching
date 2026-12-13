"""Review analysis: figures + extra tables from the saved MobileNetV3 runs (no retraining).

Run from the repo root with the 'coral' env:
  python reports/review_2026-12-13/analyze.py            # figures + tables from prediction CSVs
  python reports/review_2026-12-13/analyze.py --gpu      # also AdaBN / tile / leakage / CBAM-activity checks
Outputs: reports/review_2026-12-13/figures/*.png and tables/*.csv
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_curve,
                             roc_auc_score, roc_curve, average_precision_score)

OUT = Path("reports/review_2026-12-13")
FIG, TAB = OUT / "figures", OUT / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)
RUNS = Path("runs/MobileNet")
SEEDS = [42, 7, 2026]

C_CBAM, C_NONE, C_ESA = "#257de0", "#f47230", "#00a888"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "figure.dpi": 150,
                     "savefig.bbox": "tight", "legend.frameon": False})

CONFIGS = [  # key, run prefix, test file, label, color
    ("cbam_noaa_in", "mbv3_cbam_raw_noaa", "noaa_test", "CBAM: NOAA -> NOAA test", C_CBAM),
    ("none_noaa_in", "mbv3_none_raw_noaa", "noaa_test", "No attention: NOAA -> NOAA test", C_NONE),
    ("cbam_noaa_x", "mbv3_cbam_raw_noaa", "esahit_all", "CBAM: NOAA -> esahit (unseen)", C_CBAM),
    ("none_noaa_x", "mbv3_none_raw_noaa", "esahit_all", "No attention: NOAA -> esahit (unseen)", C_NONE),
    ("cbam_esa_in", "mbv3_cbam_raw_esahit", "esahit_test", "CBAM: esahit -> esahit test", C_ESA),
    ("cbam_esa_x", "mbv3_cbam_raw_esahit", "noaa_all", "CBAM: esahit -> NOAA (unseen)", C_ESA),
]


def preds(prefix, test, seed):
    return pd.read_csv(RUNS / f"{prefix}_s{seed}" / f"preds_{test}.csv")


def metrics(y, p, thr=0.5):
    yh = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    return dict(acc=(tp + tn) / len(y), bal_acc=balanced_accuracy_score(y, yh), precision=tp / max(tp + fp, 1),
                recall=tp / max(tp + fn, 1), specificity=tn / max(tn + fp, 1), f1=f1_score(y, yh),
                f1_macro=f1_score(y, yh, average="macro"), auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p))


# ---------------------------------------------------------------- 1. confusion matrices (sum over seeds)
def fig_confusion():
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.4))
    order = ["cbam_noaa_in", "none_noaa_in", "cbam_esa_in", "cbam_noaa_x", "none_noaa_x", "cbam_esa_x"]
    cfg = {c[0]: c for c in CONFIGS}
    for ax, k in zip(axes.ravel(), order):
        _, pre, test, label, _ = cfg[k]
        cm = sum(confusion_matrix(d.label, d.pred, labels=[0, 1]) for d in (preds(pre, test, s) for s in SEEDS))
        pct = cm / cm.sum(1, keepdims=True)
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{pct[i, j]:.0%}\n({cm[i, j] // 3:,} / seed)", ha="center", va="center",
                        color="white" if pct[i, j] > 0.55 else INK, fontsize=9)
        ax.set_xticks([0, 1], ["healthy", "bleached"])
        ax.set_yticks([0, 1], ["healthy", "bleached"])
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.grid(False)
        ax.set_title(label, fontsize=8.5)
    fig.suptitle("Confusion matrices (row %, pooled over seeds 42/7/2026; counts are per-seed averages)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "confusion_matrices.png")
    plt.close(fig)


# ---------------------------------------------------------------- 2. ROC + PR curves
def fig_curves():
    for kind in ("roc", "pr"):
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.7))
        panels = [("NOAA test (in-dataset)", ["cbam_noaa_in", "none_noaa_in"]),
                  ("esahit (unseen, trained on NOAA)", ["cbam_noaa_x", "none_noaa_x"]),
                  ("esahit-trained model", ["cbam_esa_in", "cbam_esa_x"])]
        cfg = {c[0]: c for c in CONFIGS}
        for ax, (title, keys) in zip(axes, panels):
            for k in keys:
                _, pre, test, label, col = cfg[k]
                vals = []
                for i, s in enumerate(SEEDS):
                    d = preds(pre, test, s)
                    if kind == "roc":
                        x, y_, _ = roc_curve(d.label, d.p_bleached)
                        vals.append(roc_auc_score(d.label, d.p_bleached))
                    else:
                        y_, x, _ = precision_recall_curve(d.label, d.p_bleached)
                        vals.append(average_precision_score(d.label, d.p_bleached))
                    ls = "--" if k.endswith("_x") and keys[0].startswith("cbam_esa") else "-"
                    ax.plot(x, y_, color=col, lw=1.6 if i == 0 else 1.0, alpha=1 if i == 0 else 0.45, ls=ls)
                lab = label.split(":")[0] if not k.startswith("cbam_esa") else label.split("-> ")[1]
                ax.plot([], [], color=col, lw=2, ls=ls,
                        label=f"{lab}: {'AUC' if kind == 'roc' else 'AP'} {np.mean(vals):.3f} ± {np.std(vals, ddof=1):.3f}")
            if kind == "roc":
                ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=":")
                ax.set_xlabel("false positive rate (healthy called bleached)")
                ax.set_ylabel("true positive rate (recall)")
            else:
                ax.set_xlabel("recall")
                ax.set_ylabel("precision")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.01)
            ax.set_title(title, fontsize=9)
            ax.legend(fontsize=7.5, loc="lower right" if kind == "roc" else "lower left")
        fig.suptitle(("ROC" if kind == "roc" else "Precision-recall") +
                     " curves - one line per seed (bold = seed 42), mean ± SD in legend", fontsize=10)
        fig.tight_layout()
        fig.savefig(FIG / f"{kind}_curves.png")
        plt.close(fig)


# ---------------------------------------------------------------- 3. metric bars with seed dots
def all_metrics_table():
    rows = []
    for k, pre, test, label, col in CONFIGS:
        for s in SEEDS:
            d = preds(pre, test, s)
            rows.append(dict(key=k, config=label, seed=s, n=len(d), **metrics(d.label.values, d.p_bleached.values)))
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "metrics_per_seed.csv", index=False)
    agg = t.groupby(["key", "config"], sort=False).agg(["mean", "std"]).drop(columns=["seed", "n"], level=0)
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.round(4).to_csv(TAB / "metrics_mean_sd.csv")
    return t


def fig_metric_bars(t):
    ms = ["acc", "bal_acc", "precision", "recall", "specificity", "f1", "auc"]
    names = ["Accuracy", "Balanced\naccuracy", "Precision", "Recall\n(sensitivity)", "Specificity", "F1", "ROC-AUC"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, (title, keys) in zip(axes, [("In-dataset: NOAA test (2,094 patches)", ["cbam_noaa_in", "none_noaa_in"]),
                                        ("Cross-dataset: all esahit (1,080 photos)", ["cbam_noaa_x", "none_noaa_x"])]):
        w = 0.38
        for j, k in enumerate(keys):
            g = t[t.key == k]
            col = C_CBAM if "cbam" in k else C_NONE
            xs = np.arange(len(ms)) + (j - 0.5) * w
            ax.bar(xs, g[ms].mean().values, w - 0.04, color=col, alpha=0.85,
                   label="MobileNetV3 + CBAM" if "cbam" in k else "MobileNetV3, no attention")
            for i, m in enumerate(ms):
                ax.scatter(np.full(3, xs[i]), g[m], s=9, color=INK, zorder=3, linewidths=0)
        ax.axhline(0.5, color=INK2, lw=0.8, ls=":")
        ax.set_xticks(range(len(ms)), names, fontsize=7.5)
        ax.set_ylim(0, 1)
        ax.set_title(title, fontsize=9)
    axes[0].legend(fontsize=8, loc="lower left")
    axes[0].set_ylabel("score (bar = mean, dots = seeds)")
    fig.tight_layout()
    fig.savefig(FIG / "metric_bars.png")
    plt.close(fig)


# ---------------------------------------------------------------- 4. training curves
def fig_history():
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    for ax, (title, items) in zip(axes, [
            ("NOAA: validation macro-F1", [("mbv3_cbam_raw_noaa", C_CBAM, "CBAM"), ("mbv3_none_raw_noaa", C_NONE, "no attention")]),
            ("NOAA: training loss", [("mbv3_cbam_raw_noaa", C_CBAM, "CBAM"), ("mbv3_none_raw_noaa", C_NONE, "no attention")]),
            ("esahit: validation macro-F1", [("mbv3_cbam_raw_esahit", C_ESA, "CBAM")])]):
        col = "train_loss" if "loss" in title else "val_f1_macro"
        for pre, c, lab in items:
            for i, s in enumerate(SEEDS):
                h = pd.read_csv(RUNS / f"{pre}_s{s}" / "history.csv")
                ax.plot(h.epoch, h[col], color=c, lw=1.4, alpha=[1, .6, .4][i], label=lab if i == 0 else None)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("epoch")
        ax.legend(fontsize=7.5)
    fig.suptitle("Training curves, 3 seeds each (early stopping, patience 7)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "training_curves.png")
    plt.close(fig)


# ---------------------------------------------------------------- 5. calibration + score distributions
def fig_calibration_and_scores():
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for k, pre, test, label, col in CONFIGS[:4]:
        d = pd.concat([preds(pre, test, s) for s in SEEDS])
        conf = np.where(d.pred == 1, d.p_bleached, 1 - d.p_bleached)
        corr = (d.pred == d.label).values
        bins = np.linspace(0.5, 1, 6)
        idx = np.clip(np.digitize(conf, bins) - 1, 0, 4)
        xs = [conf[idx == b].mean() for b in range(5) if (idx == b).sum() > 20]
        ys = [corr[idx == b].mean() for b in range(5) if (idx == b).sum() > 20]
        ax = axes[0]
        ax.plot(xs, ys, marker="o", ms=4, color=col, ls="-" if k.endswith("in") else "--",
                label=label.replace("No attention", "None").replace(" (unseen)", ""))
    axes[0].plot([0.5, 1], [0.5, 1], color=INK2, lw=0.8, ls=":")
    axes[0].set_xlabel("model confidence")
    axes[0].set_ylabel("actual accuracy")
    axes[0].set_title("Reliability (diagonal = perfectly calibrated)", fontsize=9)
    axes[0].legend(fontsize=6.5)
    for ax, (k, pre, test, label, col) in zip(axes[1:], [CONFIGS[0], CONFIGS[2]]):
        d = pd.concat([preds(pre, test, s) for s in SEEDS])
        b = np.linspace(0, 1, 26)
        ax.hist(d.p_bleached[d.label == 0], b, color=C_CBAM, alpha=0.6, label="truly healthy")
        ax.hist(d.p_bleached[d.label == 1], b, color=C_NONE, alpha=0.6, label="truly bleached")
        ax.axvline(0.5, color=INK, lw=0.8, ls=":")
        ax.set_xlabel("predicted P(bleached)")
        ax.set_ylabel("images (3 seeds pooled)")
        ax.set_title(("NOAA test" if "noaa_in" in k else "esahit (unseen)") + ": score separation (CBAM)", fontsize=9)
        ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "calibration_scores.png")
    plt.close(fig)


# ---------------------------------------------------------------- 6. paired bootstrap: CBAM - none
def paired_bootstrap(n_boot=2000):
    rows = []
    rng = np.random.default_rng(0)
    for test in ["noaa_test", "esahit_all"]:
        pooled_a, pooled_b = [], []
        for s in SEEDS:
            a = preds("mbv3_cbam_raw_noaa", test, s)
            b = preds("mbv3_none_raw_noaa", test, s)
            j = a.merge(b, on="path", suffixes=("_a", "_b"))
            y, pa, pb = j.label_a.values, j.p_bleached_a.values, j.p_bleached_b.values
            pooled_a.append(pa)
            pooled_b.append(pb)
            dauc, df1 = [], []
            for _ in range(n_boot):
                i = rng.integers(0, len(y), len(y))
                dauc.append(roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]))
                df1.append(f1_score(y[i], pa[i] >= .5) - f1_score(y[i], pb[i] >= .5))
            rows.append(dict(test=test, seed=s, d_auc=roc_auc_score(y, pa) - roc_auc_score(y, pb),
                             d_auc_lo=np.percentile(dauc, 2.5), d_auc_hi=np.percentile(dauc, 97.5),
                             d_f1=f1_score(y, pa >= .5) - f1_score(y, pb >= .5),
                             d_f1_lo=np.percentile(df1, 2.5), d_f1_hi=np.percentile(df1, 97.5)))
        # seed-ensemble (average probabilities of 3 seeds)
        ea, eb = np.mean(pooled_a, 0), np.mean(pooled_b, 0)
        dauc = []
        for _ in range(n_boot):
            i = rng.integers(0, len(y), len(y))
            dauc.append(roc_auc_score(y[i], ea[i]) - roc_auc_score(y[i], eb[i]))
        rows.append(dict(test=test, seed="ensemble", d_auc=roc_auc_score(y, ea) - roc_auc_score(y, eb),
                         d_auc_lo=np.percentile(dauc, 2.5), d_auc_hi=np.percentile(dauc, 97.5),
                         d_f1=f1_score(y, ea >= .5) - f1_score(y, eb >= .5), d_f1_lo=np.nan, d_f1_hi=np.nan,
                         auc_cbam_ens=roc_auc_score(y, ea), auc_none_ens=roc_auc_score(y, eb),
                         f1_cbam_ens=f1_score(y, ea >= .5), f1_none_ens=f1_score(y, eb >= .5)))
    t = pd.DataFrame(rows)
    t.round(4).to_csv(TAB / "cbam_vs_none_bootstrap.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 2.9), sharey=True)
    for ax, test, title in zip(axes, ["noaa_test", "esahit_all"], ["NOAA test", "esahit (unseen)"]):
        g = t[t.test == test].reset_index(drop=True)
        for i, r in g.iterrows():
            ax.errorbar(r.d_auc, i, xerr=[[r.d_auc - r.d_auc_lo], [r.d_auc_hi - r.d_auc]], fmt="o", ms=5,
                        color=C_CBAM if r.d_auc > 0 else C_NONE, capsize=3, lw=1.4)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_yticks(range(len(g)), [f"seed {s}" if s != "ensemble" else "3-seed ensemble" for s in g.seed])
        ax.set_xlabel("ROC-AUC(CBAM) - ROC-AUC(no attention), 95% bootstrap CI")
        ax.set_title(title, fontsize=9)
        ax.invert_yaxis()
    fig.suptitle("Does CBAM help? Right of 0 = CBAM better. CI crossing 0 = no evidence of a difference", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "cbam_vs_none_delta.png")
    plt.close(fig)
    return t


# ---------------------------------------------------------------- 7. subgroup breakdowns
def subgroups():
    rows = []
    for k, pre, test, label, col in CONFIGS:
        for s in SEEDS:
            d = preds(pre, test, s)
            fn = d.path.str.split("/").str[-1]
            if "esahit" in test:
                d["group"] = "esahit-" + fn.str.split("_").str[1].str.upper()
            else:
                d["group"] = "NOAA-" + fn.str.extract(r"^([A-Za-z]+)")[0].str[:3].str.upper()
            for gname, g in d.groupby("group"):
                if g.label.nunique() == 2 and len(g) >= 30:
                    rows.append(dict(config=label, seed=s, group=gname, n=len(g), bleached_pct=g.label.mean(),
                                     auc=roc_auc_score(g.label, g.p_bleached), f1=f1_score(g.label, g.pred)))
    t = pd.DataFrame(rows)
    s = t.groupby(["config", "group"]).agg(n=("n", "first"), bleached_pct=("bleached_pct", "first"),
                                          auc_mean=("auc", "mean"), auc_sd=("auc", "std"), f1_mean=("f1", "mean"))
    s.round(3).to_csv(TAB / "subgroups.csv")

    fig, ax = plt.subplots(figsize=(8, 2.9))
    items = [("CBAM: NOAA -> NOAA test", "NOAA-MAI", "NOAA test: Maui\n(1,939 patches, 45% bleached)"),
             ("CBAM: NOAA -> NOAA test", "NOAA-OAH", "NOAA test: Oahu\n(155 patches, 9% bleached)"),
             ("CBAM: NOAA -> esahit (unseen)", "esahit-BU", "esahit BU subset\n(232 photos)"),
             ("CBAM: NOAA -> esahit (unseen)", "esahit-HBD", "esahit HBD subset\n(848 photos)")]
    for i, (cfgname, grp, lab) in enumerate(items):
        for j, (name, col) in enumerate([("CBAM", C_CBAM), ("No attention", C_NONE)]):
            c = cfgname.replace("CBAM", name)
            g = t[(t.config == c) & (t.group == grp)]
            x = i + (j - 0.5) * 0.36
            ax.bar(x, g.auc.mean(), 0.32, color=col, alpha=0.85, label=name if i == 0 else None)
            ax.scatter(np.full(len(g), x), g.auc, s=9, color=INK, zorder=3, linewidths=0)
            ax.text(x, g.auc.max() + 0.03, f"{g.auc.mean():.2f}", ha="center", fontsize=7.5, color=INK)
    ax.axhline(0.5, color=INK2, lw=0.8, ls=":")
    ax.text(3.75, 0.51, "chance", fontsize=7, color=INK2, ha="right")
    ax.set_xticks(range(4), [i[2] for i in items], fontsize=7.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("ROC-AUC (bar = mean, dots = seeds)")
    ax.legend(fontsize=8, loc="upper right", ncol=2)
    ax.set_title("Breaking the test sets into sources: the 0.95 NOAA score is really a Maui score", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(FIG / "subgroups.png")
    plt.close(fig)
    return s


# ---------------------------------------------------------------- 8. threshold analysis on unseen data
def thresholds():
    rows = []
    for k, pre, test, label, col in CONFIGS:
        if not k.endswith("_x"):
            continue
        for s in SEEDS:
            d = preds(pre, test, s)
            y, p = d.label.values, d.p_bleached.values
            ths = np.linspace(0.05, 0.95, 91)
            ba = [balanced_accuracy_score(y, p >= t) for t in ths]
            rows.append(dict(config=label, seed=s, bal_acc_at_0_5=balanced_accuracy_score(y, p >= .5),
                             best_bal_acc_oracle=max(ba), best_threshold=ths[int(np.argmax(ba))]))
    t = pd.DataFrame(rows)
    t.round(3).to_csv(TAB / "threshold_oracle.csv", index=False)
    return t


# ================================================================ GPU checks
def gpu_checks():
    import copy
    import torch
    from PIL import Image
    sys.path.insert(0, "MobileNet")
    from data import build_transforms, load_splits, select, MEAN, STD
    from models import CoralNet
    dev = "cuda"
    from torchvision import transforms as T
    rs = T.Resize((224, 224))
    _m = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)
    _s = torch.tensor(STD, device=dev).view(1, 3, 1, 1)

    def tf(im):   # uint8 CHW; normalised on the GPU by norm() (same maths as ToTensor+Normalize)
        return torch.from_numpy(np.asarray(rs(im)).copy()).permute(2, 0, 1)

    def norm(x):
        return (x.to(dev).float() / 255 - _m) / _s
    df = load_splits()

    def load(run):
        cfg = json.loads((RUNS / run / "config.json").read_text())
        m = CoralNet(cfg["backbone"], 2, cfg["attention"], pretrained=False)
        m.load_state_dict(torch.load(RUNS / run / "best.pt", map_location="cpu", weights_only=True))
        return m.to(dev).eval()

    cache = {}

    def tensors(d, tiles=1):
        key = (tuple(d.path[:3]), len(d), tiles)
        if key in cache:
            return cache[key]
        out = []
        for p in d.path:
            im = Image.open(p).convert("RGB")
            if tiles == 1:
                out.append(tf(im)[None])
            else:
                W, H = im.size
                crops = [im.crop((int(i * W / tiles), int(j * H / tiles), int((i + 1) * W / tiles),
                                  int((j + 1) * H / tiles))) for i in range(tiles) for j in range(tiles)]
                out.append(torch.stack([tf(c) for c in crops]))
        cache[key] = out
        return out

    @torch.no_grad()
    def predict(m, xs):
        ps = []
        for x in xs:
            ps.append(torch.softmax(m(norm(x)), 1)[:, 1].mean().item())
        return np.array(ps)

    @torch.no_grad()
    def predict_batched(m, xs, bs=128):
        X = torch.cat(xs)
        return np.concatenate([torch.softmax(m(norm(X[i:i + bs])), 1)[:, 1].cpu().numpy()
                               for i in range(0, len(X), bs)])

    @torch.no_grad()
    def adabn(m, xs, bs=64):
        m = copy.deepcopy(m)
        for mod in m.modules():
            if isinstance(mod, (torch.nn.BatchNorm2d, torch.nn.BatchNorm1d)):
                mod.reset_running_stats()
                mod.momentum = None
                mod.train()
        X = torch.cat(xs)
        perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
        for i in range(0, len(X), bs):
            b = X[perm[i:i + bs]]
            if len(b) > 1:
                m(norm(b))
        return m.eval()

    rows = []
    esa = select(df, ["esahit"], "all")
    noaa_te = select(df, ["noaa"], "test")
    xe = tensors(esa)
    xe_t2 = tensors(esa, tiles=2)
    xn = tensors(noaa_te)
    for att in ["cbam", "none"]:
        ens = {}
        for s in SEEDS:
            m = load(f"mbv3_{att}_raw_noaa_s{s}")
            y = esa.label.values
            variants = {"baseline (as reported)": predict_batched(m, xe),
                        "tile test 2x2": predict(m, xe_t2)}
            ma = adabn(m, xe)
            variants["AdaBN (target BN stats)"] = predict_batched(ma, xe)
            variants["AdaBN + tile 2x2"] = predict(ma, xe_t2)
            # make sure AdaBN on NOAA itself didn't break anything: in-domain unchanged
            variants_in = {"NOAA test, baseline": predict_batched(m, xn)}
            for name, p in variants.items():
                ens.setdefault(name, []).append(p)
                rows.append(dict(attention=att, seed=s, test="esahit_all", method=name, auc=roc_auc_score(y, p),
                                 f1=f1_score(y, p >= .5), bal_acc=balanced_accuracy_score(y, p >= .5)))
            pn = variants_in["NOAA test, baseline"]
            rows.append(dict(attention=att, seed=s, test="noaa_test", method="baseline (re-run check)",
                             auc=roc_auc_score(noaa_te.label, pn), f1=f1_score(noaa_te.label, pn >= .5),
                             bal_acc=balanced_accuracy_score(noaa_te.label, pn >= .5)))
            del m, ma
            torch.cuda.empty_cache()
        for name, ps in ens.items():
            p = np.mean(ps, 0)
            rows.append(dict(attention=att, seed="ensemble", test="esahit_all", method=name,
                             auc=roc_auc_score(esa.label, p), f1=f1_score(esa.label, p >= .5),
                             bal_acc=balanced_accuracy_score(esa.label, p >= .5)))
    # reverse direction, AdaBN on NOAA for esahit-trained models
    noaa_all = select(df, ["noaa"], "all")
    xna = tensors(noaa_all)
    for s in SEEDS:
        m = load(f"mbv3_cbam_raw_esahit_s{s}")
        for name, mm in [("baseline (as reported)", m), ("AdaBN (target BN stats)", adabn(m, xna))]:
            p = predict_batched(mm, xna)
            rows.append(dict(attention="cbam (esahit-trained)", seed=s, test="noaa_all", method=name,
                             auc=roc_auc_score(noaa_all.label, p), f1=f1_score(noaa_all.label, p >= .5),
                             bal_acc=balanced_accuracy_score(noaa_all.label, p >= .5)))
    t = pd.DataFrame(rows)
    t.round(4).to_csv(TAB / "domain_adaptation_checks.csv", index=False)
    print(t.groupby(["attention", "test", "method"]).auc.agg(["mean", "std", "count"]).round(3))

    # ---- CBAM activity: is the attention doing anything?
    act = []
    for s in SEEDS:
        m = load(f"mbv3_cbam_raw_noaa_s{s}")
        cas, sas = [], []

        def hook(mod, inp, out):
            x = inp[0]
            cas.append(mod.ca(x).flatten(1).cpu())
            sas.append(mod.sa(x * mod.ca(x)).flatten(1).cpu())
        h = m.attention.register_forward_hook(hook)
        for xs, name in [(xn, "noaa_test"), (xe, "esahit_all")]:
            cas.clear()
            sas.clear()
            predict_batched(m, xs)
            ca, sa = torch.cat(cas), torch.cat(sas)
            act.append(dict(seed=s, data=name,
                            channel_mean=ca.mean().item(),
                            channel_within_image_sd=ca.std(1).mean().item(),
                            channel_across_image_sd=ca.std(0).mean().item(),
                            spatial_mean=sa.mean().item(),
                            spatial_within_image_sd=sa.std(1).mean().item(),
                            spatial_max_over_min=(sa.max(1).values / sa.min(1).values.clamp_min(1e-6)).median().item()))
        h.remove()
    a = pd.DataFrame(act)
    a.round(4).to_csv(TAB / "cbam_activity.csv", index=False)
    print(a.round(3))

    # ---- esahit leakage: nearest train neighbour of each test image (rotation/flip invariant)
    import timm
    fe = timm.create_model("resnet50", pretrained=True, num_classes=0).to(dev).eval()
    e_tr = select(df, ["esahit"], "train", num_classes=3)
    e_te = select(df, ["esahit"], "test", num_classes=3)
    n_tr = select(df, ["noaa"], "train")
    n_te = select(df, ["noaa"], "test")

    @torch.no_grad()
    def emb(d, dihedral=False):
        xs = tensors(d)
        X = torch.cat(xs)
        outs = []
        views = [lambda z: z] if not dihedral else [
            lambda z, k=k, f=f: torch.rot90(z.flip(-1) if f else z, k, (2, 3)) for k in range(4) for f in (0, 1)]
        for v in views:
            e = torch.cat([fe(norm(v(X[i:i + 128]))).cpu() for i in range(0, len(X), 128)])
            outs.append(torch.nn.functional.normalize(e, dim=1))
        return torch.stack(outs)   # views x N x D

    leak = []
    examples = None
    for name, tr, te in [("esahit", e_tr, e_te), ("noaa", n_tr, n_te)]:
        Etr = emb(tr)[0]
        Ete = emb(te, dihedral=True)
        sim = torch.stack([v @ Etr.T for v in Ete]).amax(0)   # N_te x N_tr, best over 8 views
        best, idx = sim.max(1)
        same_label = (tr.label.values[idx.numpy()] == te.label.values)
        for thr in (0.90, 0.95):
            leak.append(dict(dataset=name, threshold=thr, test_n=len(te),
                             frac_with_near_copy_in_train=float((best >= thr).float().mean()),
                             of_which_same_label=float(same_label[(best >= thr).numpy()].mean()) if (best >= thr).any() else np.nan))
        if name == "esahit":
            order = torch.argsort(best, descending=True)[:6].numpy()
            examples = [(te.path.values[i], tr.path.values[idx[i]], float(best[i])) for i in order]
            np.save(TAB / "esahit_nn_sims.npy", best.numpy())
        else:
            np.save(TAB / "noaa_nn_sims.npy", best.numpy())
    l = pd.DataFrame(leak)
    l.round(4).to_csv(TAB / "leakage_check.csv", index=False)
    print(l)
    fig, axes = plt.subplots(2, 6, figsize=(12, 4.9))
    for c, (a_, b_, s_) in enumerate(examples):
        for r, p in enumerate([a_, b_]):
            axes[r, c].imshow(Image.open(p).convert("RGB"))
            axes[r, c].axis("off")
            axes[r, c].set_title(("TEST: " if r == 0 else "TRAIN: ") + Path(p).stem + (f"\nsim {s_:.3f}" if r == 0 else ""),
                                 fontsize=6.5)
    fig.suptitle("esahit: the 6 test images most similar to a training image (rotation/flip-invariant ResNet50 cosine)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "esahit_leak_examples.png")
    plt.close(fig)

    se, sn = np.load(TAB / "esahit_nn_sims.npy"), np.load(TAB / "noaa_nn_sims.npy")
    fig, ax = plt.subplots(figsize=(6, 2.8))
    b = np.linspace(0.5, 1, 41)
    ax.hist(sn, b, color=C_CBAM, alpha=0.6, density=True, label="NOAA test -> NOAA train")
    ax.hist(se, b, color=C_NONE, alpha=0.6, density=True, label="esahit test -> esahit train")
    ax.axvline(0.95, color=INK, lw=0.8, ls=":")
    ax.set_xlabel("similarity to closest training image")
    ax.set_ylabel("density")
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "leak_similarity_hist.png")
    plt.close(fig)


def fig_adaptation():
    f = TAB / "domain_adaptation_checks.csv"
    if not f.exists():
        return
    t = pd.read_csv(f)
    t = t[(t.test == "esahit_all") & (t.seed != "ensemble")]
    methods = ["baseline (as reported)", "AdaBN (target BN stats)", "tile test 2x2", "AdaBN + tile 2x2"]
    names = ["Baseline\n(as reported)", "AdaBN", "Tile test 2x2", "AdaBN + tiles"]
    fig, ax = plt.subplots(figsize=(8, 3))
    for j, (att, col, lab) in enumerate([("cbam", C_CBAM, "CBAM"), ("none", C_NONE, "No attention")]):
        for i, m in enumerate(methods):
            g = t[(t.attention == att) & (t.method == m)]
            x = i + (j - 0.5) * 0.36
            ax.bar(x, g.auc.mean(), 0.32, color=col, alpha=0.85, label=lab if i == 0 else None)
            ax.scatter(np.full(len(g), x), g.auc, s=9, color=INK, zorder=3, linewidths=0)
            ax.text(x, g.auc.max() + 0.02, f"{g.auc.mean():.2f}", ha="center", fontsize=7.5, color=INK)
    ax.axhline(0.5, color=INK2, lw=0.8, ls=":")
    ax.set_xticks(range(4), names, fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("ROC-AUC on all esahit")
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    ax.set_title("NOAA-trained models on unseen esahit: no-retraining fixes (bar = mean, dots = seeds)", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(FIG / "adaptation_checks.png")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true")
    a = ap.parse_args()
    fig_confusion()
    fig_curves()
    t = all_metrics_table()
    fig_metric_bars(t)
    fig_history()
    fig_calibration_and_scores()
    print(paired_bootstrap().round(3).to_string())
    print(subgroups().round(3).to_string())
    print(thresholds().round(3).to_string())
    if a.gpu:
        gpu_checks()
    fig_adaptation()
