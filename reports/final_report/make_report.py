"""Builds the final report: every figure in figures/ and every table, filled into report_template.html -> final_report.html.

Only reads saved predictions / checkpoints (no training). Run from the repo root with the 'coral' env:
    python reports/final_report/make_report.py            (add --skip-heatmaps to reuse existing heatmap figures)
The .html files (template and output) are kept locally, not on GitHub; without the template this script cannot run.
Then print final_report.html to PDF (any browser: Print -> Save as PDF, no headers/footers).

Model shown everywhere (except the ResNet50 baseline section) = the final model: MobileNetV3-Large + CBAM at 3 depths, raw images, seeds 42 / 7 / 2026.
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
from matplotlib.patches import FancyBboxPatch
from PIL import Image
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             roc_auc_score, roc_curve)

ROOT = Path(".").resolve()
for p in ("training/MobileNet", "xai", "."):
    sys.path.insert(0, str(ROOT / p))
from data import load_splits, select  # noqa: E402

HERE = Path("reports/final_report")
FIG = HERE / "figures"
FIG.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 7, 2026]
V1, V2, V3, V4 = (Path("runs") / f"MobileNet{s}" for s in ("", "_v2", "_v3", "_v4"))
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
                     "savefig.bbox": "tight", "legend.frameon": False, "axes.edgecolor": "black"})
NAME = {"noaa": "NOAA", "esahit": "esahit", "coralscapes": "Coralscapes"}


# ------------------------------------------------------------------ helpers
def run(att, variant, train, seed):
    root = {("none", "noaa"): V1}.get((att, train), V3 if variant == "wbclahe" else (V4 if "+" in train else V2))
    return root / f"mbv3_{att}_{variant}_{train}_s{seed}"


def preds(r, test):
    p = pd.read_csv(r / f"preds_{test}.csv")
    p["rel_path"] = p.path.str.replace("\\", "/", regex=False).str.replace("data/raw/", "", regex=False)
    return p


def metrics(y, p):
    yh = (p >= .5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    return dict(acc=(tp + tn) / len(y), bal=balanced_accuracy_score(y, yh), prec=tp / max(tp + fp, 1),
                rec=tp / max(tp + fn, 1), spec=tn / max(tn + fp, 1), f1=f1_score(y, yh), auc=roc_auc_score(y, p),
                prauc=average_precision_score(y, p))


def seeds_metrics(att, variant, train, test):
    return pd.DataFrame([metrics(*(lambda d: (d.label.values, d.p_bleached.values))(preds(run(att, variant, train, s), test)))
                         for s in SEEDS])


def fmt(m, k, sd=True):
    return f"{m[k].mean():.3f}" + (f" ± {m[k].std():.3f}" if sd else "")


def html_table(header, rows):
    h = "".join(f"<th>{c}</th>" for c in header)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><tr>{h}</tr>{b}</table>"


def cm_panel(ax, cms, title, xlabel=True, ylabel=True):
    cm = sum(cms)
    pct = cm / cm.sum(1, keepdims=True)
    ax.imshow(pct, cmap="Greys", vmin=0, vmax=1.15)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{pct[i, j]:.0%}\n({cm[i, j] / len(cms):,.0f})", ha="center", va="center", fontsize=10,
                    color="white" if pct[i, j] > 0.6 else "black")
    ax.set_xticks([0, 1], ["healthy", "bleached"])
    ax.set_yticks([0, 1], ["healthy", "bleached"])
    ax.set_title(title, fontsize=10)
    if xlabel:
        ax.set_xlabel("predicted")
    if ylabel:
        ax.set_ylabel("true")
    for s in ax.spines.values():
        s.set_visible(True)


def cms_of(att, variant, train, test):
    return [confusion_matrix(d.label, d.pred, labels=[0, 1]) for d in (preds(run(att, variant, train, s), test) for s in SEEDS)]


# ------------------------------------------------------------------ 1. datasets
def fig_datasets():
    team = load_splits("shared/splits_share.csv")
    cs = load_splits("splits/coralscapes.csv")
    rng = np.random.default_rng(3)
    fig, ax = plt.subplots(3, 8, figsize=(14, 6.2))
    for r, (ds, df) in enumerate([("noaa", team), ("esahit", team), ("coralscapes", cs)]):
        d = select(df, [ds], "all")
        k = 0
        for lab in (0, 1):
            for i in rng.choice(np.where(d.label == lab)[0], 4, replace=False):
                im = Image.open(d.path[i]).convert("RGB").resize((224, 224))
                ax[r, k].imshow(im)
                ax[r, k].set_xticks([])
                ax[r, k].set_yticks([])
                ax[r, k].set_title("healthy" if lab == 0 else "bleached", fontsize=9)
                k += 1
        ax[r, 0].set_ylabel(NAME[ds], fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "fig01_dataset_examples.png")
    plt.close(fig)


def tables_datasets():
    team = pd.read_csv("shared/splits_share.csv")
    cs = pd.read_csv("splits/coralscapes.csv")
    allc = pd.read_csv("splits/coralscapes_all_patches.csv")
    rows = []
    for ds, d in (("noaa", team[team.dataset == "noaa"]), ("esahit", team[(team.dataset == "esahit") & (team.label < 2)]),
                  ("coralscapes", cs)):
        r = [NAME[ds]]
        for sp in ("train", "val", "test"):
            g = d[d.split == sp]
            r.append(f"{(g.label == 0).sum():,} / {(g.label == 1).sum():,}")
        r.append(f"{len(d):,}")
        r.append(f"{(d.label == 1).mean():.0%}")
        rows.append(r)
    split = html_table(["Dataset", "Train (healthy / bleached)", "Validation", "Test", "Total", "Bleached share"], rows)
    used = allc[allc.rel_path.isin(cs.rel_path)]
    facts = dict(n_dead=int((team.label == 2).sum()), n_eilat=int((team.subset == "eilat").sum()),
                 cs_photos=used.image.nunique(), cs_candidates=len(allc), cs_total=len(cs))
    return split, facts


# ------------------------------------------------------------------ 2. preprocessing
def table_preproc():
    rows = []
    for train, test, label in [("noaa", "noaa_test", "NOAA → NOAA"), ("esahit", "esahit_test", "esahit → esahit"),
                               ("noaa", "esahit_all", "NOAA → esahit"), ("esahit", "noaa_all", "esahit → NOAA")]:
        a = seeds_metrics("cbam_multi", "raw", train, test)
        b = seeds_metrics("cbam_multi", "wbclahe", train, test)
        rows.append([label, fmt(a, "auc"), fmt(b, "auc"), f"{b.auc.mean() - a.auc.mean():+.3f}"])
    return html_table(["Train → test", "Raw images (AUC)", "Preprocessed (AUC)", "Change"], rows)


# ------------------------------------------------------------------ 3. model diagram
def fig_model():
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    ax.set_xlim(0, 9.5)
    ax.set_ylim(0, 5.4)
    ax.axis("off")
    rows = [[("Input photo\n224 × 224 × 3", 0), ("MobileNetV3\nblocks 0-2\n→ 28×28×40", 0), ("CBAM 1", 1),
             ("blocks 3-4\n→ 14×14×112", 0), ("CBAM 2", 1), ("block 5\n→ 7×7×160", 0)],
            [("CBAM 3", 1), ("block 6\n→ 7×7×960", 0), ("Average pool\n→ 960 values", 0),
             ("BatchNorm\nDropout 0.3\nLinear", 0), ("Output:\nhealthy or\nbleached", 0)]]
    w, h, gap = 1.3, 1.0, 0.27
    for r, row in enumerate(rows):
        y = 4.1 - r * 1.75
        for i, (t, att) in enumerate(row):
            x = 0.1 + i * (w + gap)
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc="#d9d9d9" if att else "white",
                                        ec="black", lw=1.3, hatch="//" if att else None))
            ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=10.5, fontweight="bold" if att else None,
                    bbox=dict(fc="white", ec="none", pad=1.5) if att else None)
            if i < len(row) - 1:
                ax.annotate("", (x + w + gap, y + h / 2), (x + w, y + h / 2), arrowprops=dict(arrowstyle="->", lw=1.3))
    # wrap arrow from end of row 1 to start of row 2
    x_end = 0.1 + 5 * (w + gap) + w / 2
    ax.annotate("", (0.1 + w / 2, 2.35 + h), (x_end, 4.1), arrowprops=dict(arrowstyle="->", lw=1.3,
                connectionstyle="angle,angleA=-90,angleB=180,rad=0"))
    ax.text(0.1, 1.55, "Each CBAM block (grey, added 3 times):", fontsize=11, fontweight="bold")
    ax.text(0.1, 1.2, "1. Channel attention: which feature maps matter\n"
                      "2. Spatial attention: where in the image to look\n"
                      "3. Safe mixing: output = x + γ · (CBAM(x) − x). γ is learned and starts at 0, so the block\n"
                      "    starts as 'do nothing' and the model learns how much attention to use.",
            fontsize=10.5, va="top", linespacing=1.5)
    fig.savefig(FIG / "fig03_model.png")
    plt.close(fig)


def fig_training():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
    for ax, tr in zip(axes, ["noaa", "esahit"]):
        for s, ls in zip(SEEDS, ["-", "--", ":"]):
            h = pd.read_csv(run("cbam_multi", "raw", tr, s) / "history.csv")
            ax.plot(h.epoch + 1, h.val_f1_macro, color="black", ls=ls, lw=1.4, label=f"seed {s}")
        ax.set_title(f"Trained on {NAME[tr]}", fontsize=10)
        ax.set_xlabel("epoch")
        ax.set_ylabel("validation F1")
        ax.grid(alpha=.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig04_training.png")
    plt.close(fig)


# ------------------------------------------------------------------ 4. main results (one dataset)
SINGLE = [("noaa", "noaa_test", "NOAA → NOAA test"), ("esahit", "esahit_test", "esahit → esahit test"),
          ("noaa", "esahit_all", "NOAA → all esahit"), ("esahit", "noaa_all", "esahit → all NOAA")]


def table_single():
    rows = []
    for tr, te, lab in SINGLE:
        m = seeds_metrics("cbam_multi", "raw", tr, te)
        n = len(preds(run("cbam_multi", "raw", tr, 42), te))
        rows.append([lab, f"{n:,}"] + [fmt(m, k, sd=k in ("f1", "auc")) for k in ("acc", "bal", "prec", "rec", "spec", "f1", "auc", "prauc")])
    t = html_table(["Train → test", "Images", "Accuracy", "Bal. acc.", "Precision", "Recall", "Specificity", "F1",
                    "ROC-AUC", "PR-AUC"], rows)
    att = []
    for tr, te, lab in SINGLE:
        a, b = seeds_metrics("cbam_multi", "raw", tr, te), seeds_metrics("none", "raw", tr, te)
        att.append([lab, fmt(b, "auc"), fmt(a, "auc"), f"{a.auc.mean() - b.auc.mean():+.3f}"])
    t_att = html_table(["Train → test", "Without attention", "With CBAM (final)", "Change"], att)
    return t, t_att


def fig_single():
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.6))
    for c, (tr, te, lab) in enumerate(SINGLE):
        cm_panel(axes[0, c], cms_of("cbam_multi", "raw", tr, te), lab, ylabel=c == 0)
        ax = axes[1, c]
        for s, ls in zip(SEEDS, ["-", "--", ":"]):
            d = preds(run("cbam_multi", "raw", tr, s), te)
            x, y, _ = roc_curve(d.label, d.p_bleached)
            ax.plot(x, y, color="black", ls=ls, lw=1.3, label=f"seed {s}: AUC {roc_auc_score(d.label, d.p_bleached):.3f}")
        ax.plot([0, 1], [0, 1], color="grey", lw=.8, ls=":")
        ax.set_xlabel("false alarm rate (1 − specificity)")
        ax.set_ylabel("recall" if c == 0 else "")
        ax.set_aspect("equal")
        ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig05_results_single.png")
    plt.close(fig)


# ------------------------------------------------------------------ 5. Coralscapes as a new test set
def coralscapes():
    rows = []
    for tr in ("noaa", "esahit"):
        m = seeds_metrics("cbam_multi", "raw", tr, "coralscapes_all")
        rows.append([f"{NAME[tr]} only", fmt(m, "acc", False), fmt(m, "rec", False), fmt(m, "spec", False), fmt(m, "f1"),
                     fmt(m, "auc")])
    t = html_table(["Trained on", "Accuracy", "Recall", "Specificity", "F1", "ROC-AUC"], rows)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
    for ax, tr in zip(axes[:2], ("noaa", "esahit")):
        cm_panel(ax, cms_of("cbam_multi", "raw", tr, "coralscapes_all"), f"Trained on {NAME[tr]} only", ylabel=tr == "noaa")
    ax = axes[2]
    for tr, col in (("noaa", "black"), ("esahit", "grey")):
        for s, ls in zip(SEEDS, ["-", "--", ":"]):
            d = preds(run("cbam_multi", "raw", tr, s), "coralscapes_all")
            x, y, _ = roc_curve(d.label, d.p_bleached)
            ax.plot(x, y, color=col, ls=ls, lw=1.2, label=f"{NAME[tr]} only" if s == 42 else None)
    ax.plot([0, 1], [0, 1], color="grey", lw=.8, ls=":")
    ax.set_xlabel("false alarm rate")
    ax.set_ylabel("recall")
    ax.set_title("ROC (3 seeds each)", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig06_coralscapes.png")
    plt.close(fig)
    chk = pd.read_csv("results/coralscapes/brightness_only_auc.csv").set_index("dataset").auc_brightness_only
    mat = pd.read_csv("results/MobileNet_v4/loo_matched.csv")
    return t, chk, mat


# ------------------------------------------------------------------ 6. train on two, test on the third
LOO = [("noaa+esahit", "coralscapes_all", "noaa", "Coralscapes"), ("esahit+coralscapes", "noaa_all", "esahit", "NOAA"),
       ("noaa+coralscapes", "esahit_all", "noaa", "esahit")]


def loo():
    rows, dots = [], []
    for two, te, single, unseen in LOO:
        a = seeds_metrics("cbam_multi", "raw", two, te)
        b = seeds_metrics("cbam_multi", "raw", single, te)
        n = len(preds(run("cbam_multi", "raw", two, 42), te))
        rows.append([unseen, f"{n:,}", f"{NAME[single]}", fmt(b, "auc"), " + ".join(NAME[x] for x in two.split("+")),
                     fmt(a, "auc"), f"{a.auc.mean() - b.auc.mean():+.3f}", fmt(a, "f1"), fmt(a, "rec", False), fmt(a, "spec", False)])
        dots.append((unseen, b.auc.values, a.auc.values, NAME[single], " + ".join(NAME[x] for x in two.split("+"))))
    t = html_table(["Unseen dataset", "Images", "Trained on 1", "AUC", "Trained on 2", "AUC", "Change", "F1 (2)",
                    "Recall (2)", "Specificity (2)"], rows)
    ins = pd.read_csv("results/MobileNet_v4/loo_in_dataset.csv")
    g = ins.groupby(["trained_on", "tested_on"]).auc.agg(["mean", "std"]).reset_index()
    t_in = html_table(["Trained on", "Tested on", "ROC-AUC"],
                      [[" + ".join(NAME[x] for x in r.trained_on.split("+")), NAME[r.tested_on.split()[0]] + " test",
                        f"{r['mean']:.3f} ± {r['std']:.3f}"] for _, r in g.iterrows()])
    fig = plt.figure(figsize=(14, 7.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05])
    ax = fig.add_subplot(gs[0, :])
    for i, (unseen, b, a, sname, tname) in enumerate(dots):
        ax.scatter(np.full(3, i - .15), b, color="white", edgecolor="black", s=45, zorder=3, label="trained on 1 dataset" if i == 0 else None)
        ax.scatter(np.full(3, i + .15), a, color="black", s=45, zorder=3, label="trained on 2 datasets" if i == 0 else None)
        ax.hlines(b.mean(), i - .27, i - .03, color="black", lw=1)
        ax.hlines(a.mean(), i + .03, i + .27, color="black", lw=2)
        ax.text(i - .15, b.mean() - .055, sname, ha="center", fontsize=8.5)
        ax.text(i + .15, a.mean() + .035, tname, ha="center", fontsize=8.5)
    ax.set_xticks(range(3), [f"unseen: {d[0]}" for d in dots])
    ax.axhline(.5, color="grey", ls=":", lw=.8)
    ax.set_ylim(.35, 1.0)
    ax.set_ylabel("ROC-AUC on the unseen dataset")
    ax.legend(fontsize=8.5, loc="lower left")
    ax.grid(axis="y", alpha=.3)
    for c, (two, te, single, unseen) in enumerate(LOO):
        cm_panel(fig.add_subplot(gs[1, c]), cms_of("cbam_multi", "raw", two, te),
                 f"{' + '.join(NAME[x] for x in two.split('+'))} → {unseen}", ylabel=c == 0)
    fig.tight_layout()
    fig.savefig(FIG / "fig07_train_on_two.png")
    plt.close(fig)
    return t, t_in


# ------------------------------------------------------------------ 8. ResNet50 baseline (same recipe)
RN = Path("runs/ResNet50")
BASE = [("noaa", "noaa_test", "NOAA → NOAA test", "same"), ("esahit", "esahit_test", "esahit → esahit test", "same"),
        ("noaa", "esahit_all", "NOAA → all esahit", "new"), ("esahit", "noaa_all", "esahit → all NOAA", "new"),
        ("noaa", "coralscapes_all", "NOAA → Coralscapes", "new"), ("esahit", "coralscapes_all", "esahit → Coralscapes", "new")]


def resnet_metrics(tr, te):
    return pd.DataFrame([metrics(*(lambda d: (d.label.values, d.p_bleached.values))(
        preds(RN / f"resnet50_cbam_multi_raw_{tr}_s{s}", te))) for s in SEEDS])


def resnet():
    vs = pd.read_csv("results/ResNet50/vs_mobilenet.csv")
    rows, dots = [], []
    for tr, te, lab, kind in BASE:
        r, m = resnet_metrics(tr, te), seeds_metrics("cbam_multi", "raw", tr, te)
        v = vs[(vs.train_on == tr) & (vs.test_on == te)]
        up, down = int((v.lo > 0).sum()), int((v.hi < 0).sum())
        verdict = f"ResNet50 better ({up}/3)" if up >= 2 else (f"MobileNetV3 better ({down}/3)" if down >= 2 else "no clear difference")
        rows.append([lab, "same dataset" if kind == "same" else "new dataset", fmt(m, "auc"), fmt(r, "auc"),
                     f"{r.auc.mean() - m.auc.mean():+.3f}", verdict, f"{m.f1.mean():.3f}", f"{r.f1.mean():.3f}"])
        dots.append((lab, m.auc.values, r.auc.values))
    t = html_table(["Train → test", "Type", "MobileNetV3 AUC", "ResNet50 AUC", "Difference", "Paired test (seeds)",
                    "F1 MobileNetV3", "F1 ResNet50"], rows)
    eff = pd.read_csv("results/ResNet50/efficiency.csv")
    t_eff = html_table(["Model (both with CBAM at 3 depths)", "Parameters", "Size", "CPU time per image"],
                       [[e.model, f"{e.params_M:.2f} million", f"{e.size_MB:.0f} MB", f"{e.cpu_ms:.0f} ms"] for e in eff.itertuples()])
    mt = pd.read_csv("results/ResNet50/matched.csv").groupby(["train_on", "test_on", "model"]).matched_auc.mean()
    fig, ax = plt.subplots(figsize=(13, 3.8))
    for i, (lab, m, r) in enumerate(dots):
        ax.scatter(np.full(3, i - .14), m, color="white", edgecolor="black", s=40, zorder=3, label="MobileNetV3 + CBAM" if i == 0 else None)
        ax.scatter(np.full(3, i + .14), r, color="black", marker="s", s=36, zorder=3, label="ResNet50 + CBAM" if i == 0 else None)
        ax.hlines(m.mean(), i - .26, i - .02, color="black", lw=1)
        ax.hlines(r.mean(), i + .02, i + .26, color="black", lw=2)
    ax.axvline(1.5, color="grey", lw=.8)
    ax.text(.5, 1.01, "same dataset", ha="center", fontsize=9)
    ax.text(3.5, 1.01, "new dataset (never seen in training)", ha="center", fontsize=9)
    ax.set_xticks(range(len(dots)), [d[0] for d in dots], fontsize=8.5)
    ax.axhline(.5, color="grey", ls=":", lw=.8)
    ax.set_ylim(.45, 1.04)
    ax.set_ylabel("ROC-AUC")
    ax.legend(fontsize=8.5, loc="lower left")
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig_resnet_baseline.png")
    plt.close(fig)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4))
    for ax, (tr, te, lab, _) in zip(axes, BASE[2:]):
        cms = [confusion_matrix(d.label, (d.p_bleached >= .5).astype(int), labels=[0, 1]) for d in
               (preds(RN / f"resnet50_cbam_multi_raw_{tr}_s{s}", te) for s in SEEDS)]
        cm_panel(ax, cms, lab, ylabel=ax is axes[0])
    fig.tight_layout()
    fig.savefig(FIG / "fig_resnet_confusion.png")
    plt.close(fig)
    eff = eff.set_index("model")
    facts = dict(RN_PARAMS=f"{eff.loc['ResNet50 + CBAM', 'params_M']:.1f}", RN_MS=f"{eff.loc['ResNet50 + CBAM', 'cpu_ms']:.0f}",
                 MB_MS=f"{eff.loc['MobileNetV3 + CBAM', 'cpu_ms']:.0f}",
                 RN_X=f"{eff.loc['ResNet50 + CBAM', 'params_M'] / eff.loc['MobileNetV3 + CBAM', 'params_M']:.0f}",
                 RN_SLOW=f"{eff.loc['ResNet50 + CBAM', 'cpu_ms'] / eff.loc['MobileNetV3 + CBAM', 'cpu_ms']:.0f}",
                 MT_EN_R=f"{mt[('esahit', 'noaa_all', 'ResNet50')]:.2f}", MT_EN_M=f"{mt[('esahit', 'noaa_all', 'MobileNetV3')]:.2f}",
                 MT_NE_R=f"{mt[('noaa', 'esahit_all', 'ResNet50')]:.2f}", MT_NE_M=f"{mt[('noaa', 'esahit_all', 'MobileNetV3')]:.2f}")
    return t, t_eff, facts


# ------------------------------------------------------------------ 7. XAI
def xai_tables_and_figs():
    out = {}
    for te in ("noaa_test", "esahit_all"):
        d = Path(f"reports/xai/mbv3_cbam_multi_raw_noaa_s42__{te}")
        s = pd.read_csv(d / "sanity.csv").pivot_table(index="method", columns="level", values="spearman")
        f = pd.read_csv(d / "faithfulness_summary.csv").set_index("method")
        out[te] = (s, f)
    names = {"gradcam": "Grad-CAM", "gradcam++": "Grad-CAM++", "scorecam": "Score-CAM"}
    rows = []
    for m in ("gradcam", "gradcam++", "scorecam"):   # worst case over the 3 scramble levels (last layer, +1, +2 stages)
        worst = {te: out[te][0].loc[m].abs().max() for te in out}
        r = [names[m]] + [f"{out[te][0].loc[m]['head']:.2f}" for te in ("noaa_test", "esahit_all")]
        r += [f"{max(worst.values()):.2f}", "passes" if max(worst.values()) < .3 else "fails"]
        rows.append(r)
    t_sanity = html_table(["Method", "Similarity after scrambling the last layer: NOAA", "esahit",
                           "Highest similarity at any scramble level", "Verdict (want ≈ 0)"], rows)
    rows = []
    for te, lab in (("noaa_test", "NOAA test"), ("esahit_all", "esahit")):
        f = out[te][1]
        rows.append([lab, f"{f.loc['gradcam', 'beats_random_deletion_%']:.0f}%", f"{f.loc['gradcam', 'beats_random_insertion_%']:.0f}%"])
    t_faith = html_table(["Images", "Heatmap beats a random heatmap: removing pixels", "adding pixels"], rows)

    # brightness shortcut from the saved predictions of all 3 seeds (NOAA test)
    st = pd.read_csv("results/MobileNet_v3/image_stats.csv")
    st = st[(st.variant == "raw") & (st.dataset == "noaa")][["rel_path", "brightness"]]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    sc = []
    for s in SEEDS:
        d = preds(run("cbam_multi", "raw", "noaa", s), "noaa_test").merge(st, on="rel_path")
        d["q"] = pd.qcut(d.brightness, 5, labels=False)
        sc.append(d.groupby(["label", "q"]).p_bleached.mean().unstack())
    sc = sum(sc) / 3
    for lab, mk, nm in ((0, "o", "truly healthy"), (1, "s", "truly bleached")):
        ax.plot(range(5), sc.loc[lab], color="black", marker=mk, mfc="white" if lab == 0 else "black", lw=1.6, label=nm)
        for i, v in enumerate(sc.loc[lab]):
            ax.text(i, v + .04, f"{v:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(5), ["darkest 20%", "darker", "middle", "brighter", "brightest 20%"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("average 'bleached' score")
    ax.set_xlabel("NOAA test patches grouped by brightness")
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig10_brightness_shortcut.png")
    plt.close(fig)
    return t_sanity, t_faith, sc


def fig_heatmaps():
    import torch
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    import explain as X
    from data import CoralDataset, build_transforms

    class A:
        variant = None
        run = str(run("cbam_multi", "raw", "noaa", 42))

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, layer_name, _, _ = X.load_model(A(), dev)
    cam = GradCAM(model=model, target_layers=[model.get_submodule(layer_name)])

    def examples(df, picks):
        ds = CoralDataset(df, "raw", build_transforms(224, train=False))
        out = []
        for i, title in picks:
            x = ds[i][0]
            with torch.no_grad():
                p = torch.softmax(model(x[None].to(dev)), 1)[0].cpu().numpy()
            c = int(p.argmax())
            h = cam(input_tensor=x[None].to(dev), targets=[ClassifierOutputTarget(c)])[0]
            img = X.denorm(x)
            out.append((img, show_cam_on_image(img, h, use_rgb=True), title, f"model says {'bleached' if c else 'healthy'} ({p[c]:.0%})"))
        return out

    def choose(r, test, rule, k=1, seed=0):
        d = preds(r, test)
        y, p = d.label.values, d.p_bleached.values
        idx = np.where(rule(y, p))[0]
        rng = np.random.default_rng(seed)
        return list(rng.choice(idx, k, replace=False))

    def page(items, fname):
        fig, ax = plt.subplots(len(items), 2, figsize=(7.4, 3.55 * len(items)))
        for r, (img, ov, title, says) in enumerate(items):
            ax[r, 0].imshow(img)
            ax[r, 1].imshow(ov)
            ax[r, 0].set_title(title, fontsize=10.5, loc="left")
            ax[r, 1].set_title(says, fontsize=10.5, loc="left")
            for a in ax[r]:
                a.axis("off")
        fig.tight_layout(h_pad=1.6)
        fig.savefig(FIG / fname, dpi=130)
        plt.close(fig)

    r42 = run("cbam_multi", "raw", "noaa", 42)
    team = load_splits("shared/splits_share.csv")
    noaa = select(team, ["noaa"], "test")
    picks = [(choose(r42, "noaa_test", lambda y, p: (y == 1) & (p > .9))[0], "NOAA, truly BLEACHED - correct"),
             (choose(r42, "noaa_test", lambda y, p: (y == 0) & (p < .1))[0], "NOAA, truly HEALTHY - correct"),
             (choose(r42, "noaa_test", lambda y, p: (y == 0) & (p > .7))[0], "NOAA, truly HEALTHY - false alarm"),
             (choose(r42, "noaa_test", lambda y, p: (y == 1) & (p < .3))[0], "NOAA, truly BLEACHED - missed")]
    page(examples(noaa, picks), "fig08_heatmaps_noaa.png")
    esa = select(team, ["esahit"], "all")
    cs = select(load_splits("splits/coralscapes.csv"), ["coralscapes"], "all")
    items = examples(esa, [(choose(r42, "esahit_all", lambda y, p: (y == 1) & (p > .8), seed=1)[0], "esahit (new data), truly BLEACHED"),
                           (choose(r42, "esahit_all", lambda y, p: (y == 0) & (p < .2), seed=1)[0], "esahit (new data), truly HEALTHY")])
    items += examples(cs, [(choose(r42, "coralscapes_all", lambda y, p: (y == 1) & (p > .9), seed=2)[0], "Coralscapes (new data), truly BLEACHED"),
                           (choose(r42, "coralscapes_all", lambda y, p: (y == 0) & (p < .1), seed=2)[0], "Coralscapes (new data), truly HEALTHY")])
    page(items, "fig09_heatmaps_new_data.png")
    cam.activations_and_grads.release()


# ------------------------------------------------------------------ build
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-heatmaps", action="store_true")
    a = ap.parse_args()
    fig_datasets()
    fig_model()
    fig_training()
    fig_single()
    t = {}
    t["TAB_SPLIT"], facts = tables_datasets()
    t["TAB_PREPROC"] = table_preproc()
    t["TAB_SINGLE"], t["TAB_ATTENTION"] = table_single()
    t["TAB_CORALSCAPES"], chk, mat = coralscapes()
    t["TAB_LOO"], t["TAB_LOO_IN"] = loo()
    t["TAB_RESNET"], t["TAB_RESNET_EFF"], rf = resnet()
    t.update(rf)
    t["TAB_SANITY"], t["TAB_FAITH"], sc = xai_tables_and_figs()
    if not a.skip_heatmaps:
        fig_heatmaps()
    mm = mat.groupby(["unseen", "model"]).matched_auc.mean()
    t.update({k: str(v) for k, v in facts.items()})
    t.update(BRIGHT_CS=f"{chk['coralscapes_all']:.2f}", BRIGHT_NOAA=f"{chk['noaa_test']:.2f}", BRIGHT_ESA=f"{chk['esahit_all']:.2f}",
             MATCH_CS_NOAA=f"{mm[('coralscapes_all', 'noaa')]:.2f}", MATCH_CS_ESA=f"{mm[('coralscapes_all', 'esahit')]:.2f}",
             MATCH_NOAA_ESA=f"{mm[('noaa_all', 'esahit')]:.2f}", MATCH_NOAA_TWO=f"{mm[('noaa_all', 'esahit+coralscapes')]:.2f}",
             SC_H0=f"{sc.loc[0].iloc[0]:.2f}", SC_H4=f"{sc.loc[0].iloc[-1]:.2f}", SC_B0=f"{sc.loc[1].iloc[0]:.2f}",
             SC_B4=f"{sc.loc[1].iloc[-1]:.2f}")
    html = (HERE / "report_template.html").read_text(encoding="utf8")
    for k, v in t.items():
        html = html.replace("{{" + k + "}}", v)
    left = [s.split("}}")[0] for s in html.split("{{")[1:]]
    assert not left, f"unfilled placeholders: {left}"
    (HERE / "final_report.html").write_text(html, encoding="utf8")
    (HERE / "report_numbers.json").write_text(json.dumps({k: v for k, v in t.items() if not k.startswith("TAB")}, indent=1))
    print("wrote", HERE / "final_report.html")


if __name__ == "__main__":
    main()
