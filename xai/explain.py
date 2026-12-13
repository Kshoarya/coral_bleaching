"""Explainable AI: Grad-CAM, Grad-CAM++ and Score-CAM heatmaps, plus numbers that check them.

Works with BOTH team models:

  # your MobileNetV3 (+CBAM)
  python xai/explain.py --run runs/MobileNet/mbv3_cbam_raw_noaa_s42 --test esahit --split all

  # Role B's ResNet50: point to their model code, weights and the layer to explain
  python xai/explain.py --model-code training/models.py --weights path/to/best.pt --layer attention \
                        --name resnet50_cbam --test noaa --split test

Outputs in reports/xai/<name>__<test>_<split>/
  grid_<method>.png    original | heatmap, for correct AND wrong predictions of each class
  attention.png        CBAM's own spatial attention map (if the model has CBAM)
  xai_metrics.csv      per image: deletion AUC (lower = heatmap points at what matters),
                       insertion AUC (higher = better), energy_in_mask / pointing_hit (only with --masks)
  sanity.csv           similarity between heatmaps of the real model and a model whose head is randomised.
                       Should be LOW; if high, the heatmap shows edges, not the model's reasoning.
"""
import argparse
import copy
import importlib.util
import json
import operator
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
import torch
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, ScoreCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "MobileNet"))
from data import CLASS_NAMES, MEAN, STD, CoralDataset, build_transforms, load_splits, select  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

METHODS = {"gradcam": GradCAM, "gradcam++": GradCAMPlusPlus, "scorecam": ScoreCAM}


def load_model(a, device):
    """Returns (model, target_layer, name, variant)."""
    if a.run:   # your MobileNetV3 run
        from models import CoralNet
        cfg = json.loads((Path(a.run) / "config.json").read_text())
        model = CoralNet(cfg["backbone"], 2, cfg["attention"], pretrained=False)
        model.load_state_dict(torch.load(Path(a.run) / "best.pt", map_location="cpu", weights_only=True))
        return model.to(device).eval(), model.feature_layer, cfg["run"], a.variant or cfg["variant"]
    # Role B's model: their file must define load_model(path) -> torch.nn.Module
    spec = importlib.util.spec_from_file_location("roleb_models", a.model_code)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(a.model_code).resolve().parent))
    spec.loader.exec_module(mod)
    model = mod.load_model(a.weights).to(device).eval()
    layer = operator.attrgetter(a.layer)(model)   # e.g. "attention" or "backbone.layer4"
    return model, layer, a.name or Path(a.weights).parent.name, a.variant or "raw"


def denorm(x):
    return np.clip(x.permute(1, 2, 0).numpy() * np.array(STD) + np.array(MEAN), 0, 1).astype(np.float32)


@torch.no_grad()
def deletion_insertion(model, x, cam, cls, device, steps=20):
    blurred = torch.from_numpy(cv2.GaussianBlur(x.permute(1, 2, 0).numpy(), (0, 0), 10)).permute(2, 0, 1)
    order = np.argsort(-cam.ravel())
    dele, ins = [], []
    for k in np.linspace(0, order.size, steps + 1).astype(int):
        mask = np.zeros(order.size, np.float32)
        mask[order[:k]] = 1
        m = torch.from_numpy(mask.reshape(cam.shape))[None]
        batch = torch.stack([x * (1 - m) + blurred * m, blurred * (1 - m) + x * m]).to(device)
        p = torch.softmax(model(batch), 1)[:, cls].cpu().numpy()
        dele.append(p[0])
        ins.append(p[1])
    return float(np.trapezoid(dele, dx=1 / steps)), float(np.trapezoid(ins, dx=1 / steps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="a runs/MobileNet/<run> folder (your MobileNetV3)")
    ap.add_argument("--model-code", help="Role B: path to their models.py with load_model(path)")
    ap.add_argument("--weights", help="Role B: path to their best.pt")
    ap.add_argument("--layer", default="attention", help="Role B: layer to explain, e.g. attention or backbone.layer4")
    ap.add_argument("--name", help="Role B: a short name for the output folder")
    ap.add_argument("--splits", default="shared/splits_share.csv")
    ap.add_argument("--test", default="noaa", help="noaa or esahit")
    ap.add_argument("--split", default="test", help="test | val | all")
    ap.add_argument("--variant", help="image version (default: the one the model was trained on)")
    ap.add_argument("--n", type=int, default=16, help="images to show in each grid")
    ap.add_argument("--methods", nargs="*", default=["gradcam", "gradcam++", "scorecam"])
    ap.add_argument("--masks", help="folder of coral masks named <image name>.png (optional)")
    ap.add_argument("--out", default="reports/xai")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, layer, name, variant = load_model(a, device)
    out = Path(a.out) / f"{name}__{a.test}_{a.split}"
    out.mkdir(parents=True, exist_ok=True)

    df = select(load_splits(a.splits), [a.test], a.split)
    df = df.sample(min(len(df), 1500), random_state=0).reset_index(drop=True)   # cap for speed
    ds = CoralDataset(df, variant, build_transforms(224, train=False))
    xs = torch.stack([ds[i][0] for i in range(len(ds))])
    with torch.no_grad():
        probs = torch.cat([torch.softmax(model(xs[s:s + 64].to(device)), 1).cpu() for s in range(0, len(xs), 64)])
    y, pred = df.label.values, probs.argmax(1).numpy()

    # pick an even mix: each class x (correct, wrong)
    picks = []
    for c in (0, 1):
        for correct in (True, False):
            pool = np.where((y == c) & ((pred == y) == correct))[0]
            picks += list(np.random.default_rng(c).permutation(pool)[: max(1, a.n // 4)])
    picks = picks[: a.n]

    rand_model = copy.deepcopy(model)   # for the sanity check: same backbone, random head
    for mod in list(getattr(rand_model, "head", rand_model).modules())[-3:]:
        if hasattr(mod, "reset_parameters"):
            mod.reset_parameters()
    rand_layer = operator.attrgetter(a.layer)(rand_model) if not a.run else rand_model.feature_layer

    rows, sanity = [], []
    for meth in a.methods:
        cam = METHODS[meth](model=model, target_layers=[layer])
        cam_r = METHODS[meth](model=rand_model, target_layers=[rand_layer])
        fig, axes = plt.subplots(len(picks), 2, figsize=(4.4, 2.2 * len(picks)))
        axes = np.atleast_2d(axes)
        for r, k in enumerate(picks):
            x, cls = xs[k], int(pred[k])
            heat = cam(input_tensor=x[None].to(device), targets=[ClassifierOutputTarget(cls)])[0]
            heat_r = cam_r(input_tensor=x[None].to(device), targets=[ClassifierOutputTarget(cls)])[0]
            d_auc, i_auc = deletion_insertion(model, x, heat, cls, device)
            row = dict(method=meth, path=df.path[k], label=int(y[k]), pred=cls, prob=float(probs[k, cls]),
                       deletion_auc=d_auc, insertion_auc=i_auc)
            if a.masks:
                mp = Path(a.masks) / (Path(df.path[k]).stem + ".png")
                if mp.exists():
                    mask = cv2.resize((cv2.imread(str(mp), 0) > 127).astype(np.float32), heat.shape[::-1],
                                      interpolation=cv2.INTER_NEAREST)
                    row["energy_in_mask"] = float((heat * mask).sum() / (heat.sum() + 1e-8))
                    row["pointing_hit"] = int(mask.ravel()[heat.argmax()] > 0)
            rows.append(row)
            sanity.append(dict(method=meth, path=df.path[k], spearman=float(spearmanr(heat.ravel(), heat_r.ravel())[0])))
            img = denorm(x)
            axes[r, 0].imshow(img)
            axes[r, 1].imshow(show_cam_on_image(img, heat, use_rgb=True))
            axes[r, 0].set_title(f"true: {CLASS_NAMES[y[k]]}", fontsize=7)
            axes[r, 1].set_title(f"pred: {CLASS_NAMES[cls]} {probs[k, cls]:.2f} "
                                 f"({'correct' if cls == y[k] else 'WRONG'})", fontsize=7)
            axes[r, 0].axis("off")
            axes[r, 1].axis("off")
        plt.suptitle(f"{meth} | {name} on {a.test}/{a.split} ({variant})", fontsize=8)
        plt.tight_layout()
        plt.savefig(out / f"grid_{meth}.png", dpi=110)
        plt.close()

    att = getattr(getattr(model, "attention", None), "last_spatial", None)
    if att is not None:   # CBAM's own "where to look" map
        k8 = picks[:8]
        fig, axes = plt.subplots(2, len(k8), figsize=(2 * len(k8), 4.2))
        axes = np.atleast_2d(axes)
        for c, k in enumerate(k8):
            with torch.no_grad():
                model(xs[k][None].to(device))
            a_map = model.attention.last_spatial[0, 0].cpu().numpy()
            axes[0, c].imshow(denorm(xs[k]))
            axes[1, c].imshow(cv2.resize(a_map, (224, 224)), cmap="jet")
            axes[0, c].axis("off")
            axes[1, c].axis("off")
        plt.suptitle("CBAM spatial attention (red = focus)", fontsize=8)
        plt.tight_layout()
        plt.savefig(out / "attention.png", dpi=110)
        plt.close()

    m = pd.DataFrame(rows)
    m.to_csv(out / "xai_metrics.csv", index=False)
    pd.DataFrame(sanity).to_csv(out / "sanity.csv", index=False)
    print(m.groupby("method").mean(numeric_only=True).round(3).to_string())
    print("sanity (want LOW):", pd.DataFrame(sanity).groupby("method").spearman.mean().round(3).to_dict())
    print("saved ->", out)


if __name__ == "__main__":
    main()
