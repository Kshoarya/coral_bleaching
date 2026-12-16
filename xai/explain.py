"""Explainable AI: Grad-CAM, Grad-CAM++ and Score-CAM heatmaps, plus numbers that check them.

Works with BOTH team models:

  # your MobileNetV3 (+CBAM)
  python xai/explain.py --run runs/MobileNet/mbv3_cbam_raw_noaa_s42 --test esahit --split all

  # Role B's ResNet50: point to their model code, weights and the layer to explain
  python xai/explain.py --model-code training/ResNet50/models.py --weights path/to/best.pt --layer attention \
                        --name resnet50_cbam --test noaa --split test

Outputs in <out>/<name>__<test>_<split>/
  grid_<method>.png    original | heatmap, for correct AND wrong predictions of each class
  sanity.csv           CASCADING randomisation check (Adebayo et al. 2018): the head, then the head + last stage,
                       then the head + last two stages are re-initialised. Spearman similarity between the real and the
                       randomised heatmaps should be LOW and should DROP as more layers are randomised.
  faithfulness.csv     deletion / insertion AUC on >= --n-faith CONFIDENT, CORRECT predictions per class, for every
                       method AND a random-heatmap baseline. A method is faithful only if its deletion AUC is clearly
                       LOWER and its insertion AUC clearly HIGHER than the random baseline.
  shortcut.csv/.png    is P(bleached) explained by plain brightness / colourfulness? (Spearman, within each true class)
  attention.png        CBAM's own spatial maps (every CBAM in the model)
  attention_centre.csv share of CBAM spatial attention in the central square vs. a uniform map; for cbam_multi
                       also the learned gate gamma (how strongly each inserted CBAM is used; 0 = switched off)
  energy_in_mask / pointing_hit columns in faithfulness.csv only with --masks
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
sys.path.insert(0, str(ROOT / "training" / "MobileNet"))
from data import CLASS_NAMES, MEAN, STD, CoralDataset, build_transforms, load_splits, select  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CAM_CLASSES = {"gradcam": GradCAM, "gradcam++": GradCAMPlusPlus, "scorecam": ScoreCAM, "gradcam_mid": GradCAM}


# ------------------------------------------------------------------ model + layers
def load_model(a, device):
    """Returns (model, final_layer, name, variant)."""
    if a.run:   # your MobileNetV3 run
        from models import CoralNet
        cfg = json.loads((Path(a.run) / "config.json").read_text())
        model = CoralNet(cfg["backbone"], 2, cfg["attention"], pretrained=False)
        model.load_state_dict(torch.load(Path(a.run) / "best.pt", map_location="cpu", weights_only=True))
        return model.to(device).eval(), "feature_layer", cfg["run"], a.variant or cfg["variant"]
    # Role B's model: their file must define load_model(path) -> torch.nn.Module
    spec = importlib.util.spec_from_file_location("roleb_models", a.model_code)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(a.model_code).resolve().parent))
    spec.loader.exec_module(mod)
    model = mod.load_model(a.weights).to(device).eval()
    return model, a.layer, a.name or Path(a.weights).parent.name, a.variant or "raw"


def stage_list(model):
    """Backbone stages from input to output (used for the mid-layer Grad-CAM and the cascading sanity check)."""
    bb = getattr(model, "backbone", model)
    if hasattr(bb, "blocks"):                                   # timm MobileNetV3 / EfficientNet
        return [f"backbone.blocks.{i}" if bb is not model else f"blocks.{i}" for i in range(len(bb.blocks))]
    if hasattr(bb, "layer4"):                                   # timm / torchvision ResNet
        p = "backbone." if bb is not model else ""
        return [p + n for n in ("layer1", "layer2", "layer3", "layer4")]
    return []


def mid_layer(model, explicit=None):
    """A 14x14 layer for a sharper Grad-CAM. MobileNetV3: blocks.4 (14x14); ResNet: layer3 (14x14)."""
    if explicit:
        return explicit
    st = stage_list(model)
    if not st:
        return None
    if any(s.endswith("blocks.4") for s in st):
        return [s for s in st if s.endswith("blocks.4")][0]
    if any(s.endswith("layer3") for s in st):
        return [s for s in st if s.endswith("layer3")][0]
    return None


def head_modules(model):
    mods = []
    for n in ("head", "attention", "fc", "classifier"):
        m = getattr(model, n, None)
        if isinstance(m, torch.nn.Module):
            mods.append(m)
    return mods


def randomised(model, n_stages):
    """Copy of the model with the head (+ attention head) and the last n_stages backbone stages re-initialised."""
    m = copy.deepcopy(model)
    targets = head_modules(m) + [operator.attrgetter(s)(m) for s in stage_list(m)[::-1][:n_stages]]
    torch.manual_seed(1234 + n_stages)
    for t in targets:
        for sub in t.modules():
            if hasattr(sub, "reset_parameters"):
                sub.reset_parameters()
    return m.eval()


def denorm(x):
    return np.clip(x.permute(1, 2, 0).numpy() * np.array(STD) + np.array(MEAN), 0, 1).astype(np.float32)


# ------------------------------------------------------------------ faithfulness
@torch.no_grad()
def deletion_insertion(model, x, cam, cls, device, steps=20):
    """Deletion: blur the most important pixels first (prob should FALL fast -> low AUC).
       Insertion: reveal them first on a blurred image (prob should RISE fast -> high AUC).  One batched forward."""
    blurred = torch.from_numpy(cv2.GaussianBlur(x.permute(1, 2, 0).numpy(), (0, 0), 10)).permute(2, 0, 1)
    order = np.argsort(-cam.ravel())
    masks = np.zeros((steps + 1, order.size), np.float32)
    for r, k in enumerate(np.linspace(0, order.size, steps + 1).astype(int)):
        masks[r, order[:k]] = 1
    m = torch.from_numpy(masks.reshape(steps + 1, 1, *cam.shape))
    batch = torch.cat([x[None] * (1 - m) + blurred[None] * m, blurred[None] * (1 - m) + x[None] * m])
    p = torch.softmax(model(batch.to(device)), 1)[:, cls].cpu().numpy()
    trap = getattr(np, "trapezoid", None) or np.trapz
    return float(trap(p[:steps + 1], dx=1 / steps)), float(trap(p[steps + 1:], dx=1 / steps))


def random_heatmap(rng, size=224, cells=7):
    """Smooth random map with the same blob size as a 7x7 CAM - the reference a real heatmap must beat."""
    return cv2.resize(rng.random((cells, cells)).astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)


# ------------------------------------------------------------------ shortcut statistics
def brightness_colourfulness(img):
    """img: HxWx3 float in [0,1]. Brightness = mean grey level (0-255); colourfulness = Hasler & Suesstrunk (2003)."""
    rgb = img * 255
    rg = rgb[..., 0] - rgb[..., 1]
    yb = 0.5 * (rgb[..., 0] + rgb[..., 1]) - rgb[..., 2]
    col = np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    return float(rgb.mean()), float(col)


def cbam_modules(model):
    """All CBAM-like modules (anything that stores a spatial map in .last_spatial), with a readable name and gate."""
    out = []
    for name, m in model.named_modules():
        if hasattr(m, "last_spatial"):
            parent = name.rsplit(".", 1)[0] if "." in name else ""
            gate = None
            try:
                pm = model.get_submodule(parent) if parent else None
                if pm is not None and hasattr(pm, "gamma"):
                    gate = float(pm.gamma.detach().cpu().item())
            except AttributeError:
                pass
            out.append((name, m, gate))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="a runs/MobileNet*/<run> folder (your MobileNetV3)")
    ap.add_argument("--model-code", help="Role B: path to their models.py with load_model(path)")
    ap.add_argument("--weights", help="Role B: path to their best.pt")
    ap.add_argument("--layer", default="attention", help="Role B: layer to explain, e.g. attention or backbone.layer4")
    ap.add_argument("--mid-layer", help="14x14 layer for the sharper Grad-CAM (auto for MobileNetV3 / ResNet)")
    ap.add_argument("--name", help="Role B: a short name for the output folder")
    ap.add_argument("--splits", default="shared/splits_share.csv")
    ap.add_argument("--test", default="noaa", help="noaa or esahit")
    ap.add_argument("--split", default="test", help="test | val | all")
    ap.add_argument("--variant", help="image version (default: the one the model was trained on)")
    ap.add_argument("--n", type=int, default=16, help="images to show in each grid")
    ap.add_argument("--n-faith", type=int, default=100, help="confident correct images per class for faithfulness")
    ap.add_argument("--conf", type=float, default=0.8, help="'confident' = predicted-class probability >= this")
    ap.add_argument("--methods", nargs="*", default=["gradcam", "gradcam++", "scorecam", "gradcam_mid"])
    ap.add_argument("--faith-methods", nargs="*", default=["gradcam", "gradcam++", "gradcam_mid"],
                    help="Score-CAM is left out by default: ~1 s per image makes 200+ images slow")
    ap.add_argument("--cascade", type=int, default=2, help="how many backbone stages the sanity check randomises")
    ap.add_argument("--masks", help="folder of coral masks named <image name>.png (optional)")
    ap.add_argument("--max-images", type=int, default=1500)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="reports/xai")
    a = ap.parse_args()

    device = a.device
    model, final_name, name, variant = load_model(a, device)
    layers = {"final": final_name, "mid": mid_layer(model, a.mid_layer)}
    methods = [m for m in a.methods if m != "gradcam_mid" or layers["mid"]]
    faith_methods = [m for m in a.faith_methods if m in methods or m == "gradcam_mid" and layers["mid"]]
    out = Path(a.out) / f"{name}__{a.test}_{a.split}"
    out.mkdir(parents=True, exist_ok=True)

    df = select(load_splits(a.splits), [a.test], a.split)
    df = df.sample(min(len(df), a.max_images), random_state=0).reset_index(drop=True)   # cap for speed
    ds = CoralDataset(df, variant, build_transforms(224, train=False))
    xs = torch.stack([ds[i][0] for i in range(len(ds))])
    with torch.no_grad():
        probs = torch.cat([torch.softmax(model(xs[s:s + 64].to(device)), 1).cpu() for s in range(0, len(xs), 64)])
    y, pred = df.label.values, probs.argmax(1).numpy()
    conf = probs.max(1).values.numpy()

    def cam_for(m, meth):
        layer = operator.attrgetter(layers["mid" if meth == "gradcam_mid" else "final"])(m)
        return CAM_CLASSES[meth](model=m, target_layers=[layer])

    def heat(cam, k, cls):
        return cam(input_tensor=xs[k][None].to(device), targets=[ClassifierOutputTarget(cls)])[0]

    # ---- 1. grids: an even mix of each class x (correct, wrong), for looking at
    picks = []
    for c in (0, 1):
        for correct in (True, False):
            pool = np.where((y == c) & ((pred == y) == correct))[0]
            picks += list(np.random.default_rng(c).permutation(pool)[: max(1, a.n // 4)])
    picks = picks[: a.n]
    # one CAM object (= one set of forward hooks) on the model at a time: Score-CAM runs hundreds of forward
    # passes and every registered hook keeps a copy of the activations, which used to exhaust RAM (segfault)
    cams = {}

    def release(cam):
        cam.activations_and_grads.release()

    heats = {m: {} for m in methods}
    for meth in methods:
        if meth not in cams:
            cams[meth] = cam_for(model, meth)
        fig, axes = plt.subplots(len(picks), 2, figsize=(4.4, 2.2 * len(picks)))
        axes = np.atleast_2d(axes)
        for r, k in enumerate(picks):
            h = heats[meth][k] = heat(cams[meth], k, int(pred[k]))
            img = denorm(xs[k])
            axes[r, 0].imshow(img)
            axes[r, 1].imshow(show_cam_on_image(img, h, use_rgb=True))
            axes[r, 0].set_title(f"true: {CLASS_NAMES[y[k]]}", fontsize=7)
            axes[r, 1].set_title(f"pred: {CLASS_NAMES[pred[k]]} {probs[k, pred[k]]:.2f} "
                                 f"({'correct' if pred[k] == y[k] else 'WRONG'})", fontsize=7)
            axes[r, 0].axis("off")
            axes[r, 1].axis("off")
        lay = layers["mid" if meth == "gradcam_mid" else "final"]
        plt.suptitle(f"{meth} [{lay}] | {name} on {a.test}/{a.split} ({variant})", fontsize=7)
        plt.tight_layout()
        plt.savefig(out / f"grid_{meth}.png", dpi=110)
        plt.close()
        release(cams.pop(meth))

    # ---- 2. cascading sanity check
    sanity = []
    levels = [(0, "head")] + [(s, f"head + last {s} stage{'s' if s > 1 else ''}")
                               for s in range(1, a.cascade + 1) if len(stage_list(model)) >= s]
    for n_st, label in levels:
        rm = randomised(model, n_st)
        for meth in methods:
            cr = cam_for(rm, meth)
            for k in picks:
                hr = heat(cr, k, int(pred[k]))
                rho = spearmanr(heats[meth][k].ravel(), hr.ravel())[0]
                sanity.append(dict(level=label, method=meth, path=df.path[k], spearman=float(np.nan_to_num(rho))))
            release(cr)
            del cr
        del rm
    sanity = pd.DataFrame(sanity)
    sanity.to_csv(out / "sanity.csv", index=False)
    san = sanity.pivot_table(index="method", columns="level", values="spearman", aggfunc="mean")
    san = san[[lab for _, lab in levels]]

    # ---- 3. faithfulness on confident, correct predictions, against a random-heatmap baseline
    rng = np.random.default_rng(0)
    fpicks = []
    for c in (0, 1):
        pool = np.where((y == c) & (pred == y) & (conf >= a.conf))[0]
        fpicks += list(np.random.default_rng(10 + c).permutation(pool)[: a.n_faith])
    rows = []
    cams = {m: cam_for(model, m) for m in faith_methods}   # gradient methods only: cheap, no hook build-up
    for k in fpicks:
        cls = int(pred[k])
        hs = {m: heat(cams[m], k, cls) for m in faith_methods}
        hs["random"] = random_heatmap(rng)
        for meth, h in hs.items():
            d_auc, i_auc = deletion_insertion(model, xs[k], h, cls, device)
            row = dict(method=meth, path=df.path[k], label=int(y[k]), prob=float(probs[k, cls]),
                       deletion_auc=d_auc, insertion_auc=i_auc)
            if a.masks:
                mp = Path(a.masks) / (Path(df.path[k]).stem + ".png")
                if mp.exists():
                    mask = cv2.resize((cv2.imread(str(mp), 0) > 127).astype(np.float32), h.shape[::-1],
                                      interpolation=cv2.INTER_NEAREST)
                    row["energy_in_mask"] = float((h * mask).sum() / (h.sum() + 1e-8))
                    row["pointing_hit"] = int(mask.ravel()[h.argmax()] > 0)
            rows.append(row)
    for c in cams.values():
        release(c)
    faith = pd.DataFrame(rows, columns=["method", "path", "label", "prob", "deletion_auc", "insertion_auc"]
                         if not rows else None)
    faith.to_csv(out / "faithfulness.csv", index=False)
    if not rows:
        print(f"NOTE: no correct predictions with confidence >= {a.conf}; faithfulness skipped (try --conf 0.6)")
    fsum = faith.groupby("method")[["deletion_auc", "insertion_auc"]].mean()
    if rows and "random" in fsum.index:
        r = faith[faith.method == "random"].set_index("path")
        for meth in faith_methods:
            f = faith[faith.method == meth].set_index("path")
            fsum.loc[meth, "beats_random_deletion_%"] = 100 * (f.deletion_auc < r.deletion_auc.loc[f.index]).mean()
            fsum.loc[meth, "beats_random_insertion_%"] = 100 * (f.insertion_auc > r.insertion_auc.loc[f.index]).mean()
    fsum.round(3).to_csv(out / "faithfulness_summary.csv")

    # ---- 4. brightness / colourfulness shortcut
    stats = np.array([brightness_colourfulness(denorm(x)) for x in xs])
    sc = pd.DataFrame(dict(path=df.path, label=y, p_bleached=probs[:, 1].numpy(),
                           brightness=stats[:, 0], colourfulness=stats[:, 1]))
    srows = []
    for lab_name, g in [("all images", sc)] + [(f"truly {CLASS_NAMES[c]}", sc[sc.label == c]) for c in (0, 1)]:
        for feat in ("brightness", "colourfulness"):
            rho = spearmanr(g[feat], g.p_bleached)[0]
            srows.append(dict(subset=lab_name, feature=feat, n=len(g), spearman_with_p_bleached=round(float(rho), 3)))
    srows = pd.DataFrame(srows)
    srows.to_csv(out / "shortcut.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2))
    for ax, feat in zip(axes, ("brightness", "colourfulness")):
        for c, col in ((0, "#257de0"), (1, "#f47230")):
            g = sc[sc.label == c]
            rho = srows[(srows.subset == f"truly {CLASS_NAMES[c]}") & (srows.feature == feat)].iloc[0, -1]
            ax.scatter(g[feat], g.p_bleached, s=5, alpha=0.45, color=col, label=f"truly {CLASS_NAMES[c]} (rho {rho:+.2f})")
        ax.set_xlabel(feat + (" (mean grey, 0-255)" if feat == "brightness" else " (Hasler-Suesstrunk)"))
        ax.set_ylabel("predicted P(bleached)")
        ax.legend(fontsize=7, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Shortcut check: does brightness/colour alone drive P(bleached)? | {name} on {a.test}/{a.split}",
                 fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "shortcut.png", dpi=130)
    plt.close(fig)

    # ---- 5. CBAM attention maps: centre share and gate
    cb = cbam_modules(model)
    if cb:
        acc = {n: [] for n, _, _ in cb}
        with torch.no_grad():
            for s in range(0, len(xs), 64):
                model(xs[s:s + 64].to(device))
                for n, m, _ in cb:
                    acc[n].append(m.last_spatial[:, 0].float().cpu())
        crow = []
        for n, m, gate in cb:
            A = torch.cat(acc[n]).numpy()                       # N x H x W
            H, W = A.shape[1:]
            side_h, side_w = max(1, round(3 / 7 * H)), max(1, round(3 / 7 * W))
            t, l = (H - side_h) // 2, (W - side_w) // 2
            share = A[:, t:t + side_h, l:l + side_w].sum((1, 2)) / A.sum((1, 2))
            uniform = side_h * side_w / (H * W)
            crow.append(dict(module=n, map_size=f"{H}x{W}", gate_gamma=gate, centre_share=float(share.mean()),
                             uniform_share=uniform, centre_vs_uniform=float(share.mean() / uniform),
                             within_image_sd=float(A.reshape(len(A), -1).std(1).mean())))
        cdf = pd.DataFrame(crow)
        cdf.round(4).to_csv(out / "attention_centre.csv", index=False)
        k8 = picks[:8]
        fig, axes = plt.subplots(1 + len(cb), len(k8), figsize=(1.9 * len(k8), 2.0 * (1 + len(cb))))
        axes = np.atleast_2d(axes)
        for c, k in enumerate(k8):
            with torch.no_grad():
                model(xs[k][None].to(device))
            axes[0, c].imshow(denorm(xs[k]))
            axes[0, c].set_title(f"{CLASS_NAMES[y[k]]} -> {CLASS_NAMES[pred[k]]}", fontsize=6)
            for r, (n, m, gate) in enumerate(cb, start=1):
                axes[r, c].imshow(cv2.resize(m.last_spatial[0, 0].float().cpu().numpy(), (224, 224)), cmap="jet")
                if c == 0:
                    axes[r, c].set_title(n + (f" (gamma {gate:+.2f})" if gate is not None else ""), fontsize=6,
                                         loc="left")
        for ax in axes.ravel():
            ax.axis("off")
        plt.suptitle("CBAM spatial attention (red = focus)", fontsize=8)
        plt.tight_layout()
        plt.savefig(out / "attention.png", dpi=110)
        plt.close()

    # ---- print
    pd.set_option("display.width", 160)
    print(f"\n== {name} on {a.test}/{a.split}  (n={len(df)}, layers: final={layers['final']}, mid={layers['mid']})")
    print("\nSanity check - mean Spearman(real, randomised); want LOW, falling left to right:")
    print(san.round(3).to_string())
    print(f"\nFaithfulness on {len(fpicks)} confident (p>={a.conf}) correct images "
          "(deletion: lower = better; insertion: higher = better; must beat 'random'):")
    print(fsum.round(3).to_string())
    print("\nShortcut check - Spearman(feature, P(bleached)); large |rho| within a true class = shortcut:")
    print(srows.to_string(index=False))
    if cb:
        print("\nCBAM attention - centre share vs uniform (1.0 = no centre preference); gamma = gate of inserted CBAM:")
        print(cdf.round(3).to_string(index=False))
    print("\nsaved ->", out)


if __name__ == "__main__":
    main()
