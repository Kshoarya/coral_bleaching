"""Underwater image preprocessing (Role A).

One function, used everywhere (making the dataset copies, and the demo app at prediction time):

    enhance(image_bgr_uint8, method) -> image_bgr_uint8

Methods
  raw      no change
  wb       robust white balance only (removes the blue/green water colour cast)
  clahe    CLAHE on the lightness channel only (evens out local contrast and uneven light)
  wbclahe  wb, then clahe  <- the STANDARD ROBUST CHOICE used for the model

Why this combination, and why these settings
  * Every setting is FIXED. Nothing is tuned to NOAA or esahit, so the same code can be used on any new photo.
  * White balance = "shades of grey" (Finlayson & Trezzi 2004): it estimates the colour of the light from the image
    itself and divides it out, at HALF strength and with each channel's gain limited to [0.75, 1.35]. A full
    correction would also grey-out the coral's own colour on close-ups (brown = healthy algae; white = bleached),
    erasing the real signal - checked visually with --preview.
  * CLAHE (Zuiderveld 1994) works only on the L (lightness) channel of the LAB colour space, so hues are not changed.
    clipLimit 2.0 and 8x8 tiles are the common, gentle defaults.
  * No full brightness normalisation: bleached coral really is white, so removing brightness would remove the
    signal together with the "brighter = bleached" shortcut. WB + CLAHE soften lighting differences instead.
  * "fusion" (Ancuti et al.) was left out on purpose: slower, many parameters, tends to over-enhance.

Make the enhanced copies of the whole dataset (from the repo root):
    python preprocessing/enhance.py --method wbclahe
    -> data/enhanced/wbclahe/<rel_path>.png  (same relative path as data/raw/, saved losslessly as PNG)
Training then uses them with:  python training/MobileNet/train.py ... --variant wbclahe
Before/after picture for a visual check:
    python preprocessing/enhance.py --method wbclahe --preview
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

METHODS = ("raw", "wb", "clahe", "wbclahe")
WB_POWER = 6                 # shades-of-grey norm (1 = grey world, infinity = white patch); 6 is the usual choice
WB_STRENGTH = 0.5            # 0 = no correction, 1 = full correction. Half-way: on close-up patches the whole image IS
                             # coral, and full correction would also remove the coral's own brown/olive colour (a real
                             # sign of health). Half strength removes most of a water cast and keeps most coral colour.
WB_GAIN_LIMITS = (0.75, 1.35)  # how far white balance may push any one colour channel
CLAHE_CLIP, CLAHE_TILES = 2.0, (8, 8)


# ------------------------------------------------------------------ the techniques
def white_balance(img):
    """Shades-of-grey white balance with limited gains. img: HxWx3 uint8 BGR."""
    f = img.astype(np.float32) / 255.0
    illum = np.power(np.mean(np.power(f, WB_POWER), axis=(0, 1)), 1.0 / WB_POWER)   # light colour per channel
    gains = illum.mean() / np.maximum(illum, 1e-6)                                    # full correction to neutral grey
    gains = np.clip(gains ** WB_STRENGTH, *WB_GAIN_LIMITS)                            # partial + limited correction
    return np.clip(f * gains * 255.0, 0, 255).astype(np.uint8)


def clahe_lightness(img):
    """CLAHE on the L channel of LAB only (colours untouched). img: HxWx3 uint8 BGR."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILES).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def enhance(img, method="wbclahe"):
    """img: HxWx3 uint8 BGR (OpenCV order). Returns the same shape and type."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    if img.ndim == 2:                                   # greyscale -> 3 channels
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:                             # drop alpha
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if method in ("wb", "wbclahe"):
        img = white_balance(img)
    if method in ("clahe", "wbclahe"):
        img = clahe_lightness(img)
    return img


# ------------------------------------------------------------------ batch processing of the dataset
def _one(job):
    src, dst, method = job
    if dst.exists():
        return "skipped"
    img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    if img is None:
        return f"UNREADABLE {src}"
    if img.dtype != np.uint8:                           # 16-bit images -> 8-bit
        img = (img / 257).astype(np.uint8)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), enhance(img, method))
    return "done"


def process_all(method, splits, raw_dir, out_dir, workers):
    import pandas as pd
    rels = pd.read_csv(splits).rel_path.unique()
    jobs = [(Path(raw_dir) / r, (Path(out_dir) / method / r).with_suffix(".png"), method) for r in rels]
    print(f"{len(jobs)} images -> {Path(out_dir) / method}/  ({workers} workers)")
    counts = {}
    with ProcessPoolExecutor(workers) as ex:
        for i, res in enumerate(ex.map(_one, jobs, chunksize=64), 1):
            key = res if not res.startswith("UNREADABLE") else "unreadable"
            counts[key] = counts.get(key, 0) + 1
            if res.startswith("UNREADABLE"):
                print(res)
            if i % 2000 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    print("finished:", counts)


def preview(method, splits, raw_dir, out_png, n_per_dataset=4, seed=0):
    """Before/after grid: one row of originals, one row of enhanced images, per dataset."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    df = pd.read_csv(splits)
    df = df[df.label < 2]
    rows = []
    for ds, g in df.groupby("dataset"):
        for lab in (0, 1):
            rows += [(ds, lab, r) for r in g[g.label == lab].sample(n_per_dataset // 2, random_state=seed).rel_path]
    datasets = sorted({r[0] for r in rows})
    fig, axes = plt.subplots(2 * len(datasets), n_per_dataset, figsize=(2.4 * n_per_dataset, 2.6 * 2 * len(datasets)))
    for d_i, ds in enumerate(datasets):
        for j, (_, lab, rel) in enumerate([r for r in rows if r[0] == ds]):
            img = cv2.imread(str(Path(raw_dir) / rel))
            out = enhance(img, method)
            for k, (im, tag) in enumerate([(img, "original"), (out, method)]):
                ax = axes[2 * d_i + k, j]
                ax.imshow(cv2.cvtColor(cv2.resize(im, (224, 224)), cv2.COLOR_BGR2RGB))
                ax.set_title(f"{ds} | {'bleached' if lab else 'healthy'} | {tag}", fontsize=7)
                ax.axis("off")
    fig.suptitle(f"Preprocessing '{method}': original (upper row) vs enhanced (lower row)", fontsize=10)
    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=120)
    print("preview saved ->", out_png)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", default="wbclahe", choices=METHODS[1:])
    ap.add_argument("--splits", default="shared/splits_share.csv")
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--out-dir", default="data/enhanced")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--preview", action="store_true", help="only save a before/after picture")
    ap.add_argument("--preview-out", default="reports/final_report/figures/preprocessing_preview.png")
    a = ap.parse_args()
    if a.preview:
        preview(a.method, a.splits, a.raw_dir, a.preview_out)
    else:
        process_all(a.method, a.splits, a.raw_dir, a.out_dir, a.workers)
