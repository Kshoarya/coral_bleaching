"""Turn CoralscapesV2 (pixel-labelled Red Sea reef photos) into healthy / bleached coral PATCHES for classification.

Why patches: Coralscapes labels every pixel, not whole images. A NOAA-style patch = a square crop that is mostly
ONE coral state, labelled with that state.

How (per photo, 1024 x 2048):
  1. map the 95 classes to 3 states:  healthy coral (all "... alive" + millepora) | bleached coral (all "... bleached")
     | everything else (dead coral, algae, sand, fish, water ...).  Dead / algae-covered coral is NOT used.
  2. slide a CROP x CROP window (192 px) over a grid (step STEP). A window is a candidate for state c if
       - its centre pixel is state c,
       - at least MIN_FRAC of the window is state c   (the coral fills the patch, like a NOAA close-up)
       - at most MAX_OPPOSITE of the window is the other state  (no mixed healthy+bleached patches)
  3. keep the purest candidates, never two closer than MIN_DIST px (little overlap), at most PER_IMAGE per state.
  4. save as PNG; the model resizes to 224 like every other dataset.

The official CoralscapesV2 train / val / test split is by DIVE SITE, so test sites are never seen in training.
Outputs (never touches shared/splits_share.csv):
  data/raw/coralscapes/<split>/<HEALTHY|BLEACHED>/cs_<split>_<image>_<k>.png
  splits/coralscapes_all_patches.csv   every patch with details (purity, main coral type)
  splits/coralscapes.csv               the balanced set used for experiments (same columns as the team split)
  splits/three_datasets.csv            team split + coralscapes rows, for training on 2 and testing on the 3rd

Run from the repo root:   python preprocessing/make_coralscapes_patches.py
"""
import argparse
import io
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

CROP, STEP, MIN_FRAC, MAX_OPPOSITE, MIN_DIST, PER_IMAGE = 192, 32, 0.50, 0.02, 144, 8
# 192 px: bleached coral is often small in these wide reef photos (on average ~2% of a photo); 256 px windows missed
# a third of the photos that contain bleaching, 128 px windows are too blurry after enlarging to 224.
HEALTHY_RATIO = 1.5      # in the final set, at most 1.5 healthy patches per bleached patch (NOAA has ~1.6)
SRC = Path("data/raw/coralscapesV2")
OUT_IMG = Path("data/raw/coralscapes")
OUT_CSV = Path("splits")


def state_lut():
    """class id -> 0 other, 1 healthy coral, 2 bleached coral."""
    names = {int(k): v for k, v in json.loads((SRC / "id2label.json").read_text()).items()}
    lut = np.zeros(256, np.uint8)
    for i, n in names.items():
        if n.endswith("bleached"):
            lut[i] = 2
        elif n.endswith("alive") or n == "millepora":
            lut[i] = 1
    return lut, names


def decode(cell):
    b = cell["bytes"] if isinstance(cell, dict) else cell
    return np.array(Image.open(io.BytesIO(b)))


def window_sums(mask):
    """sum of mask inside every CROP x CROP window whose top-left is on the STEP grid."""
    ii = cv2.integral(mask.astype(np.uint8))
    h, w = mask.shape
    ys, xs = np.arange(0, h - CROP + 1, STEP), np.arange(0, w - CROP + 1, STEP)
    Y, X = np.meshgrid(ys, xs, indexing="ij")
    return ii[Y + CROP, X + CROP] - ii[Y, X + CROP] - ii[Y + CROP, X] + ii[Y, X], Y, X


def pick(state, c):
    s_c, Y, X = window_sums(state == c)
    s_o, _, _ = window_sums(state == 3 - c)
    area = CROP * CROP
    centre = state[Y + CROP // 2, X + CROP // 2] == c
    ok = centre & (s_c >= MIN_FRAC * area) & (s_o <= MAX_OPPOSITE * area)
    cand = sorted(zip((s_c[ok] / area).tolist(), Y[ok].tolist(), X[ok].tolist()), reverse=True)
    chosen = []
    for f, y, x in cand:
        if all((y - y2) ** 2 + (x - x2) ** 2 >= MIN_DIST ** 2 for _, y2, x2 in chosen):
            chosen.append((f, y, x))
            if len(chosen) == PER_IMAGE:
                break
    return chosen


def main_class(label, y, x, c, lut, names):
    w = label[y:y + CROP, x:x + CROP]
    ids, cnt = np.unique(w[lut[w] == c], return_counts=True)
    return names.get(int(ids[cnt.argmax()]), "?") if len(ids) else "?"


def build():
    lut, names = state_lut()
    rows = []
    for split in ("train", "validation", "test"):
        sp = "val" if split == "validation" else split
        files = sorted((SRC / "data").glob(f"{split}-*.parquet"))
        if not files:
            print(f"!! {split}: no parquet files in {SRC / 'data'} - skipped (download it, then re-run)")
            continue
        idx = 0
        for f in files:
            pf = pq.ParquetFile(f)
            for batch in pf.iter_batches(batch_size=4, columns=["image", "label"]):
                for im_cell, lab_cell in zip(batch.column("image").to_pylist(), batch.column("label").to_pylist()):
                    img, label = decode(im_cell), decode(lab_cell)
                    if label.ndim == 3:
                        label = label[..., 0]
                    state = lut[label]
                    for c, cname in ((1, "HEALTHY"), (2, "BLEACHED")):
                        for k, (frac, y, x) in enumerate(pick(state, c)):
                            rel = f"coralscapes/{sp}/{cname}/cs_{sp}_{idx:04d}_{cname[0]}{k}.png"
                            p = Path("data/raw") / rel
                            p.parent.mkdir(parents=True, exist_ok=True)
                            Image.fromarray(img[y:y + CROP, x:x + CROP]).save(p)
                            rows.append(dict(dataset="coralscapes", subset="coralscapesV2", rel_path=rel,
                                             label=int(c == 2), split=sp, split_group=900000 + idx if sp == "train"
                                             else (910000 if sp == "val" else 920000) + idx, image=f"{sp}_{idx:04d}",
                                             purity=round(frac, 3), coral_type=main_class(label, y, x, c, lut, names),
                                             y=y, x=x))
                    idx += 1
                print(f"{split}: {f.name} done, {idx} photos, {len(rows)} patches so far", flush=True)
    return pd.DataFrame(rows)


def balance(df, seed=0):
    """keep every bleached patch; sample healthy patches spread over as many photos as possible."""
    keep = []
    for sp, g in df.groupby("split"):
        rng = np.random.default_rng([seed, {"train": 1, "val": 2, "test": 3}[sp]])   # same picks whatever splits exist
        b, h = g[g.label == 1], g[g.label == 0]
        n_h = min(len(h), int(round(HEALTHY_RATIO * len(b))))
        # round-robin over photos: 1st patch of every photo, then 2nd ... so no photo dominates
        h = h.assign(r=rng.random(len(h))).sort_values("r")
        h = h.assign(rank=h.groupby("image").cumcount()).sort_values(["rank", "r"]).head(n_h)
        keep += [b, h.drop(columns=["r", "rank"])]
    return pd.concat(keep).sort_values("rel_path").reset_index(drop=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    OUT_CSV.mkdir(exist_ok=True)
    allp = build()
    allp.to_csv(OUT_CSV / "coralscapes_all_patches.csv", index=False)
    cols = ["dataset", "subset", "rel_path", "label", "split", "split_group"]
    bal = balance(allp)
    bal[cols].to_csv(OUT_CSV / "coralscapes.csv", index=False)
    team = pd.read_csv("shared/splits_share.csv")
    pd.concat([team, bal[cols]]).to_csv(OUT_CSV / "three_datasets.csv", index=False)
    print("\nall candidate patches (label 0 healthy, 1 bleached):")
    print(allp.groupby(["split", "label"]).agg(patches=("rel_path", "size"), photos=("image", "nunique")).unstack())
    print("\nbalanced set:")
    print(bal.groupby(["split", "label"]).size().unstack())
    print("\nbleached coral types:")
    print(bal[bal.label == 1].coral_type.value_counts().head(12))
