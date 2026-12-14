"""
Creates fake "coral" images + a dummy splits CSV, shaped exactly like the
real shared/splits_share.csv, so you can test the whole pipeline (data
loader -> model -> training loop -> evaluation) before the team repo and
the real dataset exist. Swap this CSV for the real one later -- no other
code changes needed.

Run from the project root:
    python scripts/make_dummy_data.py
"""

import os

import numpy as np
import pandas as pd
from PIL import Image

RNG = np.random.default_rng(0)


def make_image(path: str, label: int, size: int = 256):
    """A simple synthetic 'coral-ish' image: bleached (label 1) is pale/bright,
    healthy (label 0) is darker/greener. Just enough structure for the
    pipeline to learn something real on a smoke test."""
    if label == 1:
        base = RNG.integers(180, 255, size=(size, size, 3), dtype=np.uint8)
    else:
        base = RNG.integers(0, 120, size=(size, size, 3), dtype=np.uint8)
        base[:, :, 1] = np.clip(base[:, :, 1].astype(int) + 40, 0, 255)  # greener
    noise = RNG.integers(-15, 15, size=(size, size, 3))
    img = np.clip(base.astype(int) + noise, 0, 255).astype(np.uint8)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(img, mode="RGB").save(path)


def build(data_root: str = "data", n_per_split: dict = None):
    n_per_split = n_per_split or {"train": 40, "val": 10, "test": 10}
    rows = []
    for dataset in ["noaa", "esahit"]:
        for split, n in n_per_split.items():
            for i in range(n):
                label = i % 2  # alternate healthy/bleached
                rel_path = f"{dataset}/{split}/img_{i:04d}.png"
                make_image(os.path.join(data_root, "raw", rel_path), label)
                rows.append({
                    "dataset": dataset,
                    "subset": dataset,
                    "rel_path": rel_path,
                    "label": label,
                    "split": split,
                    "split_group": f"group_{i % 5}",
                })
    df = pd.DataFrame(rows)
    csv_path = os.path.join(data_root, "dummy_splits.csv")
    df.to_csv(csv_path, index=False)
    print(f"Wrote {len(df)} dummy images under {data_root}/raw/ and split CSV to {csv_path}")


if __name__ == "__main__":
    build()
