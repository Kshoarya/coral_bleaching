"""
Role B — Step 3: Data loader.

Reads shared/splits_share.csv (columns: dataset, subset, rel_path, label,
split, split_group) and loads images at 224x224 with ImageNet normalization.

The `variant` argument is the hook Role A's enhanced images plug into later:
  variant="raw"      -> data/raw/<rel_path>            (original images)
  variant="wbclahe"  -> data/enhanced/wbclahe/<rel_path>  (etc.)
No other code changes needed when that switch happens.
"""

import os

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IMG_SIZE = 224


def _resolve_path(data_root: str, variant: str, rel_path: str) -> str:
    if variant == "raw":
        return os.path.join(data_root, "raw", rel_path)
    return os.path.join(data_root, "enhanced", variant, rel_path)


class CoralDataset(Dataset):
    """
    Args:
        csv_path: path to shared/splits_share.csv (or a dummy CSV with the
            same columns, for local testing before the real repo exists).
        split: "train", "val", or "test".
        data_root: folder containing raw/ and enhanced/ (i.e. "data/").
        variant: "raw" or an enhancement method name under data/enhanced/.
        dataset_filter: None for all, or "noaa"/"esahit" to restrict.
        augment: apply training-time augmentation (crop/flip/rotate/color).
        drop_dead: drop label == 2 ("dead") per the shared task rules —
            this is a strictly binary healthy-vs-bleached task.
    """

    def __init__(
        self,
        csv_path: str,
        split: str,
        data_root: str = "data",
        variant: str = "raw",
        dataset_filter: str | None = None,
        augment: bool = False,
        drop_dead: bool = True,
    ):
        df = pd.read_csv(csv_path)
        df = df[df["split"] == split]
        if drop_dead:
            df = df[df["label"] < 2]
        if dataset_filter is not None:
            df = df[df["dataset"] == dataset_filter]
        self.df = df.reset_index(drop=True)
        self.data_root = data_root
        self.variant = variant
        self.augment = augment

        if len(self.df) == 0:
            raise ValueError(
                f"No rows found for split={split!r}, dataset_filter={dataset_filter!r}. "
                f"Check the CSV and filters."
            )

    def __len__(self) -> int:
        return len(self.df)

    def _load_image(self, rel_path: str) -> np.ndarray:
        path = _resolve_path(self.data_root, self.variant, rel_path)
        img = cv2.imread(path, cv2.IMREAD_COLOR)  # BGR, uint8
        if img is None:
            raise FileNotFoundError(f"Could not read image at {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        return img

    def _augment(self, img: np.ndarray) -> np.ndarray:
        # Random horizontal/vertical flip
        if np.random.rand() < 0.5:
            img = np.fliplr(img)
        if np.random.rand() < 0.5:
            img = np.flipud(img)
        # Random 90-degree rotation
        k = np.random.randint(0, 4)
        if k:
            img = np.rot90(img, k)
        # Mild color jitter (brightness/contrast)
        if np.random.rand() < 0.5:
            alpha = 1.0 + (np.random.rand() - 0.5) * 0.3  # contrast 0.85-1.15
            beta = (np.random.rand() - 0.5) * 20           # brightness +-10
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255)
        return np.ascontiguousarray(img)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = self._load_image(row["rel_path"])

        if self.augment:
            img = self._augment(img)

        img = img.astype(np.float32) / 255.0
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        img = torch.from_numpy(img.transpose(2, 0, 1)).float()  # CHW

        label = int(row["label"])
        return {
            "image": img,
            "label": label,
            "rel_path": row["rel_path"],
            "dataset": row["dataset"],
        }


def make_dataloaders(
    csv_path: str,
    data_root: str = "data",
    variant: str = "raw",
    batch_size: int = 32,
    num_workers: int = 2,
    dataset_filter: str | None = None,
):
    """Convenience: returns (train_loader, val_loader, test_loader)."""
    from torch.utils.data import DataLoader

    train_ds = CoralDataset(csv_path, "train", data_root, variant, dataset_filter, augment=True)
    val_ds = CoralDataset(csv_path, "val", data_root, variant, dataset_filter, augment=False)
    test_ds = CoralDataset(csv_path, "test", data_root, variant, dataset_filter, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Smoke test against the dummy data made by scripts/make_dummy_data.py
    ds = CoralDataset("data/dummy_splits.csv", split="train", data_root="data", augment=True)
    sample = ds[0]
    print("dataset size:", len(ds))
    print("image shape:", sample["image"].shape, "label:", sample["label"])
 