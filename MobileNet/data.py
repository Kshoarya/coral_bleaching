"""Data loading for the team repo. Reads shared/splits_share.csv - never walks folders or re-splits.

Image location:
  raw      -> data/raw/<rel_path>
  <method> -> data/enhanced/<method>/<rel_path>   (made by Role A; same rel_path, maybe .png)
"""
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLASS_NAMES = ["healthy", "bleached", "dead"]


def load_splits(path="shared/splits_share.csv"):
    df = pd.read_csv(path)
    df["path"] = "data/raw/" + df["rel_path"]
    return df


def select(df, datasets, split, num_classes=2):
    """split = train | val | test | all.  num_classes=2 drops 'dead'."""
    d = df[df.dataset.isin(datasets)]
    if split != "all":
        d = d[d.split == split]
    return d[d.label < num_classes].reset_index(drop=True)


def image_path(rel_path, variant="raw", raw_dir="data/raw", enhanced_dir="data/enhanced"):
    if variant == "raw":
        return Path(raw_dir) / rel_path
    p = Path(enhanced_dir) / variant / rel_path
    if p.exists():
        return p
    p_png = p.with_suffix(".png")
    if p_png.exists():
        return p_png
    raise FileNotFoundError(f"No '{variant}' image for {rel_path}. Has Role A made data/enhanced/{variant}/ ?")


class WaterCast:
    """Augmentation: random underwater colour cast + haze,  I = J*t + B*(1-t),  t = exp(-beta*d).
    Red fades fastest. Teaches the model that a blue-green tint is not evidence of health."""

    def __init__(self, p=0.4):
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        J = np.asarray(img).astype(np.float32) / 255
        d = random.uniform(0.5, 4.0)
        beta = np.array([random.uniform(0.3, 0.6), random.uniform(0.05, 0.15), random.uniform(0.02, 0.1)])
        t = np.exp(-beta * d)
        B = np.array([random.uniform(0.0, 0.15), random.uniform(0.3, 0.6), random.uniform(0.4, 0.8)])
        return Image.fromarray(np.clip((J * t + B * (1 - t)) * 255, 0, 255).astype(np.uint8))


class Rot90:
    def __call__(self, img):
        return img.rotate(90 * random.randint(0, 3))


def build_transforms(img_size=224, train=True, water_cast=True):
    if not train:
        return T.Compose([T.Resize((img_size, img_size)), T.ToTensor(), T.Normalize(MEAN, STD)])
    tf = [T.RandomResizedCrop(img_size, scale=(0.6, 1.0), ratio=(0.8, 1.25)),
          T.RandomHorizontalFlip(), T.RandomVerticalFlip(), Rot90()]
    if water_cast:
        tf.append(WaterCast(0.4))
    # small colour jitter only: whiteness vs colour IS the bleaching signal
    tf += [T.ColorJitter(0.2, 0.2, 0.15, 0.02), T.RandomApply([T.GaussianBlur(3, (0.1, 1.5))], p=0.2),
           T.ToTensor(), T.Normalize(MEAN, STD)]
    return T.Compose(tf)


class CoralDataset(Dataset):
    def __init__(self, df, variant="raw", transform=None, enhanced_dir="data/enhanced"):
        self.df = df.reset_index(drop=True)
        self.variant, self.transform, self.enhanced_dir = variant, transform, enhanced_dir

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(image_path(row.rel_path, self.variant, enhanced_dir=self.enhanced_dir)).convert("RGB")
        return self.transform(img), int(row.label), i


def make_loader(df, variant, img_size, train, bs, workers=4, water_cast=True, enhanced_dir="data/enhanced"):
    ds = CoralDataset(df, variant, build_transforms(img_size, train, water_cast), enhanced_dir)
    return DataLoader(ds, batch_size=bs, shuffle=train, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), drop_last=train and len(ds) > bs,
                      persistent_workers=workers > 0)
