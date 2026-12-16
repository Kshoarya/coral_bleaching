"""
Role B — Step 6 (standalone): evaluate an already-trained checkpoint
without re-training. Useful for re-scoring on esahit after you try an
improvement idea (tile testing / AdaBN / etc.) in step 17.

Usage:
    python training/ResNet50/evaluate.py --ckpt results/training/run1/best.pt \
        --csv data/dummy_splits.csv --dataset_filter esahit --variant raw \
        --out results/training/run1_esahit_eval
"""

import argparse
import os

import pandas as pd
import torch

from dataset import make_dataloaders
from models import load_model
from train import run_eval


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--csv", default="data/dummy_splits.csv")
    p.add_argument("--data_root", default="data")
    p.add_argument("--variant", default="raw")
    p.add_argument("--dataset_filter", default="esahit", choices=["noaa", "esahit"])
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--out", default="results/training/eval_out")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.ckpt, map_location=device).to(device)

    # We only need the test split of the target dataset here.
    _, _, test_loader = make_dataloaders(
        args.csv, data_root=args.data_root, variant=args.variant,
        batch_size=args.batch_size, dataset_filter=args.dataset_filter,
    )

    metrics, labels, preds, probs = run_eval(model, test_loader, device)
    print(f"Metrics on {args.dataset_filter} (variant={args.variant}):")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}" if v == v else f"  {k}: NaN")  # guards NaN AUC

    os.makedirs(args.out, exist_ok=True)
    pd.DataFrame([metrics]).to_csv(os.path.join(args.out, "results.csv"), index=False)

    rel_paths = test_loader.dataset.df["rel_path"].tolist()
    preds_df = pd.DataFrame({
        "path": rel_paths, "label": labels, "pred": preds, "p_bleached": probs,
    })
    preds_df.to_csv(os.path.join(args.out, "predictions.csv"), index=False)
    print(f"Saved to {args.out}/")


if __name__ == "__main__":
    main()
