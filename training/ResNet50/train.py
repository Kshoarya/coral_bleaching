"""
Role B — Step 5: Training script, following the exact schedule in the brief:

  Optimiser:        AdamW, weight decay 1e-4
  LR:               3e-4 (new layers: CBAM + head), 3e-5 (backbone)
  First 2 epochs:   backbone frozen, only CBAM + head train
  Schedule:         cosine decay, up to 30 epochs
  Loss:             cross-entropy with class weights, label smoothing 0.1
  Stopping:         keep best epoch by validation F1, stop after 7 epochs
                    without improvement

Usage:
    python training/ResNet50/train.py --csv data/dummy_splits.csv --variant raw \
        --dataset_filter noaa --use_cbam --epochs 30 --seed 42 \
        --out results/training/run1
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from dataset import make_dataloaders
from models import CoralClassifier, count_params_and_size
from utils import set_seed, compute_metrics


def class_weights_from_loader(loader) -> torch.Tensor:
    """Inverse-frequency class weights for cross-entropy, computed from
    the training set actually being used (so they're correct whether
    filtered to one dataset or both)."""
    labels = []
    for batch in loader:
        labels.extend(batch["label"].tolist())
    labels = np.array(labels)
    counts = np.bincount(labels, minlength=2).astype(np.float32)
    counts[counts == 0] = 1.0  # avoid div-by-zero if a class is missing
    weights = counts.sum() / (2.0 * counts)
    return torch.tensor(weights, dtype=torch.float32)


@torch.no_grad()
def run_eval(model, loader, device) -> dict:
    model.eval()
    all_labels, all_preds, all_probs = [], [], []
    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"]
        logits = model(images)
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        preds = (probs >= 0.5).astype(int)
        all_labels.extend(labels.numpy().tolist())
        all_preds.extend(preds.tolist())
        all_probs.extend(probs.tolist())
    metrics = compute_metrics(all_labels, all_preds, all_probs)
    return metrics, all_labels, all_preds, all_probs


def train_one_run(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader = make_dataloaders(
        args.csv, data_root=args.data_root, variant=args.variant,
        batch_size=args.batch_size, dataset_filter=args.dataset_filter,
    )

    model = CoralClassifier(
        backbone_name=args.backbone, use_cbam=args.use_cbam, dropout=args.dropout,
        pretrained=args.pretrained,
    ).to(device)

    weights = class_weights_from_loader(train_loader).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)

    # Phase 1: freeze backbone, only CBAM + head train
    model.set_backbone_trainable(False)
    new_params = list(model.cbam.parameters()) + list(model.classifier.parameters())
    backbone_params = list(model.backbone.parameters())

    optimizer = AdamW(
        [
            {"params": new_params, "lr": args.lr_new},
            {"params": backbone_params, "lr": args.lr_backbone},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_f1 = -1.0
    epochs_without_improve = 0
    os.makedirs(args.out, exist_ok=True)
    best_path = os.path.join(args.out, "best.pt")

    for epoch in range(args.epochs):
        if epoch == args.freeze_epochs:
            model.set_backbone_trainable(True)  # unfreeze for fine-tuning

        model.train()
        running_loss = 0.0
        for batch in train_loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        scheduler.step()
        train_loss = running_loss / len(train_loader.dataset)

        val_metrics, *_ = run_eval(model, val_loader, device)
        print(
            f"[seed {args.seed}] epoch {epoch+1}/{args.epochs} "
            f"train_loss={train_loss:.4f} val_f1={val_metrics['f1']:.4f} "
            f"val_auc={val_metrics['roc_auc']:.4f}"
        )

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            epochs_without_improve = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "config": {
                        "backbone_name": args.backbone,
                        "use_cbam": args.use_cbam,
                        "dropout": args.dropout,
                        "num_classes": 2,
                    },
                    "val_f1": best_f1,
                    "epoch": epoch,
                },
                best_path,
            )
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= args.patience:
                print(f"Early stopping at epoch {epoch+1} (no val F1 improvement in {args.patience} epochs)")
                break

    # Reload best checkpoint for final test-set evaluation
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])

    results_rows = []
    predictions_rows = []

    for test_name, loader in [("test", test_loader)]:
        metrics, labels, preds, probs = run_eval(model, loader, device)
        row = {
            "run": args.run_name,
            "model": args.backbone,
            "attention": "cbam" if args.use_cbam else "none",
            "variant": args.variant,
            "train_on": args.dataset_filter or "noaa+esahit",
            "test_on": test_name,
            "seed": args.seed,
            **metrics,
        }
        results_rows.append(row)

        rel_paths = loader.dataset.df["rel_path"].tolist()
        for rp, lbl, pr, pb in zip(rel_paths, labels, preds, probs):
            predictions_rows.append({"path": rp, "label": lbl, "pred": pr, "p_bleached": pb})

    # Also evaluate on the OTHER dataset for the required cross-dataset test
    other_dataset = "esahit" if args.dataset_filter == "noaa" else "noaa"
    if args.dataset_filter is not None:
        _, _, cross_loader = make_dataloaders(
            args.csv, data_root=args.data_root, variant=args.variant,
            batch_size=args.batch_size, dataset_filter=other_dataset,
        )
        metrics, labels, preds, probs = run_eval(model, cross_loader, device)
        results_rows.append({
            "run": args.run_name, "model": args.backbone,
            "attention": "cbam" if args.use_cbam else "none",
            "variant": args.variant, "train_on": args.dataset_filter,
            "test_on": other_dataset, "seed": args.seed, **metrics,
        })
        rel_paths = cross_loader.dataset.df["rel_path"].tolist()
        for rp, lbl, pr, pb in zip(rel_paths, labels, preds, probs):
            predictions_rows.append({"path": rp, "label": lbl, "pred": pr, "p_bleached": pb})

    import pandas as pd
    pd.DataFrame(results_rows).to_csv(os.path.join(args.out, "results.csv"), index=False)
    pd.DataFrame(predictions_rows).to_csv(os.path.join(args.out, "predictions.csv"), index=False)

    n_params, size_mb = count_params_and_size(model)
    speed = measure_cpu_speed(model)
    with open(os.path.join(args.out, "size_speed.json"), "w") as f:
        json.dump({"params": n_params, "size_mb": size_mb, "ms_per_image_cpu": speed}, f, indent=2)

    print(f"Done. Results in {args.out}/results.csv, predictions in {args.out}/predictions.csv")
    return results_rows


@torch.no_grad()
def measure_cpu_speed(model, n_runs: int = 20) -> float:
    """Average ms per image on CPU — for the size/speed table (step 16)."""
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, 3, 224, 224)
    for _ in range(3):  # warmup
        model_cpu(dummy)
    start = time.time()
    for _ in range(n_runs):
        model_cpu(dummy)
    elapsed = (time.time() - start) / n_runs
    return elapsed * 1000.0


def build_argparser():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="data/dummy_splits.csv")
    p.add_argument("--data_root", default="data")
    p.add_argument("--variant", default="raw")
    p.add_argument("--dataset_filter", default="noaa", choices=["noaa", "esahit", None])
    p.add_argument("--backbone", default="resnet50")
    p.add_argument("--pretrained", action="store_true", default=True)
    p.add_argument("--no_pretrained", dest="pretrained", action="store_false",
                    help="skip downloading ImageNet weights (use for offline smoke tests only)")
    p.add_argument("--use_cbam", action="store_true", default=True)
    p.add_argument("--no_cbam", dest="use_cbam", action="store_false")
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--freeze_epochs", type=int, default=2)
    p.add_argument("--patience", type=int, default=7)
    p.add_argument("--lr_new", type=float, default=3e-4)
    p.add_argument("--lr_backbone", type=float, default=3e-5)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run_name", default="resnet50_cbam_noaa")
    p.add_argument("--out", default="results/training/run1")
    return p


if __name__ == "__main__":
    args = build_argparser().parse_args()
    train_one_run(args)
