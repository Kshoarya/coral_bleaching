"""Train MobileNetV3 (+ CBAM) on one dataset, then test on its test split AND on an unseen dataset.

Run from the repo root:
  python training/MobileNet/train.py --train noaa --cross esahit                     # MobileNetV3 + CBAM, raw images
  python training/MobileNet/train.py --train noaa --cross esahit --attention none    # ablation: no attention
  python training/MobileNet/train.py --train esahit --cross noaa                     # reverse direction
  python training/MobileNet/train.py --train noaa --cross esahit --variant wbclahe   # Role A's enhanced images

Saves runs/MobileNet/<run>/{best.pt, config.json, history.csv, preds_*.csv}
and appends to results/MobileNet/results.csv
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from data import load_splits, make_loader, select
from evaluate import evaluate_and_log, predict
from models import CoralNet


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="shared/splits_share.csv")
    ap.add_argument("--enhanced-dir", default="data/enhanced")
    ap.add_argument("--train", nargs="+", default=["noaa"])
    ap.add_argument("--cross", nargs="*", default=["esahit"])
    ap.add_argument("--backbone", default="mobilenetv3_large_100")
    ap.add_argument("--attention", default="cbam", choices=["cbam", "cbam_multi", "se", "none"])
    ap.add_argument("--variant", default="raw")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--freeze-epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4, help="new layers; backbone gets lr/10")
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--no-water-cast", action="store_true")
    ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=0, help="quick test: batches per epoch")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--out", default="runs/MobileNet")
    ap.add_argument("--results-csv", default="results/MobileNet/results.csv")
    a = ap.parse_args()

    seed_everything(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    short = {"mobilenetv3_large_100": "mbv3"}.get(a.backbone, a.backbone)
    run = f"{short}_{a.attention}_{a.variant}_{'+'.join(a.train)}_s{a.seed}"
    run_dir = Path(a.out) / run
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = dict(vars(a), run=run, train_on="+".join(a.train), enhanced_dir=a.enhanced_dir)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    df = load_splits(a.splits)
    tr, va = select(df, a.train, "train"), select(df, a.train, "val")
    print(f"run {run} | train {len(tr)} | val {len(va)} | device {device}")
    tl = make_loader(tr, a.variant, a.img_size, True, a.bs, a.workers, not a.no_water_cast, a.enhanced_dir)
    vl = make_loader(va, a.variant, a.img_size, False, a.bs, a.workers, enhanced_dir=a.enhanced_dir)

    model = CoralNet(a.backbone, 2, a.attention, pretrained=not a.no_pretrained).to(device)
    counts = np.bincount(tr.label, minlength=2).astype(float)
    weights = torch.tensor(counts.sum() / (2 * np.maximum(counts, 1)), dtype=torch.float, device=device)
    crit = nn.CrossEntropyLoss(weight=weights, label_smoothing=a.label_smoothing)
    opt = torch.optim.AdamW(model.param_groups(a.lr / 10, a.lr), weight_decay=a.wd)
    steps_per_epoch = a.max_steps or len(tl)
    total = a.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / steps_per_epoch if s < steps_per_epoch
        else 0.5 * (1 + math.cos(math.pi * (s - steps_per_epoch) / max(1, total - steps_per_epoch))))
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    best, bad, hist = -1.0, 0, []
    for ep in range(a.epochs):
        model.freeze_backbone(ep < a.freeze_epochs)
        model.train()
        t0, losses = time.time(), []
        for step, (x, y, _) in enumerate(tl):
            if a.max_steps and step >= a.max_steps:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        probs, yv, _ = predict(model, vl, device)
        vf1 = f1_score(yv, probs.argmax(1), average="macro")
        hist.append(dict(epoch=ep, train_loss=float(np.mean(losses)), val_f1_macro=vf1, sec=time.time() - t0))
        print(f"ep {ep:02d} loss {np.mean(losses):.4f} val_f1 {vf1:.4f} ({time.time() - t0:.0f}s)")
        if vf1 > best:
            best, bad = vf1, 0
            torch.save(model.state_dict(), run_dir / "best.pt")
        else:
            bad += 1
            if bad >= a.patience:
                print("early stopping")
                break
    import pandas as pd
    pd.DataFrame(hist).to_csv(run_dir / "history.csv", index=False)

    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
    evaluate_and_log(model, select(df, a.train, "test"), "+".join(a.train) + "_test", cfg, run_dir, device, a.workers)
    for d in a.cross:   # the unseen dataset is used whole: the model never saw any of it
        evaluate_and_log(model, select(df, [d], "all"), f"{d}_all", cfg, run_dir, device, a.workers)


if __name__ == "__main__":
    main()
