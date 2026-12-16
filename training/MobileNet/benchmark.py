"""Model size and speed: parameters, MB, GFLOPs, ms per image on CPU (and GPU).

python training/MobileNet/benchmark.py --run runs/MobileNet/<run>            # your trained model
python training/MobileNet/benchmark.py --compare                                # MobileNetV3 vs ResNet50, with/without CBAM
Appends to results/MobileNet/efficiency.csv
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.flop_counter import FlopCounterMode

from models import CoralNet


def latency_ms(model, x, runs=50):
    with torch.no_grad():
        for _ in range(10):
            model(x)
        if x.is_cuda:
            torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(runs):
            model(x)
        if x.is_cuda:
            torch.cuda.synchronize()
    return (time.perf_counter() - t) / runs * 1000


def bench(model, name):
    model.eval()
    x = torch.randn(1, 3, 224, 224)
    params = sum(p.numel() for p in model.parameters())
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(x)
    row = dict(model=name, params_M=round(params / 1e6, 2), size_MB=round(params * 4 / 2 ** 20, 1),
               GFLOPs=round(fc.get_total_flops() / 2 / 1e9, 2), cpu_ms=round(latency_ms(model, x), 1))
    if torch.cuda.is_available():
        row["gpu_ms"] = round(latency_ms(model.cuda(), x.cuda()), 2)
        model.cpu()
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--out", default="results/MobileNet/efficiency.csv")
    a = ap.parse_args()
    torch.set_num_threads(4)
    rows = []
    if a.run:
        cfg = json.loads((Path(a.run) / "config.json").read_text())
        m = CoralNet(cfg["backbone"], 2, cfg["attention"], pretrained=False)
        m.load_state_dict(torch.load(Path(a.run) / "best.pt", map_location="cpu", weights_only=True))
        rows.append(bench(m, cfg["run"]))
    if a.compare:
        for b in ["mobilenetv3_large_100", "resnet50"]:
            for att in ["none", "cbam"]:
                rows.append(bench(CoralNet(b, 2, att, pretrained=False), f"{b}_{att}"))
    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, mode="a", header=not Path(a.out).exists(), index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
