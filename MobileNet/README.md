# MobileNet/ (Lead): MobileNetV3 + CBAM

The small, fast model. Same training recipe as Role B's ResNet50, so the two can be compared directly.

| File | What it does |
| --- | --- |
| `data.py` | Reads `shared/splits_share.csv`, loads raw or enhanced images, augmentation (incl. WaterCast) |
| `models.py` | Pretrained backbone (timm) + CBAM attention + head |
| `train.py` | Trains one configuration, then tests on its own test split and on the unseen dataset |
| `evaluate.py` | Metrics, prediction files, results table, McNemar test |
| `benchmark.py` | Parameters, MB, GFLOPs, ms per image |

Run everything from the repo root, for example:

```
python MobileNet/train.py --train noaa --cross esahit
python MobileNet/train.py --train noaa --cross esahit --attention none
python MobileNet/train.py --train esahit --cross noaa
python MobileNet/benchmark.py --run runs/MobileNet/mbv3_cbam_raw_noaa_s42 --compare
```

Outputs: `runs/MobileNet/<run>/` (local only) and `results/MobileNet/results.csv` (committed).
Quick test without a GPU: add `--epochs 1 --max-steps 3 --workers 0`.
