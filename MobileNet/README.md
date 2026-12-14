# MobileNet/ (Lead): MobileNetV3 + CBAM

The small, fast model. Same training recipe as Role B's ResNet50, so the two can be compared directly.

| File | What it does |
| --- | --- |
| `data.py` | Reads a split CSV, loads raw or enhanced images, augmentation (incl. WaterCast) |
| `models.py` | Pretrained backbone (timm) + attention (`none`, `se`, `cbam`, `cbam_multi` = final) + head |
| `train.py` | Trains one configuration, then tests on its own test split and on the unseen dataset |
| `evaluate.py` | Metrics, prediction files, results table, McNemar test |
| `benchmark.py` | Parameters, MB, GFLOPs, ms per image |
| `run_seeds.bat`, `summarize_seeds.py` | First baseline (runs/MobileNet) |
| `run_pilot.py` | Final model and attention ablations, raw images, 3 seeds (runs/MobileNet_v2) |
| `run_preproc.py` | Final model on enhanced (`wbclahe`) images, 3 seeds (runs/MobileNet_v3) |
| `eval_coralscapes.py` | Tests the trained models on Coralscapes patches, no training (results/coralscapes) |
| `run_loo.py` | Train on two datasets, test on the third, 3 seeds (runs/MobileNet_v4) |
| `run_resnet.py` | ResNet50 baseline: same recipe and CBAM at 3 depths, 3 seeds, compared with MobileNetV3 on the same images (runs/ResNet50, results/ResNet50) |

Run everything from the repo root, for example:

```
python MobileNet/train.py --train noaa --cross esahit --attention cbam_multi
python MobileNet/train.py --splits splits/three_datasets.csv --train noaa esahit --cross coralscapes --attention cbam_multi
python MobileNet/benchmark.py --run runs/MobileNet_v2/mbv3_cbam_multi_raw_noaa_s42 --compare
```

Quick test without a GPU: add `--epochs 1 --max-steps 3 --workers 0`.
Note: `benchmark.py` counts MobileNetV3's unused `conv_head` layer; the final model actually uses 2.99 M parameters.
