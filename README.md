# Coral Bleaching Classification

Classifies underwater coral images as **healthy** or **bleached** with a lightweight model (MobileNetV3 + CBAM attention,
3 million parameters), tests whether it works on datasets it never saw, and explains its decisions with Grad-CAM heatmaps.

**Final report:** [`reports/final_report/final_report.pdf`](reports/final_report/final_report.pdf)

## Final results (ROC-AUC, mean of 3 seeds)

| Train → test | AUC |
| --- | --- |
| NOAA → NOAA test (same dataset) | 0.951 |
| esahit → esahit test (same dataset) | 0.998 |
| NOAA → Coralscapes (new region, never seen) | 0.920 |
| NOAA → esahit (new photo type, never seen) | 0.557 |
| esahit → NOAA | 0.655 |
| esahit + Coralscapes → NOAA (trained on two datasets) | 0.863 |

Underwater enhancement (white balance + CLAHE) was tested and lowered AUC, so the final model uses the original images.

## Folders

| Folder | Contents |
| --- | --- |
| `shared/` | The team's fixed train / val / test split for NOAA and esahit (`splits_share.csv`). Do not edit. |
| `splits/` | Coralscapes patch split (`coralscapes.csv`) and the combined 3-dataset split (`three_datasets.csv`) |
| `preprocessing/` | `enhance.py` (white balance + CLAHE), `make_coralscapes_patches.py` (Coralscapes → patches) |
| `training/MobileNet/` | Final model (MobileNetV3 + CBAM): data loader, training, evaluation and the experiment runners |
| `training/ResNet50/` | ResNet50 baseline used in our results (`run_resnet.py`, same recipe as MobileNet) and the Role B ResNet50 + CBAM pipeline (its own recipe) |
| `xai/` | Grad-CAM heatmaps and their sanity / faithfulness / brightness-shortcut checks |
| `analysis/` | Extra checks on saved predictions (brightness baseline, train-on-two comparison) |
| `app/` | Demo app (upload a photo, get the prediction and a heatmap) |
| `results/` | Result tables (CSV) for every experiment, see `results/README.md` |
| `runs/` | Per-run config, training history and prediction files (model weights stay local) |
| `reports/` | Final report (`final_report/`) and XAI outputs (`xai/`) |
| `data/` | Downloaded images, local only, never committed |

## Reproduce

Run everything from the repo root in the `coral` conda environment.

```
python check_setup.py                                  # libraries, GPU, files
python preprocessing/make_coralscapes_patches.py       # needs data/raw/coralscapesV2 (josauder/coralscapesV2, data/* only)
python training/MobileNet/run_pilot.py                 # single-dataset runs, raw images, 3 seeds   -> runs/MobileNet_v2
python preprocessing/enhance.py --method wbclahe
python training/MobileNet/run_preproc.py               # same model on enhanced images              -> runs/MobileNet_v3
python training/MobileNet/eval_coralscapes.py          # trained models on Coralscapes             -> results/coralscapes
python training/MobileNet/run_loo.py                   # train on two datasets, test on the third  -> runs/MobileNet_v4
python training/ResNet50/run_resnet.py                 # ResNet50 baseline, same recipe            -> runs/ResNet50
python analysis/coralscapes_checks.py
python analysis/compare_loo.py
python xai/explain.py --run runs/MobileNet_v2/mbv3_cbam_multi_raw_noaa_s42 --test noaa --split test
python reports/final_report/make_report.py             # report figures and tables (needs the local HTML template)
```

Workflow: work on your own branch, only in your own folder, and open a Pull Request into `main`.
