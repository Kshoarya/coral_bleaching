# results/

Result tables only (CSV). Prediction files (one row per image: `path, label, pred, p_bleached`) are in `runs/<folder>/<run>/`.

| Folder | Experiment | Runs in |
| --- | --- | --- |
| `MobileNet/` | First baseline: one CBAM block after the backbone vs no attention (3 seeds) | `runs/MobileNet/` |
| `MobileNet_v2/` | **Final model** (CBAM at 3 depths, `cbam_multi`) + attention ablations (`none`, `se`, `cbam`), raw images, both directions, 3 seeds | `runs/MobileNet_v2/` |
| `MobileNet_v3/` | Final model on enhanced images (`wbclahe`), 3 seeds; `preproc_summary.csv` = paired AUC change vs raw; `image_stats.csv` = brightness / colourfulness per image | `runs/MobileNet_v3/` |
| `coralscapes/` | Trained single-dataset models tested on Coralscapes; brightness-only baseline; photo-clustered CIs; brightness-matched AUC | predictions in `runs/MobileNet*/<run>/preds_coralscapes_*.csv` |
| `MobileNet_v4/` | Train on two datasets, test on the third (3 directions × 3 seeds); `loo_*.csv` = comparisons with single-dataset models | `runs/MobileNet_v4/` |
| `preprocessing/`, `training/` | Role A / Role B folders (empty) | |

Results file columns:
`run, model, attention, variant, train_on, test_on, seed, accuracy, precision, recall, specificity, f1, roc_auc, balanced_accuracy, pr_auc, ece, f1_ci, auc_ci, n`

Run names: `mbv3_<attention>_<variant>_<trained on>_s<seed>`, e.g. `mbv3_cbam_multi_raw_noaa_s42`.
