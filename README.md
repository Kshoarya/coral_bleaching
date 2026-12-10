# Coral Bleaching Classification

Classifies underwater coral images as **healthy** or **bleached**, tests whether the model works on a dataset it
never saw, and explains its decisions with heatmaps.

| Folder | Owner | Contents |
| --- | --- | --- |
| `shared/` | Lead | The fixed data split and dataset versions. Do not edit. |
| `preprocessing/` | Role A | Underwater image enhancement code |
| `training/` | Role B | Data loader, ResNet50 + CBAM model, training, metrics |
| `xai/` | Lead | Grad-CAM heatmaps and checks |
| `app/` | Lead | Demo app |
| `results/` | Everyone | Result tables (CSV), one subfolder per role |
| `reports/figures/` | Everyone | Charts and images for the report |
| `data/` | Local only | Downloaded and enhanced images. Never committed. |

Start with `shared/DATA.md` to download the data.

Workflow: work on your own branch, only in your own folder, and open a Pull Request into `main`.
