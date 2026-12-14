# analysis/

Checks that only read saved predictions (no training). Run from the repo root.

| File | What it does | Output |
| --- | --- | --- |
| `coralscapes_checks.py` | Brightness-only AUC per dataset, photo-clustered 95% CIs, brightness-matched AUC on Coralscapes | `results/coralscapes/` |
| `compare_loo.py` | Train-on-two vs train-on-one on the same unseen images (paired bootstrap), per-dataset in-domain scores, brightness-matched AUC | `results/MobileNet_v4/loo_*.csv` |

Brightness-matched AUC: only bleached / healthy pairs whose brightness differs by less than 10 (0-255) are compared.
A brightness rule scores 0.5 on these pairs, so anything above 0.5 comes from other image features.
