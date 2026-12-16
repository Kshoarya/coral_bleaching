# preprocessing/ (Role A)

Underwater image preprocessing.

- `enhance.py`: `enhance(image_bgr, method)` with methods `raw`, `wb`, `clahe`, `wbclahe`.
  - `wbclahe` is the **standard robust choice** used by the model: half-strength shades-of-grey white balance (gain limited
    to 0.75–1.35 per channel), then CLAHE on the LAB lightness channel (clip 2.0, 8×8 tiles). All settings are fixed; nothing is tuned per dataset.
- Make the enhanced copies: `python preprocessing/enhance.py --method wbclahe` → `data/enhanced/wbclahe/<rel_path>.png` (not committed, about 1 minute).
- Visual check: `python preprocessing/enhance.py --method wbclahe --preview` → `reports/preprocessing_preview.png`.
- Train on them: `python training/MobileNet/train.py ... --variant wbclahe` (or `python training/MobileNet/run_preproc.py` for the 3-seed run).
- The demo app (`app/app.py`) applies the same `enhance()` automatically to models trained on an enhanced variant.

## make_coralscapes_patches.py

Turns CoralscapesV2 (pixel-labelled Red Sea photos, `josauder/coralscapesV2`, download `data/*` only) into 192 x 192
healthy / bleached patches. Writes `data/raw/coralscapes/`, `splits/coralscapes.csv` and `splits/three_datasets.csv`
(team split + Coralscapes). Run: `python preprocessing/make_coralscapes_patches.py`
