# training/ResNet50/

## Baseline used in our results

`run_resnet.py`: ResNet50 + CBAM at 3 depths, trained with the same recipe as the final MobileNetV3 (3 seeds). It uses the
code in `training/MobileNet/`. Outputs: `runs/ResNet50`, `results/ResNet50`.

```
python training/ResNet50/run_resnet.py
```

## Role B pipeline

ResNet50 + CBAM training and evaluation with its own recipe, so its numbers are not directly comparable.

- `models.py`: the model, with `load_model(path)`.
- Data loader, training script and metrics.
- Trained models (`best.pt`) are shared directly, not committed.

See the "Role B: Models" tab of the team document for the full task list.
