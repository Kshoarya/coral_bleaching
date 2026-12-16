# xai/ (Lead): explainable AI

`explain.py` draws Grad-CAM, Grad-CAM++ and Score-CAM heatmaps and checks them with numbers
(deletion / insertion AUC, a randomised-model sanity check, and coral-mask overlap if masks are given).

```
# MobileNetV3 run
python xai/explain.py --run runs/MobileNet_v2/mbv3_cbam_multi_raw_noaa_s42 --test noaa --split test
python xai/explain.py --run runs/MobileNet_v2/mbv3_cbam_multi_raw_noaa_s42 --test esahit --split all

# Role B's ResNet50 (needs their training/ResNet50/models.py with load_model(path))
python xai/explain.py --model-code training/ResNet50/models.py --weights <their best.pt> --layer attention --name resnet50_cbam --test noaa --split test
```

Outputs go to `reports/xai/<model>__<test>_<split>/`. Copy the grids you use in the report to `reports/figures/`.
