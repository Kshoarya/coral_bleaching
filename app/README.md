# app/ (Lead): demo app

Upload a coral photo and see the prediction, the class probabilities and a Grad-CAM heatmap.
If Role A's `preprocessing/enhance.py` is merged and the model was trained on enhanced images, the app enhances
the photo first.

```
pip install gradio
python app/app.py --run runs/MobileNet_v2/mbv3_cbam_multi_raw_noaa_s42
python app/app.py --run runs/MobileNet_v2/mbv3_cbam_multi_raw_noaa_s42 --share   # temporary public link
```
