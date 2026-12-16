"""Demo app: upload a coral photo -> prediction + Grad-CAM heatmap (+ enhanced view if Role A's code is merged).

pip install gradio
python app/app.py --run runs/MobileNet/mbv3_cbam_raw_noaa_s42
python app/app.py --run runs/MobileNet/mbv3_cbam_raw_noaa_s42 --share     # public link for the review
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training" / "MobileNet"))
sys.path.insert(0, str(ROOT))
from data import CLASS_NAMES, build_transforms  # noqa: E402
from models import CoralNet  # noqa: E402

try:   # Role A's enhancement, once merged into preprocessing/enhance.py
    from preprocessing.enhance import enhance
except Exception:
    enhance = None


def build(run):
    cfg = json.loads((Path(run) / "config.json").read_text())
    model = CoralNet(cfg["backbone"], 2, cfg["attention"], pretrained=False).eval()
    model.load_state_dict(torch.load(Path(run) / "best.pt", map_location="cpu", weights_only=True))
    tf = build_transforms(224, train=False)
    cam = GradCAM(model=model, target_layers=[model.feature_layer])
    variant = cfg["variant"]
    if variant != "raw" and enhance is None:   # never show a preprocessed-trained model unprocessed photos
        raise RuntimeError(f"This model was trained on '{variant}' images but preprocessing/enhance.py could not be imported.")

    def infer(img, low, high):
        img = np.array(Image.fromarray(img).convert("RGB"))   # add this line
        rgb = img
        if variant != "raw" and enhance is not None:
            rgb = cv2.cvtColor(enhance(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), variant), cv2.COLOR_BGR2RGB)
        x = tf(Image.fromarray(rgb))[None]
        with torch.no_grad():
            p = torch.softmax(model(x), 1)[0].numpy()
        with torch.enable_grad():      # Grad-CAM needs gradients, so it must run outside no_grad
            heat = cam(input_tensor=x, targets=[ClassifierOutputTarget(int(p.argmax()))])[0]
        base = cv2.resize(rgb, (224, 224)).astype(np.float32) / 255
        verdict = CLASS_NAMES[int(p.argmax())]
        if low <= p[1] <= high:
            verdict = "uncertain - possibly partially bleached, check manually"
        return rgb, show_cam_on_image(base, heat, use_rgb=True), {"healthy": float(p[0]), "bleached": float(p[1])}, verdict

    return gr.Interface(
        fn=infer,
        inputs=[gr.Image(type="numpy", label="Underwater coral photo"),
                gr.Slider(0, 1, 0.35, label="Uncertain band: lower"),
                gr.Slider(0, 1, 0.65, label="Uncertain band: upper")],
        outputs=[gr.Image(label=f"Model input ({variant})"), gr.Image(label="Grad-CAM: where the model looked"),
                 gr.Label(label="Probabilities"), gr.Textbox(label="Verdict")],
        title="Coral bleaching classifier", description=f"Model: {cfg['run']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    build(a.run).launch(share=a.share)
