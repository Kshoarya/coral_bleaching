import importlib, os
import pandas as pd

ok = True
for lib in ["torch", "torchvision", "timm", "cv2", "sklearn", "scipy", "matplotlib", "pytorch_grad_cam", "gradio"]:
    try:
        importlib.import_module(lib)
        print(f"[ok]  {lib}")
    except Exception as e:
        ok = False
        print(f"[!!]  {lib} missing -> pip install it ({e})")

import torch
gpu = torch.cuda.is_available()
print(f"[{'ok' if gpu else '!!'}]  torch {torch.__version__} | GPU: {torch.cuda.get_device_name(0) if gpu else 'NOT FOUND'}")
ok &= gpu

for f in ["shared/splits_share.csv", "training/MobileNet/train.py", "training/MobileNet/models.py", "xai/explain.py", "app/app.py"]:
    there = os.path.exists(f)
    ok &= there
    print(f"[{'ok' if there else '!!'}]  {f}")

if os.path.exists("shared/splits_share.csv"):
    df = pd.read_csv("shared/splits_share.csv")
    missing = sum(not os.path.exists("data/raw/" + p) for p in df.rel_path)
    ok &= missing == 0
    print(f"[{'ok' if missing == 0 else '!!'}]  {len(df)} images listed, {missing} missing")

ignore = open(".gitignore").read() if os.path.exists(".gitignore") else ""
print(f"[{'ok' if 'runs/' in ignore else '!!'}]  .gitignore contains runs/")

print("\nSETUP COMPLETE - go ahead" if ok else "\nFix the [!!] lines above first")