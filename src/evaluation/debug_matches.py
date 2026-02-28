# src/evaluation/test_one_forward.py
from pathlib import Path
import numpy as np
from PIL import Image
import mlstac
import torch

LR_DIR = Path("data/patches_large/lr")
HR_DIR = Path("data/patches_large/hr")
MODEL_DIR = "models/SEN2SRLite_mlm"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# pick one matched pair (first)
lr_path = sorted(LR_DIR.glob("*.png"))[0]
# find hr candidate by replacing suffix
hr_path = HR_DIR / lr_path.name.replace("_lr.png", "_hr.png")

print("Using pair:", lr_path.name, "<->", hr_path.name)
lr = np.array(Image.open(lr_path)).astype(np.float32) / 255.0
hr = np.array(Image.open(hr_path)).astype(np.float32) / 255.0
print("LR shape:", lr.shape, "HR shape:", hr.shape)

# load model via mlstac
print("Loading model from", MODEL_DIR)
mlm = mlstac.load(MODEL_DIR)
try:
    model = mlm.compiled_model(device=DEVICE)
except Exception:
    model = mlm.load()
model = model.to(DEVICE)
model.eval()
print("Model loaded on", DEVICE)

# run forward on single example
x = torch.from_numpy(lr.transpose(2,0,1)).unsqueeze(0).to(DEVICE).float()
with torch.no_grad():
    out = model(x)
    if isinstance(out, (list,tuple)):
        out = out[0]
sr = out.squeeze(0).cpu().numpy().transpose(1,2,0)
print("SR output shape:", sr.shape, "min/max:", sr.min(), sr.max())
