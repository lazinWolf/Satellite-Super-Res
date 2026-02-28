from pathlib import Path
from PIL import Image
import numpy as np
import cv2
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
import torch
import lpips
import csv
from tqdm import tqdm

# paths
LR_DIR = Path("data/patches_512/lr")
HR_DIR = Path("data/patches_512/hr")
OUT_DIR = Path("results/classical/")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# --- CHANGE 1: Define image output directory ---
# Creating a specific subfolder to avoid cluttering the main classical folder
IMG_DIR = OUT_DIR / "lanczos_images"
IMG_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUT_DIR / "metrics-lanczos_lpips.csv"
SCALE = 4

# functions
def upscale(lr):
    h, w = lr.shape[:2]
    return cv2.resize(lr, (w * SCALE, h * SCALE), interpolation=cv2.INTER_LANCZOS4)

def to_lpips_tensor(img):
    arr = img.astype(np.float32) / 255.0
    if arr.ndim == 2:
        arr = np.expand_dims(arr, -1)
    if arr.shape[2] == 4:
        arr = arr[..., :3]
    t = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0) * 2 - 1
    return t.to("cuda" if torch.cuda.is_available() else "cpu")

# setup LPIPS
device = "cuda" if torch.cuda.is_available() else "cpu"
lpips_fn = lpips.LPIPS(net="alex").to(device)
print("LPIPS model loaded.")

lr_files = sorted(LR_DIR.glob("*.png"))
if not lr_files:
    raise SystemExit("No LR files found in " + str(LR_DIR))

rows = []
with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["patch", "psnr", "ssim", "lpips"])

    for p in tqdm(lr_files):
        name = p.name
        hr_name = name.replace("_lr.png", "_hr.png")
        hr_path = HR_DIR / hr_name
        if not hr_path.exists():
            hr_path = HR_DIR / name.replace("_lr.png", ".png")
            if not hr_path.exists():
                continue

        lr = np.array(Image.open(p))
        hr = np.array(Image.open(hr_path))
        sr = upscale(lr)

        # --- CHANGE 2: Save the image ---
        # Using PIL to save since 'sr' is in RGB format (from Image.open)
        save_name = name.replace("_lr.png", "_lanczos.png")
        Image.fromarray(sr).save(IMG_DIR / save_name)

        try:
            p_val = psnr(hr, sr, data_range=255)
            s_val = ssim(hr, sr, channel_axis=-1, data_range=255)
        except Exception:
            p_val, s_val = None, None

        # lpips
        sr_t = to_lpips_tensor(sr)
        hr_t = to_lpips_tensor(hr)
        l_val = float(lpips_fn(sr_t, hr_t).mean().cpu())

        w.writerow([name, p_val, s_val, l_val])
        rows.append((p_val, s_val, l_val))

avg_psnr = np.mean([r[0] for r in rows])
avg_ssim = np.mean([r[1] for r in rows])
avg_lpips = np.mean([r[2] for r in rows])
print(f"Average PSNR: {avg_psnr:.2f} dB | SSIM: {avg_ssim:.4f} | LPIPS: {avg_lpips:.4f}")
print(f"Metrics written to {CSV_PATH}")
print(f"Images written to {IMG_DIR}")