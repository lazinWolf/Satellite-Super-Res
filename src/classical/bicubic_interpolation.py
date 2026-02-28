from pathlib import Path
from PIL import Image
import numpy as np
import cv2
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
from tqdm import tqdm
import torch
import lpips
import csv

# paths
LR_DIR = Path("data/patches_512/lr")
HR_DIR = Path("data/patches_512/hr")
OUT_DIR = Path("results/classical/bicubic")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# --- CHANGE 1: Create a directory for images so they don't clutter the CSV folder ---
IMG_DIR = OUT_DIR / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUT_DIR / "metrics-bicubic.csv"

SCALE = 4
SHARPEN = True

# functions
def upscale(img, scale=4):
    h, w = img.shape[:2]
    return cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)

def sharpen(img):
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    return cv2.filter2D(img, -1, kernel)

def to_lpips_tensor(img):
    arr = img.astype(np.float32) / 255.0
    if arr.ndim == 2:
        arr = np.expand_dims(arr, -1)
    if arr.shape[2] == 4:
        arr = arr[..., :3]
    t = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0) * 2 - 1
    return t.to("cuda" if torch.cuda.is_available() else "cpu")

# setup LPIPS
lpips_fn = lpips.LPIPS(net="alex").to("cuda" if torch.cuda.is_available() else "cpu")
print("LPIPS model loaded.")

rows = []
with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["patch", "psnr", "ssim", "lpips"])

    for lr_path in tqdm(sorted(LR_DIR.glob("*.png"))):
        name = lr_path.name
        hr_name = name.replace("_lr.png", "_hr.png")
        hr_path = HR_DIR / hr_name
        if not hr_path.exists():
            hr_path = HR_DIR / name.replace("_lr.png", ".png")
            if not hr_path.exists():
                continue

        lr = np.array(Image.open(lr_path))
        hr = np.array(Image.open(hr_path))

        sr = upscale(lr, SCALE)
        if SHARPEN:
            sr = sharpen(sr)

        # --- CHANGE 2: Save the image ---
        # We use Image.fromarray because 'sr' is RGB (from Image.open)
        # If we used cv2.imwrite, we would need to convert to BGR first.
        save_name = name.replace("_lr.png", "_sr.png")
        Image.fromarray(sr).save(IMG_DIR / save_name)

        # metrics
        p = psnr(hr, sr, data_range=255)
        s = ssim(hr, sr, channel_axis=-1, data_range=255)

        # lpips
        sr_t = to_lpips_tensor(sr)
        hr_t = to_lpips_tensor(hr)
        l = float(lpips_fn(sr_t, hr_t).mean().cpu())

        writer.writerow([name, p, s, l])
        rows.append((p, s, l))

avg_psnr = np.mean([r[0] for r in rows])
avg_ssim = np.mean([r[1] for r in rows])
avg_lpips = np.mean([r[2] for r in rows])
print(f"Average PSNR: {avg_psnr:.2f} dB | SSIM: {avg_ssim:.4f} | LPIPS: {avg_lpips:.4f}")
print(f"Metrics written to {CSV_PATH}")
print(f"Images written to {IMG_DIR}")