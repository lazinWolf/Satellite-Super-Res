# src/fusion/eval_fusion.py

import os
import csv
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import torch
import lpips

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]

# HR folder
HR_DIR = PROJECT_ROOT / "data" / "patches_512" / "hr"

# Hybrid output folders
HYBRID_DIR = PROJECT_ROOT / "results" / "outputs" / "hybrid"

# Metrics output folder
METRIC_DIR = PROJECT_ROOT / "results" / "metrics"
METRIC_DIR.mkdir(parents=True, exist_ok=True)

# Hybrid combinations to evaluate
HYBRID_COMBOS = [
    "bicubic__srcnn_v3",
    "bicubic__srresnet_v3",
    "lanczos__srcnn_v3",
    "lanczos__srresnet_v3",
    "wavelet__srcnn_v3",
    "wavelet__srresnet_v3",
]

START_ID = 0
END_ID = 1999

# Device for LPIPS
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# LPIPS network
lpips_fn = lpips.LPIPS(net='alex').to(DEVICE)

def img_to_lpips_tensor(img):
    img = img.astype(np.float32) / 255.0
    img = torch.from_numpy(img).permute(2,0,1).unsqueeze(0)
    return img.to(DEVICE)


def load_rgb_uint8(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def evaluate_folder(combo):

    out_csv = METRIC_DIR / f"hybrid_{combo}.csv"
    rows = []

    print(f"\n=== Evaluating {combo} ===")

    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "psnr", "ssim", "lpips"])

        for idx in tqdm(range(START_ID, END_ID + 1)):

            base = f"pair_{idx:05d}"
            hr_path = HR_DIR / f"{base}_hr.png"
            hybrid_path = HYBRID_DIR / combo / f"{base}.png"

            if not hr_path.exists() or not hybrid_path.exists():
                continue

            hr = load_rgb_uint8(hr_path)
            hy = load_rgb_uint8(hybrid_path)

            if hr is None or hy is None:
                continue

            # PSNR + SSIM
            p = psnr(hr, hy, data_range=255)
            s = ssim(hr, hy, channel_axis=2, data_range=255)

            # LPIPS
            hr_t = img_to_lpips_tensor(hr)
            hy_t = img_to_lpips_tensor(hy)
            l = float(lpips_fn(hy_t, hr_t).mean().cpu())

            writer.writerow([base, p, s, l])
            rows.append((p, s, l))

    # summary row
    if rows:
        arr = np.array(rows)
        return combo, float(arr[:,0].mean()), float(arr[:,1].mean()), float(arr[:,2].mean())

    return combo, None, None, None


def main():
    summary_rows = []

    for combo in HYBRID_COMBOS:
        combo, avg_psnr, avg_ssim, avg_lpips = evaluate_folder(combo)
        summary_rows.append([combo, avg_psnr, avg_ssim, avg_lpips])

    # Save summary
    with open(METRIC_DIR / "fusion_summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "avg_psnr", "avg_ssim", "avg_lpips"])
        writer.writerows(summary_rows)

    print("\n✔ Fusion evaluation completed.")
    print("Summary saved to fusion_summary.csv")


if __name__ == "__main__":
    main()
