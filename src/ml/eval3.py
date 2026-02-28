"""
V3 Evaluator (Structure-Aware Evaluation)

Usage:
    python -m src.ml.eval3 --model srcnn_v3
    python -m src.ml.eval3 --model srresnet_v3
    python -m src.ml.eval3 --model both

This script:
 - Loads checkpoints from: <cfg save_dir>_v3/{best_ssim.pth, best_model.pth}
 - Implements V3 specific logic:
    - SRCNN V3: Pre-upscales LR (Bicubic) -> Model
    - SRResNet V3: Raw LR -> Model
 - Metrics: PSNR, SSIM, LPIPS (alex)
"""

import argparse
import csv
from pathlib import Path
from PIL import Image
import numpy as np
from tqdm import tqdm

import yaml
import torch
import torch.nn as nn
import lpips

from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
import torchvision.transforms.functional as TF

# Import models
try:
    from .models import SRCNN, SRResNet
except Exception:
    from src.models import SRCNN, SRResNet

# -----------------------
# Config / paths
# -----------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
cfg = yaml.safe_load(open(SCRIPT_DIR / "config.yaml"))

# NOTE: Adjust these if your test data is in a different folder
# For V3, we typically expect LR to be 128x128 and HR to be 512x512
LR_DIR = PROJECT_ROOT / "data" / "final_test" / "lr" 
HR_DIR = PROJECT_ROOT / "data" / "final_test" / "hr"

# Fallback to patches if final_test doesn't exist
if not LR_DIR.exists():
    LR_DIR = PROJECT_ROOT / "data" / "patches_512" / "lr"
    HR_DIR = PROJECT_ROOT / "data" / "patches_512" / "hr"

# Results output
OUT_ROOT = PROJECT_ROOT / "results"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# LPIPS Metric (AlexNet backbone is standard for perceptual similarity)
lpips_fn = lpips.LPIPS(net="alex").to(device)


# -----------------------
# Utility functions
# -----------------------
def to_lpips_tensor(img):
    """Convert uint8 numpy image to [-1, 1] tensor for LPIPS"""
    arr = img.astype(np.float32) / 255.0
    if arr.ndim == 2:
        arr = np.expand_dims(arr, -1)
    if arr.shape[2] == 4:
        arr = arr[..., :3]
    if arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    t = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0) * 2.0 - 1.0
    return t.to(device)

def save_pred_image(pred_tensor, save_path):
    """Save model output tensor as PNG"""
    if isinstance(pred_tensor, torch.Tensor):
        t = pred_tensor.detach().cpu()
        if t.ndim == 4: t = t[0]
        
        # Clamp 0-1 (Handling the V3 range safety)
        t = torch.clamp(t, 0.0, 1.0)
        
        np_img = (t.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    else:
        np_img = pred_tensor
    
    Image.fromarray(np_img).save(save_path)

def _strip_module_prefix(state_dict):
    new_state = {}
    for k, v in state_dict.items():
        new_key = k[len("module."):] if k.startswith("module.") else k
        new_state[new_key] = v
    return new_state

def load_checkpoint_into_model(model, ckpt_path):
    print(f"Loading checkpoint: {ckpt_path}")
    state = torch.load(ckpt_path, map_location=device)

    # Unwrap nested dicts if necessary
    if isinstance(state, dict):
        if "model_state" in state:
            state = state["model_state"]
        elif "model" in state:
            state = state["model"]
        elif "state_dict" in state:
            state = state["state_dict"]

    state = _strip_module_prefix(state)
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model


# -----------------------
# Evaluation Loop
# -----------------------
def evaluate_model(model, model_name, out_img_dir, csv_out_path):
    lr_files = sorted(LR_DIR.glob("*.png"))
    if not lr_files:
        print(f"WARNING: No images found in {LR_DIR}")
        return

    rows = []
    print(f"Evaluating {model_name} on {len(lr_files)} images...")
    
    with open(csv_out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "psnr", "ssim", "lpips"])

        for lr_path in tqdm(lr_files, desc=f"Eval {model_name}"):
            name = lr_path.name
            hr_name = name.replace("_lr.png", "_hr.png")
            hr_path = HR_DIR / hr_name
            
            # Flexible HR naming
            if not hr_path.exists():
                 hr_path = HR_DIR / name # try exact match

            if not hr_path.exists():
                continue

            # Load Images
            lr_pil = Image.open(lr_path).convert("RGB")
            hr_pil = Image.open(hr_path).convert("RGB")
            hr_np = np.array(hr_pil)

            # Tensors
            lr_t = TF.to_tensor(lr_pil).unsqueeze(0).to(device)
            hr_t = TF.to_tensor(hr_pil).unsqueeze(0).to(device)

            with torch.no_grad():
                # --- V3 LOGIC BRANCHING ---
                if "srcnn" in model_name.lower():
                    # SRCNN V3: Requires Pre-Upscaling (Bicubic)
                    # We resize LR (128) to match HR (512)
                    lr_up = nn.functional.interpolate(
                        lr_t,
                        size=hr_t.shape[-2:],
                        mode="bicubic",
                        align_corners=False
                    )
                    pred = model(lr_up)
                
                else:
                    # SRResNet V3: Takes LR directly (Upscales internally)
                    pred = model(lr_t)

            # Clamp output to valid range (Crucial for visual quality)
            pred = torch.clamp(pred, 0.0, 1.0)

            # Save Image
            save_name = name.replace("_lr.png", f"_{model_name.lower()}.png")
            if save_name == name: save_name = f"pred_{name}"
            
            save_pred_image(pred, out_img_dir / save_name)

            # Metrics Prep
            pred_np = (pred[0].cpu().permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)

            try:
                # PSNR/SSIM
                p_val = psnr(hr_np, pred_np, data_range=255)
                s_val = ssim(hr_np, pred_np, channel_axis=-1, data_range=255)
                
                # LPIPS (Perceptual)
                sr_lp_t = to_lpips_tensor(pred_np)
                hr_lp_t = to_lpips_tensor(hr_np)
                l_val = float(lpips_fn(sr_lp_t, hr_lp_t).mean().cpu())
            except Exception as e:
                print(f"Metric error on {name}: {e}")
                p_val, s_val, l_val = 0, 0, 1.0

            writer.writerow([name, p_val, s_val, l_val])
            rows.append((p_val, s_val, l_val))

    # Summary
    if rows:
        avg_psnr = np.mean([r[0] for r in rows])
        avg_ssim = np.mean([r[1] for r in rows])
        avg_lpips = np.mean([r[2] for r in rows])
        print(f"[{model_name}] Avg PSNR: {avg_psnr:.2f} | SSIM: {avg_ssim:.4f} | LPIPS: {avg_lpips:.4f}")
    
    print(f"Saved images to: {out_img_dir}")
    print(f"Saved metrics to: {csv_out_path}")


# -----------------------
# Main Execution
# -----------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="both",
        choices=["srresnet_v3", "srcnn_v3", "both"],
        help="Choose which V3 model to evaluate"
    )
    args = parser.parse_args()

    print(f"Evaluating V3 Models... Device: {device}")
    
    # 1. Setup SRResNet V3
    if args.model in ["srresnet_v3", "both"]:
        # Path logic: models/srresnet_v3
        ckpt_dir = PROJECT_ROOT / f"{cfg['srresnet']['save_dir']}_v3"
        # Priority: best_ssim (V3 standard) -> best_model -> best_psnr
        ckpt_path = ckpt_dir / "best_ssim.pth"
        if not ckpt_path.exists(): ckpt_path = ckpt_dir / "best_model.pth"
        if not ckpt_path.exists(): ckpt_path = ckpt_dir / "best_psnr.pth"
        
        if ckpt_path.exists():
            model = SRResNet(
                channels=cfg["srresnet"]["channels"],
                num_blocks=cfg["srresnet"]["n_blocks"],
                scale=cfg["srresnet"]["scale"]
            )
            model = load_checkpoint_into_model(model, ckpt_path)
            
            # Setup Output dirs
            out_dir = OUT_ROOT / "srresnet_v3"
            (out_dir / "images").mkdir(parents=True, exist_ok=True)
            
            evaluate_model(model, "SRResNet_V3", out_dir / "images", out_dir / "metrics.csv")
        else:
            print(f"Skipping SRResNet V3: No checkpoint found in {ckpt_dir}")

    # 2. Setup SRCNN V3
    if args.model in ["srcnn_v3", "both"]:
        # Path logic: models/srcnn_v3
        ckpt_dir = PROJECT_ROOT / f"{cfg['srcnn']['save_dir']}_v3"
        # Priority: best_ssim (V3 standard) -> best_model -> best_psnr
        ckpt_path = ckpt_dir / "best_ssim.pth"
        if not ckpt_path.exists(): ckpt_path = ckpt_dir / "best_model.pth"
        if not ckpt_path.exists(): ckpt_path = ckpt_dir / "best_psnr.pth"

        if ckpt_path.exists():
            model = SRCNN()
            model = load_checkpoint_into_model(model, ckpt_path)
            
            # Setup Output dirs
            out_dir = OUT_ROOT / "srcnn_v3"
            (out_dir / "images").mkdir(parents=True, exist_ok=True)
            
            evaluate_model(model, "SRCNN_V3", out_dir / "images", out_dir / "metrics.csv")
        else:
            print(f"Skipping SRCNN V3: No checkpoint found in {ckpt_dir}")

    print("\nEvaluation Complete.")