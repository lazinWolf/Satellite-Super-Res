"""
V2 evaluator (identical to original eval.py behaviour, but uses *_v2 checkpoints)

Usage (from project root):
    python -m src.ml.eval2 --model srcnn_v2
    python -m src.ml.eval2 --model srresnet_v2
    python -m src.ml.eval2 --model both   # default

This script:
 - Loads checkpoints from: <cfg save_dir>_v2/{finetuned.pth, best_psnr.pth, best.pth}
 - Expects dataset layout:
     data/patches_512/lr
     data/patches_512/hr
 - Writes:
     results/srcnn_v2/
     results/srresnet_v2/
 - Metrics: PSNR, SSIM, LPIPS (alex)
 - Image naming pattern preserved from original script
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

# try import same way original eval used; fallback to other common package imports
try:
    # original used a relative import; keep that first
    from .models import SRCNN, SRResNet
except Exception:
    try:
        # if running as a script from project root
        from ..models import SRCNN, SRResNet
    except Exception:
        # absolute import fallback (if package exposes exports)
        from src.models import SRCNN, SRResNet


# -----------------------
# Config / paths
# -----------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
cfg = yaml.safe_load(open(SCRIPT_DIR / "config.yaml"))

# dataset paths (reference structure)
LR_DIR = PROJECT_ROOT / "data" / "patches_512" / "lr"
HR_DIR = PROJECT_ROOT / "data" / "patches_512" / "hr"

# results root (we'll create per-model v2 directories)
OUT_ROOT = PROJECT_ROOT / "results"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

# device / LPIPS setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
lpips_fn = lpips.LPIPS(net="alex").to(device)


# -----------------------
# utility functions
# -----------------------
def to_lpips_tensor(img):
    """
    img: uint8 HxW or HxWxC numpy array
    returns: tensor [1,3,H,W] in [-1,1] on the evaluation device
    Mirrors the reference conversion.
    """
    arr = img.astype(np.float32) / 255.0
    if arr.ndim == 2:
        arr = np.expand_dims(arr, -1)
    if arr.shape[2] == 4:
        arr = arr[..., :3]
    # ensure 3 channels
    if arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    t = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0) * 2.0 - 1.0
    return t.to(device)


def save_pred_image(pred_tensor, save_path):
    """
    pred_tensor: torch tensor [1,3,H,W] or [3,H,W] in [0,1] or [-1,1]
    Saves uint8 RGB PNG to save_path.
    """
    if isinstance(pred_tensor, torch.Tensor):
        t = pred_tensor.detach().cpu()
        if t.ndim == 4:
            t = t[0]
        # Convert from [-1,1] if needed
        if t.min() < 0.0 or t.max() > 1.0:
            # assume in [-1,1]
            t = (t + 1.0) / 2.0
        np_img = (torch.clamp(t, 0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    else:
        # assume already numpy HxWxC uint8
        np_img = pred_tensor
    Image.fromarray(np_img).save(save_path)


def _strip_module_prefix(state_dict):
    new_state = {}
    for k, v in state_dict.items():
        new_key = k[len("module."):] if k.startswith("module.") else k
        new_state[new_key] = v
    return new_state


# safe load function (same logic as original eval)
def load_checkpoint_into_model(model, ckpt_path):
    state = torch.load(ckpt_path, map_location=device)

    # --- CASE 1: training wrapper checkpoint ---
    if isinstance(state, dict) and "model_state" in state:
        state = state["model_state"]

    # --- CASE 2: checkpoint contains state_dict inside ---
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    # strip DataParallel prefixes if present
    if isinstance(state, dict):
        state = _strip_module_prefix(state)

    # finally load
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model


# -----------------------
# Evaluation loop (shared, identical to original)
# -----------------------
def evaluate_model(model, model_name, out_img_dir, csv_out_path):
    lr_files = sorted(LR_DIR.glob("*.png"))
    if not lr_files:
        raise SystemExit(f"No LR files found in {LR_DIR}")

    rows = []
    with open(csv_out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["patch", "psnr", "ssim", "lpips"])

        for lr_path in tqdm(lr_files, desc=f"Eval {model_name}"):
            name = lr_path.name
            # find HR counterpart
            hr_name = name.replace("_lr.png", "_hr.png")
            hr_path = HR_DIR / hr_name
            if not hr_path.exists():
                hr_path = HR_DIR / name.replace("_lr.png", ".png")
                if not hr_path.exists():
                    # no matching HR found; skip
                    continue

            # load images as numpy arrays (uint8)
            lr_pil = Image.open(lr_path).convert("RGB")
            hr_pil = Image.open(hr_path).convert("RGB")
            lr_np = np.array(lr_pil)
            hr_np = np.array(hr_pil)

            # model input tensors
            lr_t = TF.to_tensor(lr_pil).unsqueeze(0).to(device)  # [1,3,H,W], [0,1]
            hr_t = TF.to_tensor(hr_pil).unsqueeze(0).to(device)

            with torch.no_grad():
                if model_name.lower().startswith("srcnn"):
                    # upsample LR to HR size first (bicubic)
                    lr_up = nn.functional.interpolate(
                        lr_t,
                        size=hr_t.shape[-2:],
                        mode="bicubic",
                        align_corners=False
                    )
                    pred = model(lr_up)
                else:
                    # SRResNet expects LR input and outputs HR sized image (assumption from your model)
                    pred = model(lr_t)

            # save predicted image
            save_name = name.replace("_lr.png", f"_{model_name.lower()}.png")
            save_path = out_img_dir / save_name
            save_pred_image(pred, save_path)

            # Convert pred to numpy uint8 HxWxC for metrics (ensure shape & dtype)
            if isinstance(pred, torch.Tensor):
                p_tensor = pred.detach().cpu()
                if p_tensor.ndim == 4:
                    p_tensor = p_tensor[0]
                # convert from [-1,1] if needed
                if p_tensor.min() < 0.0 or p_tensor.max() > 1.0:
                    p_tensor = (p_tensor + 1.0) / 2.0
                pred_np = (torch.clamp(p_tensor, 0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
            else:
                pred_np = pred

            # compute PSNR / SSIM (guard exceptions)
            try:
                p_val = psnr(hr_np, pred_np, data_range=255)
                s_val = ssim(hr_np, pred_np, channel_axis=-1, data_range=255)
            except Exception:
                p_val, s_val = None, None

            # LPIPS
            sr_t = to_lpips_tensor(pred_np)
            hr_lp_t = to_lpips_tensor(hr_np)
            l_val = float(lpips_fn(sr_t, hr_lp_t).mean().cpu())

            writer.writerow([name, p_val, s_val, l_val])
            rows.append((p_val, s_val, l_val))

    # compute averages similar to reference (skip None entries)
    valid_rows = [r for r in rows if r[0] is not None]
    if valid_rows:
        avg_psnr = np.mean([r[0] for r in valid_rows])
        avg_ssim = np.mean([r[1] for r in valid_rows])
        avg_lpips = np.mean([r[2] for r in valid_rows])
    else:
        avg_psnr = float("nan")
        avg_ssim = float("nan")
        avg_lpips = float("nan")

    print(f"Average PSNR: {avg_psnr:.2f} dB | SSIM: {avg_ssim:.4f} | LPIPS: {avg_lpips:.4f}")
    print(f"Metrics written to {csv_out_path}")
    print(f"Images written to {out_img_dir}")


# -----------------------
# Run evaluations (V2 checkpoints)
# -----------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="both",
        choices=["srresnet_v2", "srcnn_v2", "both"],
        help="Choose which V2 model to evaluate"
    )
    args = parser.parse_args()

    print("LPIPS model loaded (alex). Device:", device)

    # instantiate models (unloaded)
    srresnet = SRResNet(
        channels=cfg["srresnet"]["channels"],
        num_blocks=cfg["srresnet"]["n_blocks"],
        scale=cfg["srresnet"]["scale"]
    )
    srcnn = SRCNN()

    # v2 checkpoint candidates (same fallback logic as original)
    srresnet_ckpt = PROJECT_ROOT / f"{cfg['srresnet']['save_dir']}_v2" / "finetuned.pth"
    if not srresnet_ckpt.exists():
        srresnet_ckpt = PROJECT_ROOT / f"{cfg['srresnet']['save_dir']}_v2" / "best_psnr.pth"
    if not srresnet_ckpt.exists():
        # don't raise here; we will skip if user didn't ask for this model
        srresnet_ckpt = None

    srcnn_ckpt = PROJECT_ROOT / f"{cfg['srcnn']['save_dir']}_v2" / "best_psnr.pth"
    if not srcnn_ckpt.exists():
        srcnn_ckpt = None

    # Prepare outputs
    SRRESNET_OUT = OUT_ROOT / "srresnet_v2"
    SRCNN_OUT = OUT_ROOT / "srcnn_v2"
    SRRESNET_IMG_DIR = SRRESNET_OUT / "images"
    SRCNN_IMG_DIR = SRCNN_OUT / "images"

    SRRESNET_OUT.mkdir(parents=True, exist_ok=True)
    SRCNN_OUT.mkdir(parents=True, exist_ok=True)
    SRRESNET_IMG_DIR.mkdir(parents=True, exist_ok=True)
    SRCNN_IMG_DIR.mkdir(parents=True, exist_ok=True)

    SRRESNET_CSV = SRRESNET_OUT / "metrics.csv"
    SRCNN_CSV = SRCNN_OUT / "metrics.csv"

    # Load & evaluate based on user selection
    if args.model in ["srresnet_v2", "both"]:
        if srresnet_ckpt is None:
            print("SRResNet V2 checkpoint not found; skipping SRResNet_V2.")
        else:
            srresnet = load_checkpoint_into_model(srresnet, srresnet_ckpt)
            evaluate_model(srresnet, "SRResNet", SRRESNET_IMG_DIR, SRRESNET_CSV)

    if args.model in ["srcnn_v2", "both"]:
        if srcnn_ckpt is None:
            print("SRCNN V2 checkpoint not found; skipping SRCNN_V2.")
        else:
            srcnn = load_checkpoint_into_model(srcnn, srcnn_ckpt)
            evaluate_model(srcnn, "SRCNN", SRCNN_IMG_DIR, SRCNN_CSV)

    print("\nDONE evaluating selected V2 models.")
