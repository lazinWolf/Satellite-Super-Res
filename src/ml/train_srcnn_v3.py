"""
SRCNN Training V3 (Structure-Aware & Pre-Upscaling).

Key Features:
1. In-Loop Upscaling: Takes 128x128 LR, upscales to 512x512 via Bicubic, then feeds to SRCNN.
2. Structure Loss: Uses 80% SSIM + 20% L1 to fix "ghosting" and misalignment blur.
3. Safe Range: Explicit clamping to 0-1 to prevent washed-out colors.
4. Auto-Scheduler: Reduces LR when learning stalls.
"""

import time
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm
import math

# --- IMPORTS ---
from .models import SRCNN
from .dataset import CSVFullDataset
from .loss import SSIMLoss  
from .utils_checkpoint import save_checkpoint, find_latest_checkpoint, load_checkpoint, save_best

# Optimize for fixed input sizes
torch.backends.cudnn.benchmark = True

def main():
    SCRIPT_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = SCRIPT_DIR.parents[1]
    cfg = yaml.safe_load(open(SCRIPT_DIR / "config.yaml"))

    # --- 1. SETUP & PATHS ---
    # Automatically create a new v3 directory
    base_save_dir = Path(cfg["srcnn"]["save_dir"])
    save_dir = PROJECT_ROOT / f"{str(base_save_dir)}_v3"
    save_dir.mkdir(parents=True, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"-> Model Output: {save_dir}")
    print(f"-> Device: {device}")

    # --- 2. DATA LOADERS ---
    # We load RAW images (LR=128, HR=512). We will upscale in the loop.
    csv_dir = PROJECT_ROOT / cfg["csv_dir"]
    train_ds = CSVFullDataset(csv_dir / "train.csv", train=True)
    val_ds = CSVFullDataset(csv_dir / "val.csv", train=False)

    num_workers = int(cfg.get("num_workers", 4))
    
    train_loader = DataLoader(
        train_ds, 
        batch_size=int(cfg["srcnn"]["batch_size"]), 
        shuffle=True, 
        num_workers=num_workers, 
        pin_memory=True, 
        persistent_workers=(num_workers > 0)
    )
    
    val_loader = DataLoader(
        val_ds, 
        batch_size=1, # Validate 1 by 1 for accurate metrics
        shuffle=False, 
        num_workers=num_workers, 
        pin_memory=True
    )

    # --- 3. MODEL INITIALIZATION ---
    model = SRCNN().to(device)
    
    # Critical: Kaiming Init prevents the "Black Image" start
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight.data, mode='fan_out', nonlinearity='relu')
            if m.bias is not None: m.bias.data.zero_()

    # --- 4. OPTIMIZER, SCHEDULER, LOSS ---
    # Start with 1e-4. Scheduler will drop it to 1e-5 if stuck.
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2, verbose=True
    )

    # Composite Loss
    crit_l1 = nn.L1Loss()
    crit_ssim = SSIMLoss()

    # --- 5. RESUME LOGIC ---
    start_epoch = 0
    latest = find_latest_checkpoint(str(save_dir))
    if latest:
        print(f"Resuming from: {latest}")
        start_iter, _ = load_checkpoint(latest, model, optimizer, None, device)
        start_epoch = start_iter // len(train_loader)
    else:
        print("Starting FRESH V3 Training")

    # --- 6. TRAINING LOOP ---
    epochs = int(cfg["srcnn"]["epochs"])
    best_ssim = 0.0
    
    print(f"\n=== Starting SRCNN V3 (Structure-Aware) ===")
    
    for epoch in range(start_epoch, epochs):
        model.train()
        epoch_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}", dynamic_ncols=True)

        for lr_raw, hr_img in pbar:
            lr_raw = lr_raw.to(device, non_blocking=True)
            hr_img = hr_img.to(device, non_blocking=True)

            # --- A. PRE-UPSCALE ---
            # SRCNN requires input_size == output_size.
            # We explicitly upscale LR (128) -> Bicubic (512) here.
            with torch.no_grad():
                lr_upscaled = F.interpolate(
                    lr_raw, 
                    size=hr_img.shape[-2:], 
                    mode='bicubic', 
                    align_corners=False
                )

            # --- B. FORWARD ---
            optimizer.zero_grad()
            
            # Model refines the blurry bicubic image
            sr = model(lr_upscaled)

            # --- C. LOSS ---
            # 20% Color Accuracy (L1) + 80% Structure Accuracy (SSIM)
            loss_l1 = crit_l1(sr, hr_img)
            loss_ssim = crit_ssim(sr, hr_img)
            
            loss = (0.2 * loss_l1) + (0.8 * loss_ssim)

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        # Update Learning Rate based on loss
        avg_train_loss = epoch_loss / len(train_loader)
        scheduler.step(avg_train_loss)

        # --- 7. VALIDATION ---
        print(f"Validating Epoch {epoch}...")
        model.eval()
        total_ssim = 0.0
        total_psnr = 0.0
        n_val = 0
        
        with torch.no_grad():
            for lr_raw, hr in val_loader:
                lr_raw = lr_raw.to(device)
                hr = hr.to(device)
                
                # Upscale for validation
                lr_upscaled = F.interpolate(
                    lr_raw, 
                    size=hr.shape[-2:], 
                    mode='bicubic', 
                    align_corners=False
                )
                
                # Inference + Clamp
                sr = model(lr_upscaled)
                sr = sr.clamp(0.0, 1.0) # Fixes "Washed Out" / "Ghostly" values
                
                # Metric: SSIM (Target: > 0.60)
                metric_ssim = 1 - crit_ssim(sr, hr).item()
                
                # Metric: PSNR (Target: > 22 dB)
                mse = nn.MSELoss()(sr, hr).item()
                psnr = 10 * math.log10(1.0 / max(mse, 1e-10))
                
                total_ssim += metric_ssim
                total_psnr += psnr
                n_val += 1
        
        avg_ssim = total_ssim / n_val
        avg_psnr = total_psnr / n_val
        
        print(f"--> Epoch {epoch} Results | SSIM: {avg_ssim:.4f} | PSNR: {avg_psnr:.2f} dB")

        # Save Best Model (Tracking SSIM as priority)
        if avg_ssim > best_ssim:
            best_ssim = avg_ssim
            save_best({
                "model_state": model.state_dict(),
                "opt_state": optimizer.state_dict(),
                "ssim": best_ssim
            }, str(save_dir), name="best_ssim.pth")
            print("✓ New Best Model (Visual Quality) Saved")

        # Regular Checkpoint
        save_checkpoint({
            "iter_count": (epoch + 1) * len(train_loader),
            "model_state": model.state_dict(),
            "opt_state": optimizer.state_dict()
        }, str(save_dir), epoch)

if __name__ == "__main__":
    main()