# src/ml/train_srresnet_v2.py
"""
SRResNet Training V2 (Stable & Optimized).
- Fixes range issues (0-1 clamping).
- Implements Gradient Accumulation (virtual batch size).
- Adds Weight Initialization (prevents convergence failure).
- Uses GPU-based PSNR for speed and accuracy.
"""
import time
import yaml
import torch
import math
from torch.utils.data import DataLoader
from torch import nn
from pathlib import Path
from tqdm import tqdm
import numpy as np

from .models import SRResNet
from .dataset import PatchDataset, CSVFullDataset
from .utils_checkpoint import save_checkpoint, find_latest_checkpoint, load_checkpoint, save_best

# Enable CuDNN benchmark for fixed-size patches (faster)
torch.backends.cudnn.benchmark = True

def weights_init_kaiming(m):
    """Initialize weights to prevent 'Black Image' starting state."""
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
    elif classname.find('Linear') != -1:
        nn.init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0.0)

def main():
    SCRIPT_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = SCRIPT_DIR.parents[1]
    cfg = yaml.safe_load(open(SCRIPT_DIR / "config.yaml"))

    # --- PATHS (V2) ---
    csv_dir = PROJECT_ROOT / Path(cfg["csv_dir"])
    train_csv = csv_dir / "train.csv"
    val_csv = csv_dir / "val.csv"
    
    # Force new directory
    base_save = Path(cfg["srresnet"]["save_dir"])
    save_dir = PROJECT_ROOT / f"{str(base_save)}_v2"
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"-> SRResNet models will be saved to: {save_dir}")

    # --- DEVICE ---
    requested = str(cfg.get("device", "cuda"))
    device = torch.device(requested if (requested.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    print(f"Using device: {device}")

    # --- DATASETS ---
    num_workers = int(cfg.get("num_workers", 0))
    pin_memory = True if device.type == "cuda" else False
    
    # 1. Train on Patches (Standard for ResNet)
    train_ds = PatchDataset(train_csv,
                            lr_patch=int(cfg["srresnet"]["lr_patch"]),
                            scale=int(cfg["srresnet"]["scale"]),
                            train=True)
    
    # 2. Validate on Full Images
    val_ds = CSVFullDataset(val_csv, train=False)

    batch_size = int(cfg["srresnet"]["batch_size"])
    train_loader = DataLoader(train_ds,
                              batch_size=batch_size,
                              shuffle=True,
                              num_workers=num_workers,
                              pin_memory=pin_memory,
                              persistent_workers=(num_workers > 0))

    val_loader = DataLoader(val_ds,
                            batch_size=1, # Validate 1 image at a time
                            shuffle=False,
                            num_workers=num_workers,
                            pin_memory=pin_memory)

    # --- MODEL & SETUP ---
    model = SRResNet(channels=int(cfg["srresnet"]["channels"]),
                     num_blocks=int(cfg["srresnet"]["n_blocks"]),
                     scale=int(cfg["srresnet"]["scale"])).to(device)
    
    # Initialize weights immediately
    model.apply(weights_init_kaiming)

    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["srresnet"]["lr"]))
    crit = nn.L1Loss() # L1 is better for SR than MSE (sharper results)

    # AMP Scaler
    try:
        scaler = torch.amp.GradScaler(device_type="cuda") if device.type == "cuda" else None
    except Exception:
        scaler = None

    # --- RESUME LOGIC ---
    latest = find_latest_checkpoint(str(save_dir))
    start_iter = 0
    best_psnr = 0.0
    
    if latest:
        print(f"Found checkpoint: {latest}")
        start_iter, best_psnr = load_checkpoint(latest, model, opt, scaler, map_location=device)
        print(f"Resumed from iter {start_iter} (Best PSNR: {best_psnr:.2f})")
    else:
        print("Starting FRESH SRResNet training.")

    # --- TRAINING LOOP ---
    total_iters = int(cfg["srresnet"]["total_iters"])
    checkpoint_interval = int(cfg.get("checkpoint_interval", 1000))
    val_interval = int(cfg["srresnet"]["val_every_iters"])
    grad_accum_steps = int(cfg["srresnet"].get("grad_accum_steps", 1))

    iter_count = start_iter
    
    # Global progress bar
    pbar = tqdm(total=total_iters, initial=start_iter, desc="SRResNet Training", dynamic_ncols=True)
    
    model.train()
    opt.zero_grad()
    
    # Infinite loop over loader until total_iters is reached
    while iter_count < total_iters:
        for lr_patch, hr_patch in train_loader:
            if iter_count >= total_iters:
                break
            
            # Move to device
            lr_patch = lr_patch.to(device, non_blocking=pin_memory)
            hr_patch = hr_patch.to(device, non_blocking=pin_memory)

            # AMP Forward
            device_type = "cuda" if device.type == "cuda" else "cpu"
            with torch.amp.autocast(device_type=device_type):
                sr = model(lr_patch)
                # Normalize loss by accumulation steps
                loss = crit(sr, hr_patch) / grad_accum_steps

            # Backward
            if scaler is not None:
                scaler.scale(loss).backward()
                
                # Step only after N batches
                if (iter_count + 1) % grad_accum_steps == 0:
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad()
            else:
                loss.backward()
                if (iter_count + 1) % grad_accum_steps == 0:
                    opt.step()
                    opt.zero_grad()

            iter_count += 1
            pbar.update(1)

            # --- VALIDATION ---
            if iter_count % val_interval == 0:
                model.eval()
                val_psnrs = []
                print(f"\n[Iter {iter_count}] Running Validation...")
                
                with torch.no_grad():
                    for lr_full, hr_full in tqdm(val_loader, desc="Validating", leave=False):
                        lr_full = lr_full.to(device, non_blocking=pin_memory)
                        hr_full = hr_full.to(device, non_blocking=pin_memory)
                        
                        with torch.amp.autocast(device_type=device_type):
                            sr_full = model(lr_full)
                        
                        # CRITICAL FIX: Clamp to 0-1 range
                        sr_full = sr_full.clamp(0.0, 1.0)
                        
                        # Calculate PSNR (on GPU for speed)
                        mse = nn.MSELoss()(sr_full, hr_full).item()
                        if mse == 0:
                            val_psnrs.append(100.0)
                        else:
                            psnr = 10 * math.log10(1.0 / mse)
                            val_psnrs.append(psnr)
                
                mean_psnr = np.mean(val_psnrs) if len(val_psnrs) > 0 else 0.0
                print(f"--> Validation PSNR: {mean_psnr:.4f} dB")
                
                if mean_psnr > best_psnr:
                    best_psnr = mean_psnr
                    state = {
                        "iter_count": iter_count,
                        "model_state": model.state_dict(),
                        "opt_state": opt.state_dict(),
                        "best_psnr": best_psnr
                    }
                    save_best(state, str(save_dir), name="best_psnr.pth")
                    print(f"✓ New Best SRResNet Saved!")
                
                model.train() # Switch back to train mode

            # Checkpoint
            if iter_count % checkpoint_interval == 0:
                save_checkpoint({
                    "iter_count": iter_count,
                    "model_state": model.state_dict(),
                    "opt_state": opt.state_dict(),
                    "best_psnr": best_psnr,
                }, str(save_dir), iter_count)

    pbar.close()
    print("SRResNet Training Finished.")

if __name__ == "__main__":
    main()