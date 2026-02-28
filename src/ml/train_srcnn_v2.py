"""
SRCNN Trainer V2 (Clean Start)
- Automatically saves to a new directory (models/srcnn_v2) to preserve old models.
- Includes proper PSNR calculation to debug 'ghostly' outputs.
- Ensures 0-1 range enforcement.
"""
import time
import collections
import yaml
import torch
import math
from torch.utils.data import DataLoader
from torch import nn
from pathlib import Path
from tqdm import tqdm
import numpy as np

from .models import SRCNN
from .dataset import CSVFullDataset
from .utils_checkpoint import save_checkpoint, find_latest_checkpoint, load_checkpoint, save_best

torch.backends.cudnn.benchmark = True

def main():
    SCRIPT_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = SCRIPT_DIR.parents[1]
    cfg = yaml.safe_load(open(SCRIPT_DIR / "config.yaml"))

    # --- PATH SETUP (NEW DIRECTORY) ---
    csv_dir = PROJECT_ROOT / Path(cfg["csv_dir"])
    train_csv = csv_dir / "train.csv"
    val_csv = csv_dir / "val.csv"
    
    # Force a new save directory to avoid overwriting old model
    base_save_dir = Path(cfg["srcnn"]["save_dir"])
    save_dir = PROJECT_ROOT / f"{str(base_save_dir)}_v2"
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"-> Model will be saved to: {save_dir}")

    # --- DEVICE ---
    requested = cfg.get("device", "cuda")
    device = torch.device(requested if (requested.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    print(f"Using device: {device}")

    # --- DATA LOADERS ---
    num_workers = int(cfg.get("num_workers", 0))
    pin_memory = True if device.type == "cuda" else False
    persistent = True if num_workers > 0 else False

    train_ds = CSVFullDataset(train_csv, train=True)
    val_ds = CSVFullDataset(val_csv, train=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["srcnn"].get("batch_size", 32)),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=1, # Validate 1 image at a time for accurate PSNR
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
    )

    # --- MODEL & OPTIMIZER ---
    model = SRCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["srcnn"]["lr"]))
    crit = nn.MSELoss()

    # AMP Scaler
    try:
        scaler = torch.amp.GradScaler(device_type="cuda") if device.type == "cuda" else None
    except Exception:
        scaler = None

    # --- RESUME LOGIC ---
    latest = find_latest_checkpoint(str(save_dir))
    iter_count = 0
    if latest:
        print(f"Found existing checkpoint in V2 folder: {latest}")
        iter_count, _ = load_checkpoint(latest, model, opt, scaler, map_location=device)
        print(f"Resuming from iter {iter_count}")
    else:
        print("Starting FRESH training (Iter 0)")

    # --- TRAINING LOOP ---
    epochs = int(cfg["srcnn"].get("epochs", 20))
    checkpoint_interval = int(cfg.get("checkpoint_interval", 1000))
    simple_mode = bool(cfg["srcnn"].get("simple_mode", False))
    
    best_psnr = 0.0

    print(f"\n=== Starting SRCNN V2 Training for {epochs} Epochs ===")

    for epoch in range(epochs):
        model.train()
        epoch_start = time.time()
        
        # Training progress bar
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}", dynamic_ncols=True)
        
        for lr_t, hr in pbar:
            # SRCNN requires Upsampled Input
            lr_up = nn.functional.interpolate(lr_t, size=hr.shape[-2:], mode="bilinear", align_corners=False)
            
            # Move to device
            lr_up = lr_up.to(device, non_blocking=pin_memory)
            hr = hr.to(device, non_blocking=pin_memory)

            opt.zero_grad()
            
            device_type = "cuda" if device.type == "cuda" else "cpu"
            with torch.amp.autocast(device_type=device_type):
                sr = model(lr_up)
                loss = crit(sr, hr)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()

            iter_count += 1
            pbar.set_postfix({"loss": f"{loss.item():.6f}"})

            # Save Checkpoint
            if iter_count % checkpoint_interval == 0:
                save_checkpoint({
                    "iter_count": iter_count,
                    "model_state": model.state_dict(),
                    "opt_state": opt.state_dict()
                }, str(save_dir), iter_count)

        # --- VALIDATION (End of Epoch) ---
        print(f"\nValidating Epoch {epoch}...")
        model.eval()
        psnr_list = []
        
        with torch.no_grad():
            for lr_t, hr in val_loader:
                lr_up = nn.functional.interpolate(lr_t, size=hr.shape[-2:], mode="bilinear", align_corners=False)
                lr_up = lr_up.to(device, non_blocking=pin_memory)
                hr = hr.to(device, non_blocking=pin_memory)
                
                with torch.amp.autocast(device_type=device_type):
                    sr = model(lr_up)
                
                # IMPORTANT: Clamp output to 0-1 to fix "ghostly" values
                sr = sr.clamp(0.0, 1.0)
                
                # Calculate PSNR
                mse = nn.MSELoss()(sr, hr).item()
                if mse == 0:
                    psnr_list.append(100.0)
                else:
                    psnr = 10 * math.log10(1.0 / mse)
                    psnr_list.append(psnr)

        avg_psnr = sum(psnr_list) / len(psnr_list) if psnr_list else 0.0
        print(f"--> Epoch {epoch} PSNR: {avg_psnr:.2f} dB")

        if avg_psnr > best_psnr:
            best_psnr = avg_psnr
            save_best({
                "model_state": model.state_dict(),
                "opt_state": opt.state_dict(),
                "best_psnr": best_psnr
            }, str(save_dir), name="best_psnr.pth")
            print(f"✓ New Best Model Saved!")

    print("\nTraining Finished.")

if __name__ == "__main__":
    main()