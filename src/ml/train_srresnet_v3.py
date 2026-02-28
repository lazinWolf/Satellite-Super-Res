"""
SRResNet V3: The "Ghost Killer" Edition.
1. Uses SSIM Loss (80%) + L1 Loss (20%) to fix misalignment blur/ghosting.
2. Uses Pre-Patched Data for 10x speedup.
3. Explicit Weight Init to prevent Black/White output start.
"""
import time
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from pathlib import Path
from tqdm import tqdm
import pandas as pd
from PIL import Image
import torchvision.transforms.functional as TF
import math

# Imports
from .models import SRResNet
from .loss import SSIMLoss # Must exist in src/ml/loss.py
from .utils_checkpoint import save_checkpoint, find_latest_checkpoint, load_checkpoint, save_best

torch.backends.cudnn.benchmark = True

# --- Simple Dataset for Pre-Patched Images ---
class PrePatchedDataset(Dataset):
    def __init__(self, csv_path):
        self.df = pd.read_csv(str(csv_path))
        self.cache = {} # RAM Cache
        print(f"Caching {len(self.df)} LR images to RAM (Safe size: ~1GB)...")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # 1. Check RAM Cache for LR
        if idx in self.cache:
            lr_t = self.cache[idx]
        else:
            # Load and Cache
            row = self.df.iloc[idx]
            lr = Image.open(row["lr"]).convert("RGB")
            lr_t = TF.to_tensor(lr)
            self.cache[idx] = lr_t
            
        # 2. Always load HR from disk (Too big for RAM usually)
        row = self.df.iloc[idx]
        hr = Image.open(row["hr"]).convert("RGB")
        hr_t = TF.to_tensor(hr)
        
        return lr_t, hr_t

# --- Full Dataset for Validation ---
class FullDataset(Dataset):
    def __init__(self, csv_path):
        self.df = pd.read_csv(str(csv_path))
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        lr = Image.open(row["lr"]).convert("RGB")
        hr = Image.open(row["hr"]).convert("RGB")
        return TF.to_tensor(lr), TF.to_tensor(hr)

def main():
    SCRIPT_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = SCRIPT_DIR.parents[1]
    cfg = yaml.safe_load(open(SCRIPT_DIR / "config.yaml"))

    # --- 1. SETUP ---
    base_save = Path(cfg["srresnet"]["save_dir"])
    save_dir = PROJECT_ROOT / f"{str(base_save)}_v3"
    save_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"-> Output: {save_dir}")
    print(f"-> Device: {device}")

    # --- 2. DATA (Using Pre-Patched) ---
    train_csv = PROJECT_ROOT / cfg["patch_csv"]
    val_csv = PROJECT_ROOT / cfg["val_csv"]

    print(f"Loading patches from: {train_csv}")
    train_ds = PrePatchedDataset(train_csv)
    val_ds = FullDataset(val_csv)

    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["srresnet"]["batch_size"]),
        shuffle=True,
        num_workers=int(cfg["num_workers"]),
        pin_memory=True,
        persistent_workers=(int(cfg["num_workers"]) > 0)
    )
    
    val_loader = DataLoader(
        val_ds,
        batch_size=1, 
        shuffle=False, 
        num_workers=2,
        pin_memory=True
    )

    # --- 3. MODEL ---
    model = SRResNet(
        channels=int(cfg["srresnet"]["channels"]),
        num_blocks=int(cfg["srresnet"]["n_blocks"]),
        scale=int(cfg["srresnet"]["scale"])
    ).to(device)

    # Kaiming Init (Crucial for ResNet stability)
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight.data, mode='fan_out', nonlinearity='relu')
            if m.bias is not None: m.bias.data.zero_()
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)

    # --- 4. OPTIMIZER & LOSS ---
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["srresnet"]["lr"]))
    
    # MIXED LOSS (Structure + Color)
    crit_l1 = nn.L1Loss()
    crit_ssim = SSIMLoss()

    # --- 5. RESUME ---
    start_epoch = 0
    latest = find_latest_checkpoint(str(save_dir))
    if latest:
        print(f"Resuming: {latest}")
        start_iter, _ = load_checkpoint(latest, model, opt, None, device)
        start_epoch = start_iter // len(train_loader)

    # --- 6. LOOP ---
    epochs = int(cfg["srresnet"]["epochs"])
    best_ssim = 0.0

    print(f"\n=== SRResNet V3 (SSIM-Guided) ===")
    
    for epoch in range(start_epoch, epochs):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}", dynamic_ncols=True)
        epoch_loss = 0

        for lr, hr in pbar:
            lr = lr.to(device, non_blocking=True)
            hr = hr.to(device, non_blocking=True)

            opt.zero_grad()
            
            # SRResNet handles upscaling internally
            sr = model(lr)

            # Combined Loss: 
            # 80% SSIM (Fixes Ghosting/Blur)
            # 20% L1 (Fixes Color accuracy)
            loss_ssim = crit_ssim(sr, hr)
            loss_l1 = crit_l1(sr, hr)
            
            loss = (0.8 * loss_ssim) + (0.2 * loss_l1)

            loss.backward()
            opt.step()
            
            epoch_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        # --- VALIDATION ---
        print(f"Validating Epoch {epoch}...")
        model.eval()
        avg_ssim = 0
        avg_psnr = 0
        n_val = 0

        with torch.no_grad():
            for lr, hr in val_loader:
                lr = lr.to(device)
                hr = hr.to(device)
                
                sr = model(lr).clamp(0.0, 1.0)
                
                # Metrics
                metric_ssim = 1 - crit_ssim(sr, hr).item()
                mse = nn.MSELoss()(sr, hr).item()
                psnr = 10 * math.log10(1.0 / max(mse, 1e-10))
                
                avg_ssim += metric_ssim
                avg_psnr += psnr
                n_val += 1
        
        avg_ssim /= n_val
        avg_psnr /= n_val
        
        print(f"--> Results: SSIM {avg_ssim:.4f} | PSNR {avg_psnr:.2f} dB")

        # Save Best (Track SSIM)
        if avg_ssim > best_ssim:
            best_ssim = avg_ssim
            save_best({"model": model.state_dict(), "ssim": best_ssim}, str(save_dir), name="best_ssim.pth")
            print("✓ New Best Visual Model")

        save_checkpoint({
            "iter_count": (epoch + 1) * len(train_loader),
            "model_state": model.state_dict(),
            "opt_state": opt.state_dict()
        }, str(save_dir), epoch)

if __name__ == "__main__":
    main()