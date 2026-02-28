# src/ml/train_srresnet.py
"""
Optimized SRResNet training (low-noise, performance-focused).
Kept simple: resume, checkpoints, validation, fine-tune preserved.
"""
import time
import yaml
import torch
from torch.utils.data import DataLoader
from torch import nn
from pathlib import Path
from tqdm import tqdm
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr

from .models import SRResNet
from .dataset import PatchDataset, CSVFullDataset
from .utils_checkpoint import save_checkpoint, find_latest_checkpoint, load_checkpoint, save_best

# small perf flags
torch.backends.cudnn.benchmark = True


def main():
    SCRIPT_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = SCRIPT_DIR.parents[1]
    cfg = yaml.safe_load(open(SCRIPT_DIR / "config.yaml"))

    # paths
    csv_dir = PROJECT_ROOT / Path(cfg["csv_dir"])
    train_csv = csv_dir / "train.csv"
    val_csv = csv_dir / "val.csv"
    save_dir = PROJECT_ROOT / Path(cfg["srresnet"]["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    # device
    requested = str(cfg.get("device", "cuda"))
    device = torch.device(requested if (requested.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    print(f"Using device: {device}")

    # DataLoader flags tuned for CUDA
    num_workers = int(cfg.get("num_workers", 0))
    pin_memory = True if device.type == "cuda" else False
    persistent_workers = True if num_workers > 0 else False

    # datasets
    train_ds = PatchDataset(train_csv,
                            lr_patch=int(cfg["srresnet"]["lr_patch"]),
                            scale=int(cfg["srresnet"]["scale"]),
                            train=True)
    val_ds = CSVFullDataset(val_csv, train=False)

    train_loader = DataLoader(train_ds,
                              batch_size=int(cfg["srresnet"]["batch_size"]),
                              shuffle=True,
                              num_workers=num_workers,
                              pin_memory=pin_memory,
                              persistent_workers=persistent_workers)

    val_loader = DataLoader(val_ds,
                            batch_size=1,
                            shuffle=False,
                            num_workers=num_workers,
                            pin_memory=pin_memory,
                            persistent_workers=persistent_workers)

    # model, loss, optimizer
    model = SRResNet(channels=int(cfg["srresnet"]["channels"]),
                     num_blocks=int(cfg["srresnet"]["n_blocks"]),
                     scale=int(cfg["srresnet"]["scale"])).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["srresnet"]["lr"]))
    crit = nn.L1Loss()

    # AMP scaler (modern, device-aware) with fallback
    try:
        scaler = torch.amp.GradScaler(device_type="cuda") if device.type == "cuda" else torch.amp.GradScaler()
    except Exception:
        scaler = None

    # resume logic
    save_dir_str = str(save_dir)
    latest = find_latest_checkpoint(save_dir_str)
    start_iter = 0
    best_psnr = 0.0
    if latest:
        print(f"Found checkpoint: {latest}, loading...")
        start_iter, best_psnr = load_checkpoint(latest, model, opt, scaler, map_location=device)
        print(f"Resumed from iter {start_iter} | best_psnr={best_psnr:.4f}")

    total_iters = int(cfg["srresnet"]["total_iters"])
    checkpoint_interval = int(cfg.get("checkpoint_interval", 1000))
    val_interval = int(cfg["srresnet"]["val_every_iters"])

    iter_count = start_iter
    start_time = time.time()

    print(f"\n=== Starting SRResNet Training ({iter_count}/{total_iters}) ===")

    # global tqdm over iterations (efficient)
    pbar = tqdm(total=total_iters, initial=iter_count, desc="SRResNet iters", dynamic_ncols=True)
    last_print = iter_count
    print_every = int(cfg.get("srresnet").get("print_every", 200))  # default 200 iters

    device_type = "cuda" if device.type == "cuda" else "cpu"
    nb_arg = {"non_blocking": True} if pin_memory else {}

    # training loop: continue until total_iters reached
    while iter_count < total_iters:
        for lr_patch, hr_patch in train_loader:
            if iter_count >= total_iters:
                break

            model.train()
            # move to device with non_blocking when pinned
            lr_patch = lr_patch.to(device, **nb_arg)
            hr_patch = hr_patch.to(device, **nb_arg)

            opt.zero_grad()
            with torch.amp.autocast(device_type=device_type):
                sr = model(lr_patch)
                loss = crit(sr, hr_patch)

            # backward + step
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()

            iter_count += 1
            pbar.update(1)

            # occasional print (low-frequency to avoid console overhead)
            if (iter_count - last_print) >= print_every or iter_count == total_iters:
                elapsed = time.time() - start_time
                done = iter_count - start_iter
                speed = done / max(elapsed, 1e-8)
                iters_left = max(total_iters - iter_count, 0)
                eta_seconds = iters_left / max(speed, 1e-8)
                print(f"[Iter {iter_count}/{total_iters}] Loss {loss.item():.6f} | Speed {speed:.2f} it/s | ETA {eta_seconds/60:.1f} min | Elapsed {elapsed/60:.1f} min")
                last_print = iter_count

            # checkpoint
            if iter_count % checkpoint_interval == 0:
                state = {
                    "iter_count": iter_count,
                    "model_state": model.state_dict(),
                    "opt_state": opt.state_dict(),
                    "best_psnr": best_psnr,
                }
                if scaler is not None:
                    try:
                        state["scaler_state"] = scaler.state_dict()
                    except Exception:
                        pass
                save_checkpoint(state, save_dir_str, iter_count)
                print(f"[Checkpoint Saved] iter {iter_count}")

            # validation
            if iter_count % val_interval == 0:
                print("\nRunning validation...")
                model.eval()
                val_psnrs = []
                with torch.no_grad():
                    for lr_full, hr_full in tqdm(val_loader, desc="Validation", leave=False, dynamic_ncols=True):
                        lr_full = lr_full.to(device, **nb_arg)
                        with torch.amp.autocast(device_type=device_type):
                            sr_full = model(lr_full)
                        sr_np = sr_full.clamp(0, 1).cpu().numpy()[0].transpose(1, 2, 0)
                        hr_np = hr_full.numpy()[0].transpose(1, 2, 0)
                        val_psnrs.append(psnr((hr_np * 255).astype(np.uint8), (sr_np * 255).astype(np.uint8), data_range=255))
                mean_psnr = float(np.mean(val_psnrs)) if len(val_psnrs) > 0 else 0.0
                print(f"Validation PSNR @ iter {iter_count}: {mean_psnr:.4f}")
                if mean_psnr > best_psnr:
                    best_psnr = mean_psnr
                    bs = {
                        "iter_count": iter_count,
                        "model_state": model.state_dict(),
                        "opt_state": opt.state_dict(),
                        "best_psnr": best_psnr,
                    }
                    if scaler is not None:
                        try:
                            bs["scaler_state"] = scaler.state_dict()
                        except Exception:
                            pass
                    save_best(bs, save_dir_str, name="best_psnr.pth")
                    print(f"✓ New BEST model saved (PSNR={best_psnr:.4f})")

            if iter_count >= total_iters:
                break

    pbar.close()

    # fine-tune (unchanged, but with same AMP/device handling)
    if cfg["srresnet"].get("fine_tune", {}).get("enabled", False):
        print("\n=== Fine-tuning on full images ===")
        ft_batch = int(cfg["srresnet"]["fine_tune"].get("batch_size", 1))
        ft_loader = DataLoader(CSVFullDataset(train_csv, train=True),
                               batch_size=ft_batch,
                               shuffle=True,
                               num_workers=num_workers,
                               pin_memory=pin_memory,
                               persistent_workers=persistent_workers)
        ft_opt = torch.optim.Adam(model.parameters(), lr=float(cfg["srresnet"]["fine_tune"]["lr"]))
        ft_epochs = int(cfg["srresnet"]["fine_tune"].get("epochs", 1))
        for epoch in range(ft_epochs):
            print(f"\nFine-tune Epoch {epoch}")
            model.train()
            for lr_full, hr_full in tqdm(ft_loader, desc=f"FT Epoch {epoch}", dynamic_ncols=True):
                lr_full = lr_full.to(device, **nb_arg)
                hr_full = hr_full.to(device, **nb_arg)
                ft_opt.zero_grad()
                with torch.amp.autocast(device_type=device_type):
                    sr_full = model(lr_full)
                    loss = crit(sr_full, hr_full)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(ft_opt)
                    scaler.update()
                else:
                    loss.backward()
                    ft_opt.step()
    # save final
    try:
        torch.save(model.state_dict(), save_dir / "final.pth")
    except Exception:
        pass

    print("Training finished.")


if __name__ == "__main__":
    main()
