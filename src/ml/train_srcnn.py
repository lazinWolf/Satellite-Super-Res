# src/ml/train_srcnn.py
"""
Hybrid (tqdm + simple) SRCNN trainer.

Behavior:
 - Hybrid: light-weight tqdm that updates every `tqdm_update_freq` batches (default 10).
 - Simple: when config.srcnn.simple_mode=True, minimal logging (epoch boundaries + occasional prints).
 - Modern AMP (`torch.amp`) with safe fallback.
 - Bilinear upsampling for training speed.
 - Iteration-based resume (checks checkpoints in models/srcnn/).
 - Windows-safe via `if __name__ == "__main__": main()`.
 - Attempts to resume at the correct epoch/batch (best-effort; shuffle may change order).
Config hooks (in src/ml/config.yaml):
 - srcnn.batch_size, srcnn.epochs, srcnn.lr
 - num_workers, csv_dir
 - checkpoint_interval
 - tqdm_update_freq (int)
 - srcnn.validate_every_epochs (int)
 - srcnn.simple_mode (bool)
"""
import time
import collections
import yaml
import torch
from torch.utils.data import DataLoader
from torch import nn
from pathlib import Path
from tqdm import tqdm
import numpy as np

from .models import SRCNN
from .dataset import CSVFullDataset
from .utils_checkpoint import save_checkpoint, find_latest_checkpoint, load_checkpoint, save_best

# enable cuDNN autotune for fixed-size inputs
torch.backends.cudnn.benchmark = True


def main():
    SCRIPT_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = SCRIPT_DIR.parents[1]
    cfg = yaml.safe_load(open(SCRIPT_DIR / "config.yaml"))

    # paths
    csv_dir = PROJECT_ROOT / Path(cfg["csv_dir"])
    train_csv = csv_dir / "train.csv"
    val_csv = csv_dir / "val.csv"
    save_dir = PROJECT_ROOT / Path(cfg["srcnn"]["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    # device selection (honor config.device if valid)
    requested_device = cfg.get("device", "cuda")
    device = torch.device(
        requested_device if (str(requested_device).startswith("cuda") and torch.cuda.is_available()) else "cpu"
    )
    print(f"Using device: {device}")

    # dataloader settings
    num_workers = int(cfg.get("num_workers", 0))
    pin_memory = True if device.type == "cuda" else False
    persistent_workers = True if num_workers > 0 else False

    # datasets + loaders
    train_ds = CSVFullDataset(train_csv, train=True)
    val_ds = CSVFullDataset(val_csv, train=False)

    batch_size = int(cfg["srcnn"].get("batch_size", 32))
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=max(1, batch_size // 4),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )

    # model / optimizer
    model = SRCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["srcnn"]["lr"]))
    crit = nn.MSELoss()

    # AMP scaler (modern)
    try:
        scaler = torch.amp.GradScaler(device_type="cuda") if device.type == "cuda" else torch.amp.GradScaler()
    except Exception:
        scaler = None

    # resume
    latest = find_latest_checkpoint(str(save_dir))
    iter_count = 0
    if latest:
        print(f"Found checkpoint {latest}, loading...")
        iter_count, _ = load_checkpoint(latest, model, opt, scaler, map_location=device)
        print(f"Resuming from iter {iter_count}")

    # training params
    epochs = int(cfg["srcnn"].get("epochs", 20))
    checkpoint_interval = int(cfg.get("checkpoint_interval", 1000))
    tqdm_update_freq = int(cfg.get("tqdm_update_freq", 10))
    validate_every_epochs = int(cfg["srcnn"].get("validate_every_epochs", 1))
    simple_mode = bool(cfg["srcnn"].get("simple_mode", False))

    # compute resume epoch/batch best-effort
    iters_per_epoch = len(train_loader)
    start_epoch = iter_count // iters_per_epoch if iters_per_epoch > 0 else 0
    start_batch = iter_count % iters_per_epoch if iters_per_epoch > 0 else 0
    if start_epoch >= epochs:
        print("Warning: checkpoint iter exceeds total epochs; resetting start positions.")
        start_epoch = 0
        start_batch = 0

    print(f"Training for {epochs} epochs, {iters_per_epoch} iters/epoch. Resuming at epoch {start_epoch}, batch {start_batch} (iter {iter_count}).")

    best_loss = float("inf")
    batch_times = collections.deque(maxlen=64)

    for epoch in range(start_epoch, epochs):
        model.train()
        epoch_start = time.time()

        # hybrid progress: light-weight tqdm (we update every `tqdm_update_freq` batches)
        if not simple_mode:
            pbar = tqdm(total=iters_per_epoch, desc=f"Epoch {epoch}", dynamic_ncols=True, mininterval=0.5)
            pending_update = 0

        # if resuming and this is the start_epoch, skip earlier batches
        skip_until = start_batch if epoch == start_epoch else 0

        for batch_i, (lr_t, hr) in enumerate(train_loader):
            # skip previously-processed batches when resuming (best-effort; shuffle may change order)
            if batch_i < skip_until:
                continue

            batch_start = time.time()

            # Up-sample LR to HR (bilinear for speed)
            lr_up = nn.functional.interpolate(lr_t, size=hr.shape[-2:], mode="bilinear", align_corners=False)

            nb = {"non_blocking": True} if pin_memory else {}
            lr_up = lr_up.to(device, **nb)
            hr = hr.to(device, **nb)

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
            batch_time = time.time() - batch_start
            batch_times.append(batch_time)

            # hybrid tqdm update or simple print
            if simple_mode:
                # print very sparsely to avoid overhead
                if (batch_i % max(1, tqdm_update_freq * 10)) == 0:
                    avg_bt = float(np.mean(batch_times)) if len(batch_times) > 0 else batch_time
                    speed = 1.0 / max(avg_bt, 1e-8)
                    batches_left = max(iters_per_epoch - batch_i - 1, 0)
                    eta_sec = batches_left * avg_bt
                    print(f"[E{epoch}] B{batch_i}/{iters_per_epoch} loss={loss.item():.5f} speed={speed:.1f} it/s ETA={eta_sec/60:.2f}m")
            else:
                pending_update += 1
                if pending_update >= tqdm_update_freq:
                    avg_bt = float(np.mean(batch_times)) if len(batch_times) > 0 else batch_time
                    speed = 1.0 / max(avg_bt, 1e-8)
                    batches_left = max(iters_per_epoch - batch_i - 1, 0)
                    eta_sec = batches_left * avg_bt
                    pbar.set_postfix({"loss": f"{loss.item():.5f}", "eta": f"{eta_sec/60:.2f}m", "speed": f"{speed:.1f} it/s"})
                    pbar.update(pending_update)
                    pending_update = 0

            # checkpoint by global iter_count (keeps resume consistent)
            if iter_count % checkpoint_interval == 0:
                state = {"iter_count": iter_count, "model_state": model.state_dict(), "opt_state": opt.state_dict()}
                if scaler is not None:
                    try:
                        state["scaler_state"] = scaler.state_dict()
                    except Exception:
                        pass
                save_checkpoint(state, str(save_dir), iter_count)
                if simple_mode:
                    print(f"[Checkpoint] iter {iter_count} saved.")
                else:
                    # small print to avoid heavy I/O
                    print(f"\n[Checkpoint] iter {iter_count} saved.")

        # finalize pending tqdm updates
        if not simple_mode:
            # update any remaining steps if we resumed and skipped earlier batches,
            # ensure pbar reaches total
            try:
                remaining = iters_per_epoch - pbar.n
                if remaining > 0:
                    pbar.update(remaining)
            except Exception:
                pass
            pbar.close()

        epoch_time = time.time() - epoch_start
        print(f"Epoch {epoch} finished in {epoch_time/60:.2f} min (iter={iter_count}).")

        # validation (run infrequently if desired)
        if (epoch % validate_every_epochs == 0) or (epoch == epochs - 1):
            print("Running validation...")
            model.eval()
            val_loss = 0.0
            n_val = 0
            with torch.no_grad():
                for lr_t, hr in val_loader:
                    lr_up = nn.functional.interpolate(lr_t, size=hr.shape[-2:], mode="bilinear", align_corners=False).to(device, **({"non_blocking": True} if pin_memory else {}))
                    hr = hr.to(device, **({"non_blocking": True} if pin_memory else {}))
                    device_type = "cuda" if device.type == "cuda" else "cpu"
                    with torch.amp.autocast(device_type=device_type):
                        sr = model(lr_up)
                        vloss = float(nn.MSELoss()(sr, hr).item())
                    val_loss += vloss
                    n_val += 1
            val_loss = val_loss / n_val if n_val > 0 else float("inf")
            print(f"Validation loss: {val_loss:.6f}")
            if val_loss < best_loss:
                best_loss = val_loss
                save_best({"model_state": model.state_dict(), "opt_state": opt.state_dict()}, str(save_dir), name="best.pth")
                print("✓ Saved BEST SRCNN model")

    print("SRCNN training complete.")


if __name__ == "__main__":
    main()
