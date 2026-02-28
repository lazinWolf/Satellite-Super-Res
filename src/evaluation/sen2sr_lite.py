#!/usr/bin/env python3

from pathlib import Path
import argparse
import csv
import logging
from logging.handlers import RotatingFileHandler
import sys
from typing import List, Tuple, Optional, Set
import numpy as np
from PIL import Image
from tqdm import tqdm
import torch

# metrics
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

# optional imports
try:
    import mlstac
except Exception as e:
    mlstac = None
    raise RuntimeError("mlstac import failed — install mlstac") from e

try:
    import lpips
    LPIPS_AVAILABLE = True
except Exception:
    LPIPS_AVAILABLE = False

# ---------------- helpers ----------------
def setup_logging(log_path: Path, verbose: bool):
    logger = logging.getLogger("sen2sr")
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s %(levelname)s: %(message)s")

    fh = RotatingFileHandler(str(log_path), maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO if verbose else logging.WARNING)
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    return logger

def norm_stem(stem: str) -> str:
    if stem.endswith("_lr"):
        stem = stem[:-3]
    if stem.endswith("_hr"):
        stem = stem[:-3]
    return stem

def list_pngs(path: Path) -> List[Path]:
    return sorted(path.glob("*.png"))

def build_pairs(lr_dir: Path, hr_dir: Path, logger) -> Tuple[List[Tuple[Path,Path]], List[Path]]:
    lr_files = list_pngs(lr_dir)
    hr_files = list_pngs(hr_dir)
    logger.info("Found %d LR files and %d HR files", len(lr_files), len(hr_files))

    hr_by_stem = {}
    for p in hr_files:
        hr_by_stem.setdefault(norm_stem(p.stem), []).append(p)

    pairs = []
    missing = []
    for lr in lr_files:
        stem = norm_stem(lr.stem)
        if stem in hr_by_stem:
            pairs.append((lr, hr_by_stem[stem][0]))
        else:
            missing.append(lr)
    logger.info("Matched pairs: %d; missing HR for %d LR files", len(pairs), len(missing))
    return pairs, missing

def load_processed_set(csv_path: Path) -> Set[str]:
    seen = set()
    if not csv_path.exists():
        return seen
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        keyname = None

        if 'lr_name' in reader.fieldnames:
            keyname = 'lr_name'
        elif 'patch' in reader.fieldnames:
            keyname = 'patch'
        else:

            keyname = reader.fieldnames[0] if reader.fieldnames else None
        if keyname:
            for r in reader:
                if r.get(keyname):
                    seen.add(r[keyname])
    return seen

def load_model(model_dir: str, device: str, logger):
    logger.info("Loading model from: %s", model_dir)
    mlm = mlstac.load(model_dir)
    try:
        model = mlm.compiled_model(device=device)
    except Exception:
        model = mlm.load()
    model = model.to(device)
    model.eval()
    logger.info("Model ready on device: %s", device)
    return model

def pil_to_normalized_np(p: Path) -> np.ndarray:
    im = Image.open(p)
    arr = np.asarray(im).astype(np.float32)
    # If palette or single channel, handle it
    if arr.ndim == 2:
        arr = np.expand_dims(arr, -1)
    if arr.max() > 1.5:  #0-255
        arr = arr / 255.0
    return arr

def prepare_tensor(img_np: np.ndarray, device: str) -> torch.Tensor:
    if img_np.ndim == 2:
        img_np = np.expand_dims(img_np, -1)
    t = torch.from_numpy(img_np.transpose(2,0,1)).unsqueeze(0).to(device).float()
    return t

def prepare_for_lpips(img_np: np.ndarray, device: str):
    # expects HWC [0,1], returns CHW [-1,1] on device, drops 4th channel if present
    arr = img_np
    if arr.ndim == 2:
        arr = np.expand_dims(arr, -1)
    if arr.shape[2] == 4:
        arr = arr[..., :3]
    if arr.shape[2] != 3:
        raise ValueError(f"LPIPS requires 3-channel images, got shape {arr.shape}")
    t = torch.from_numpy(arr.transpose(2,0,1)).unsqueeze(0).to(device).float()
    return t * 2.0 - 1.0

# ---------------- main loop ----------------
def run_inference(model_dir: str,
                  lr_dir: Path,
                  hr_dir: Path,
                  out_dir: Path,
                  csv_path: Path,
                  missing_txt: Path,
                  device: str,
                  batch_size: int,
                  verbose: bool,
                  limit: Optional[int]):

    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(out_dir / "run.log", verbose)
    logger.info("Starting SEN2SR evaluation")

    pairs, missing = build_pairs(lr_dir, hr_dir, logger)
    # write missing file
    with missing_txt.open("w", encoding="utf-8") as f:
        for p in missing:
            f.write(p.name + "\n")

    processed = load_processed_set(csv_path)
    logger.info("Found %d already-processed entries in CSV", len(processed))

    to_process = [(l,h) for (l,h) in pairs if l.name not in processed]
    if limit:
        to_process = to_process[:limit]
    logger.info("Will process %d pairs", len(to_process))
    if not to_process:
        logger.info("Nothing to do. Exiting.")
        return

    # load model
    model = load_model(model_dir, device, logger)

    # lpips
    lpips_fn = None
    if LPIPS_AVAILABLE:
        try:
            lpips_fn = lpips.LPIPS(net="alex").to(device)
            logger.info("LPIPS ready")
        except Exception as e:
            logger.warning("LPIPS init failed, continuing without LPIPS: %s", e)
            lpips_fn = None

    # CSV setup
    new_file = not csv_path.exists()
    csv_f = csv_path.open("a", newline="", encoding="utf-8")
    fieldnames = ["lr_name", "hr_name", "psnr", "ssim"]
    if LPIPS_AVAILABLE:
        fieldnames.append("lpips")
    writer = csv.DictWriter(csv_f, fieldnames=fieldnames)
    if new_file:
        writer.writeheader()
        csv_f.flush()

    processed_count = 0
    stats_psnr = []
    stats_ssim = []

    # batch process
    for lr_p, hr_p in tqdm(to_process, desc="inference", ncols=80):
        try:
            lr_arr = pil_to_normalized_np(lr_p)
            hr_arr = pil_to_normalized_np(hr_p)
            # ensure hr is larger than lr
            if hr_arr.ndim == 2:
                hr_arr = np.expand_dims(hr_arr, -1)
            if lr_arr.ndim == 2:
                lr_arr = np.expand_dims(lr_arr, -1)

            x = prepare_tensor(lr_arr, device)
            with torch.no_grad():
                y = model(x)
                if isinstance(y, (tuple, list)):
                    y = y[0]
            sr = y.squeeze(0).cpu().numpy().transpose(1,2,0)
            sr = np.clip(sr, 0.0, 1.0)

            # compute metrics 
            try:
                p_val = float(psnr(hr_arr, sr, data_range=1.0))
                s_val = float(ssim(hr_arr, sr, channel_axis=-1, data_range=1.0))
            except Exception as e:
                logger.warning("Metric error for %s: %s", lr_p.name, e)
                p_val, s_val = None, None

            # lpips if available - convert to required [-1,1] float tensor and drop NIR
            l_val = None
            if lpips_fn is not None:
                try:
                    sr_lp = prepare_for_lpips(sr, device)
                    hr_lp = prepare_for_lpips(hr_arr, device)
                    with torch.no_grad():
                        l_val = float(lpips_fn(sr_lp, hr_lp).mean().cpu())
                except Exception as e:
                    logger.debug("LPIPS compute failed for %s: %s", lr_p.name, e)
                    l_val = None

            # save SR
            out_name = lr_p.name.replace("_lr.png", ".png")
            out_path = out_dir / out_name
            Image.fromarray((sr * 255.0).round().astype(np.uint8)).save(out_path)

            # record CSV
            row = {"lr_name": lr_p.name, "hr_name": hr_p.name, "psnr": p_val, "ssim": s_val}
            if LPIPS_AVAILABLE:
                row["lpips"] = l_val
            writer.writerow(row)
            csv_f.flush()

            processed_count += 1
            if p_val is not None:
                stats_psnr.append(p_val)
            if s_val is not None:
                stats_ssim.append(s_val)

            if processed_count % 50 == 0:
                logger.info("Processed %d/%d", processed_count, len(to_process))

        except Exception as e:
            logger.exception("Unhandled error processing %s: %s", lr_p.name, e)
            continue

    csv_f.close()

    logger.info("Done. Processed: %d", processed_count)
    if stats_psnr:
        logger.info("Average PSNR: %.3f dB", float(np.mean(stats_psnr)))
    if stats_ssim:
        logger.info("Average SSIM: %.4f", float(np.mean(stats_ssim)))

# ---------------- CLI ----------------
def parse_args():
    p = argparse.ArgumentParser(description="SEN2SR-Lite evaluator (optimized)")
    p.add_argument("--model-dir", default="models/SEN2SRLite_mlm")
    p.add_argument("--lr-dir", default="data/patches_512/lr")
    p.add_argument("--hr-dir", default="data/patches_512/hr")
    p.add_argument("--out-dir", default="results/sen2sr_mlstac")
    p.add_argument("--csv", default=None, help="metrics csv (defaults to out_dir/metrics.csv)")
    p.add_argument("--limit", type=int, default=None, help="process at most N pairs")
    p.add_argument("--device", default=None, help="device to use (auto-detect if not set)")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()

def main_cli():
    args = parse_args()
    out_dir = Path(args.out_dir)
    csv_path = Path(args.csv) if args.csv else out_dir / "metrics.csv"
    missing_txt = out_dir / "missing_pairs.txt"
    device = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")

    run_inference(
        model_dir=args.model_dir,
        lr_dir=Path(args.lr_dir),
        hr_dir=Path(args.hr_dir),
        out_dir=out_dir,
        csv_path=csv_path,
        missing_txt=missing_txt,
        device=device,
        batch_size=args.batch_size,
        verbose=args.verbose,
        limit=args.limit
    )

if __name__ == "__main__":
    main_cli()
