# src/data/download_subset.py

import os, csv, time, traceback, logging
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

import tacoreader
import rasterio

# ---------------- CONFIG ----------------
OUT_DIR = Path("data/subset")
DEBUG_LOG = OUT_DIR / "download_debug.log"
CSV_LOG = OUT_DIR / "download_log.csv"
N_PAIRS = 2000
# Choose one of: "sen2naipv2-unet", "sen2naipv2-histmatch", "sen2naipv2-crosssensor", "sen2naipv2-temporal"
TACO_NAME = "tacofoundation:sen2naipv2-unet"
# ----------------------------------------

OUT_DIR.mkdir(parents=True, exist_ok=True)

# setup logging
logger = logging.getLogger("taco_downloader")
logger.setLevel(logging.DEBUG)
fh = logging.FileHandler(DEBUG_LOG, mode="a", encoding="utf-8")
fh.setLevel(logging.DEBUG)
fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
fh.setFormatter(fmt)
logger.addHandler(fh)
# also show errors on console
ch = logging.StreamHandler()
ch.setLevel(logging.ERROR)
ch.setFormatter(fmt)
logger.addHandler(ch)

def raster_to_uint8(bands_array):
    arr = np.array(bands_array)  # ensure numpy
    if arr.ndim == 2:  # single band -> H,W -> H,W,1
        arr = arr[np.newaxis, ...]
    # arr shape: (bands, H, W)
    bands, H, W = arr.shape
    arr = arr.astype("float32")
    # compute 99.5 percentile per band to limit outlier effect
    p99 = np.percentile(arr, 99.5, axis=(1,2))
    # avoid zeros
    scale = np.maximum(p99, 1.0)
    # scale each band separately to put p99 -> 255
    for i in range(bands):
        arr[i] = arr[i] / (scale[i] / 255.0)
    arr = np.clip(arr, 0, 255).astype("uint8")
    # transpose to HWC
    arr = np.transpose(arr, (1,2,0))
    return arr

def save_image_from_raster(path_ref, out_path):
    debug = {}
    with rasterio.Env():  # rasterio environment
        with rasterio.open(path_ref) as src:
            # read all bands
            arr = src.read()  # shape: (bands, H, W)
            debug['bands'] = arr.shape[0]
            debug['shape_bands_hw'] = (arr.shape[0], arr.shape[1], arr.shape[2])
            # compute p99 for logging
            debug['p99_per_band'] = [float(np.percentile(arr[i], 99.5)) for i in range(arr.shape[0])]
            # convert to HWC uint8
            img = raster_to_uint8(arr)
            # if has >4 channels, drop extra channels
            if img.shape[2] > 4:
                img = img[:, :, :4]
            # PIL expects mode determined from channels: 1->L, 3->RGB, 4->RGBA
            Image.fromarray(img).save(out_path, format="PNG")
            debug['out_shape'] = img.shape
    return debug

def main():
    logger.info(f"Starting tacoreader load: {TACO_NAME}")
    try:
        dataset = tacoreader.load(TACO_NAME)
    except Exception as e:
        logger.exception("Failed to load TACO dataset. Check network/URL and tacoreader installation.")
        raise

    # compute resume index
    existing = len(list(OUT_DIR.glob("*_lr.png")))
    logger.info(f"Found {existing} existing LR files; resuming from index {existing}")

    # prepare CSV
    csv_exists = CSV_LOG.exists()
    csvf = open(CSV_LOG, "a", newline="", encoding="utf-8")
    writer = csv.writer(csvf)
    if not csv_exists:
        writer.writerow(["index", "lr_path", "hr_path", "lr_ref", "hr_ref", "lr_bands", "hr_bands", "timestamp", "notes"])

    pbar = tqdm(total=N_PAIRS, initial=existing)
    count = existing
    idx = existing
    # iterate until we save N_PAIRS or dataset ends
    while count < N_PAIRS:
        try:
            sample = dataset.read(idx)
        except Exception as e:
            logger.exception(f"Failed to read sample idx={idx} from tacoreader.")
            # skip this index and continue
            idx += 1
            pbar.update(1)
            continue

        try:
            # sample.read(0) -> lr COG path; sample.read(1) -> hr COG path
            lr_ref = sample.read(0)
            hr_ref = sample.read(1)

            lr_out = OUT_DIR / f"pair_{count:05d}_lr.png"
            hr_out = OUT_DIR / f"pair_{count:05d}_hr.png"

            # If already present, skip save but still log
            if lr_out.exists() and hr_out.exists():
                logger.debug(f"pair {count} already exists - skipping")
                writer.writerow([count, str(lr_out), str(hr_out), str(lr_ref), str(hr_ref), "exists", "exists", time.strftime("%Y-%m-%d %H:%M:%S"), "exists"])
                csvf.flush()
                count += 1
                idx += 1
                pbar.update(1)
                continue

            # Save LR
            lr_debug = save_image_from_raster(lr_ref, lr_out)
            # Save HR
            hr_debug = save_image_from_raster(hr_ref, hr_out)

            logger.info(f"Saved pair {count}: lr={lr_out.name} hr={hr_out.name} | lr_bands={lr_debug['bands']} hr_bands={hr_debug['bands']}")
            writer.writerow([count, str(lr_out), str(hr_out), str(lr_ref), str(hr_ref), lr_debug['bands'], hr_debug['bands'], time.strftime("%Y-%m-%d %H:%M:%S"), "ok"])
            csvf.flush()
            count += 1
            idx += 1
            pbar.update(1)

        except Exception as e:
            # log full stacktrace to debug log and skip to next index
            tb = traceback.format_exc()
            logger.error(f"Error while processing sample idx={idx} count={count}: {e}\n{tb}")
            writer.writerow([count, "", "", "", "", "", "", time.strftime("%Y-%m-%d %H:%M:%S"), f"error: {str(e)}"])
            csvf.flush()
            count += 1
            idx += 1
            pbar.update(1)
            continue

    pbar.close()
    csvf.close()
    logger.info(f"Finished. Saved {count} pairs to {OUT_DIR}")

if __name__ == "__main__":
    main()
