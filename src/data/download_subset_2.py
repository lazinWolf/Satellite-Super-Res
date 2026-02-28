# src/data/download_subset_next.py
import os, csv, time, traceback, logging
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

import tacoreader
import rasterio

# ---------------- CONFIG ----------------
OUT_DIR = Path("data/subset_2")  # new output folder for next batch
DEBUG_LOG = OUT_DIR / "download_debug.log"
CSV_LOG = OUT_DIR / "download_log.csv"

START_IDX = 2000  # skip the first 2000 that you already downloaded
N_PAIRS = 8000    # number of new image pairs to download

# choose one of: "sen2naipv2-unet", "sen2naipv2-histmatch", "sen2naipv2-crosssensor", "sen2naipv2-temporal"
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


# ---------------- HELPERS ----------------
def raster_to_uint8(bands_array):
    arr = np.array(bands_array)
    if arr.ndim == 2:  # single band -> (1,H,W)
        arr = arr[np.newaxis, ...]
    bands, H, W = arr.shape
    arr = arr.astype("float32")
    p99 = np.percentile(arr, 99.5, axis=(1, 2))
    scale = np.maximum(p99, 1.0)
    for i in range(bands):
        arr[i] = arr[i] / (scale[i] / 255.0)
    arr = np.clip(arr, 0, 255).astype("uint8")
    arr = np.transpose(arr, (1, 2, 0))
    return arr


def save_image_from_raster(path_ref, out_path):
    debug = {}
    with rasterio.Env():
        with rasterio.open(path_ref) as src:
            arr = src.read()
            debug["bands"] = arr.shape[0]
            debug["shape_bands_hw"] = (arr.shape[0], arr.shape[1], arr.shape[2])
            debug["p99_per_band"] = [float(np.percentile(arr[i], 99.5)) for i in range(arr.shape[0])]
            img = raster_to_uint8(arr)
            if img.shape[2] > 4:
                img = img[:, :, :4]
            Image.fromarray(img).save(out_path, format="PNG")
            debug["out_shape"] = img.shape
    return debug


# ---------------- MAIN ----------------
def main():
    logger.info(f"Starting tacoreader load: {TACO_NAME}")
    try:
        dataset = tacoreader.load(TACO_NAME)
    except Exception as e:
        logger.exception("Failed to load TACO dataset. Check network/URL and tacoreader installation.")
        raise

    logger.info(f"Starting from dataset index {START_IDX}, downloading {N_PAIRS} pairs...")

    csv_exists = CSV_LOG.exists()
    csvf = open(CSV_LOG, "a", newline="", encoding="utf-8")
    writer = csv.writer(csvf)
    if not csv_exists:
        writer.writerow(["index", "lr_path", "hr_path", "lr_ref", "hr_ref", "lr_bands", "hr_bands", "timestamp", "notes"])

    pbar = tqdm(total=N_PAIRS)
    count = 0
    idx = START_IDX

    while count < N_PAIRS:
        try:
            sample = dataset.read(idx)
        except Exception as e:
            logger.exception(f"Failed to read sample idx={idx} from tacoreader.")
            idx += 1
            pbar.update(1)
            continue

        try:
            lr_ref = sample.read(0)
            hr_ref = sample.read(1)

            lr_out = OUT_DIR / f"pair_{idx:05d}_lr.png"
            hr_out = OUT_DIR / f"pair_{idx:05d}_hr.png"

            lr_debug = save_image_from_raster(lr_ref, lr_out)
            hr_debug = save_image_from_raster(hr_ref, hr_out)

            logger.info(f"Saved pair {idx}: lr={lr_out.name} hr={hr_out.name}")
            writer.writerow([idx, str(lr_out), str(hr_out), str(lr_ref), str(hr_ref),
                             lr_debug["bands"], hr_debug["bands"], time.strftime("%Y-%m-%d %H:%M:%S"), "ok"])
            csvf.flush()

            count += 1
            idx += 1
            pbar.update(1)

        except Exception as e:
            tb = traceback.format_exc()
            logger.error(f"Error while processing sample idx={idx} count={count}: {e}\n{tb}")
            writer.writerow([idx, "", "", "", "", "", "", time.strftime("%Y-%m-%d %H:%M:%S"), f"error: {str(e)}"])
            csvf.flush()
            count += 1
            idx += 1
            pbar.update(1)
            continue

    pbar.close()
    csvf.close()
    logger.info(f"Finished. Saved {count} new pairs to {OUT_DIR}")


if __name__ == "__main__":
    main()
