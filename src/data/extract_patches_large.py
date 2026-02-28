# src/data/extract_patches_large.py
import random
from pathlib import Path
from PIL import Image
import numpy as np
from tqdm import tqdm

IN_DIR = Path("data/subset")          # your downloaded tiles folder
OUT_DIR = Path("data/patches_large")  # new folder for large patches
PATCH_HR = 512                        # HR patch size
SCALE = 4
PATCH_LR = PATCH_HR // SCALE          # 128
PATCHES_PER_TILE = 4                  # fewer patches per tile because these are large
RANDOM_SEED = 42

OUT_DIR.joinpath("hr").mkdir(parents=True, exist_ok=True)
OUT_DIR.joinpath("lr").mkdir(parents=True, exist_ok=True)

random.seed(RANDOM_SEED)

hr_files = sorted([p for p in IN_DIR.glob("pair_*_hr.png")])
if not hr_files:
    raise SystemExit("No HR tiles found in data/subset — run download_subset_taco.py first.")

for hr_path in tqdm(hr_files, desc="Extracting large patches"):
    base = hr_path.stem.replace("_hr", "")
    lr_path = IN_DIR / f"{base}_lr.png"
    if not lr_path.exists():
        continue
    hr = np.array(Image.open(hr_path))
    lr = np.array(Image.open(lr_path))
    H, W = hr.shape[:2]

    # Skip small tiles
    if H < PATCH_HR or W < PATCH_HR:
        continue

    for i in range(PATCHES_PER_TILE):
        y = random.randint(0, H - PATCH_HR)
        x = random.randint(0, W - PATCH_HR)

        hr_patch = hr[y:y+PATCH_HR, x:x+PATCH_HR]
        ly, lx = y // SCALE, x // SCALE
        lr_patch = lr[ly:ly+PATCH_LR, lx:lx+PATCH_LR]

        # sanity check
        if hr_patch.shape[0] != PATCH_HR or lr_patch.shape[0] != PATCH_LR:
            continue

        Image.fromarray(hr_patch).save(OUT_DIR / "hr" / f"{base}_{i:02d}_hr.png")
        Image.fromarray(lr_patch).save(OUT_DIR / "lr" / f"{base}_{i:02d}_lr.png")

print("Done. Large patches saved to:", OUT_DIR)
