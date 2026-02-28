# src/data/extract_patches.py
import random
from pathlib import Path
from PIL import Image
import numpy as np
from tqdm import tqdm

IN_DIR = Path("data/subset")
OUT_DIR = Path("data/patches")
PATCH_SIZE_HR = 128  # change if you want
SCALE = 4            # set based on analysis (e.g., 4)
PATCHES_PER_TILE = 8

OUT_DIR.joinpath("hr").mkdir(parents=True, exist_ok=True)
OUT_DIR.joinpath("lr").mkdir(parents=True, exist_ok=True)

pairs = sorted([p for p in IN_DIR.glob("pair_*_hr.png")])
if not pairs:
    raise SystemExit("No HR tiles found in data/subset")

random.seed(42)
for hr_path in tqdm(pairs):
    base = hr_path.stem.replace("_hr", "")
    lr_path = IN_DIR / f"{base}_lr.png"
    if not lr_path.exists():
        continue
    hr = np.array(Image.open(hr_path))
    lr = np.array(Image.open(lr_path))
    H, W = hr.shape[:2]
    LR_H, LR_W = lr.shape[:2]
    # safety check: ensure integer scale
    if H % PATCH_SIZE_HR != 0 and H < PATCH_SIZE_HR:
        # fallback: skip if tile smaller than patch
        continue

    for i in range(PATCHES_PER_TILE):
        y = random.randint(0, H - PATCH_SIZE_HR)
        x = random.randint(0, W - PATCH_SIZE_HR)
        hr_patch = hr[y:y+PATCH_SIZE_HR, x:x+PATCH_SIZE_HR]
        ly, lx = y // SCALE, x // SCALE
        lr_patch = lr[ly:ly+(PATCH_SIZE_HR//SCALE), lx:lx+(PATCH_SIZE_HR//SCALE)]
        # skip if shapes mismatch (safety)
        if hr_patch.shape[0] != PATCH_SIZE_HR or lr_patch.shape[0] != PATCH_SIZE_HR//SCALE:
            continue
        Image.fromarray(hr_patch).save(OUT_DIR / "hr" / f"{base}_{i:03d}.png")
        Image.fromarray(lr_patch).save(OUT_DIR / "lr" / f"{base}_{i:03d}.png")
