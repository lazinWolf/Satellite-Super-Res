from pathlib import Path
from PIL import Image
from tqdm import tqdm

IN_DIR = Path("data/subset")
OUT_DIR = Path("data/patches_512")
PATCH_HR = (512, 512)
PATCH_LR = (128, 128)

OUT_DIR.joinpath("hr").mkdir(parents=True, exist_ok=True)
OUT_DIR.joinpath("lr").mkdir(parents=True, exist_ok=True)

hr_files = sorted(IN_DIR.glob("pair_*_hr.png"))
for hr_path in tqdm(hr_files, desc="Resizing pairs (bicubic)"):
    base = hr_path.stem.replace("_hr", "")
    lr_path = IN_DIR / f"{base}_lr.png"
    if not lr_path.exists():
        continue

    with Image.open(hr_path) as hr_img, Image.open(lr_path) as lr_img:
        hr_img = hr_img.resize(PATCH_HR, Image.BICUBIC)
        lr_img = lr_img.resize(PATCH_LR, Image.BICUBIC)

        hr_img.save(OUT_DIR / "hr" / f"{base}_hr.png")
        lr_img.save(OUT_DIR / "lr" / f"{base}_lr.png")

print("Done. Resized pairs saved to:", OUT_DIR)
