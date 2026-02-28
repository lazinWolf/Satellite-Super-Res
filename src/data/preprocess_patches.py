import pandas as pd
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import os
import shutil

def process_dataset():
    # --- CONFIGURATION ---
    INPUT_CSV = "data/subset_2/splits_csv/train.csv"
    OUTPUT_ROOT = Path("data/patches_64") # Changed folder name
    
    # NEW SETTINGS: 64x64 Patches
    LR_SIZE = 64
    SCALE = 4
    HR_SIZE = LR_SIZE * SCALE
    
    # Stride of 32 means we get high overlap (Data Augmentation)
    # A 128x128 image will produce roughly 9 patches!
    STRIDE = 32  
    
    # ---------------------

    print(f"Preparing to cut patches...")
    print(f"LR Size: {LR_SIZE} | HR Size: {HR_SIZE} | Scale: {SCALE}x")

    if OUTPUT_ROOT.exists():
        shutil.rmtree(OUTPUT_ROOT)
    (OUTPUT_ROOT / "lr").mkdir(parents=True, exist_ok=True)
    (OUTPUT_ROOT / "hr").mkdir(parents=True, exist_ok=True)

    try:
        df = pd.read_csv(INPUT_CSV)
    except FileNotFoundError:
        print(f"Error: Could not find {INPUT_CSV}")
        return

    new_rows = []
    print(f"Processing {len(df)} images...")
    
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        try:
            lr_img = Image.open(row["lr"]).convert("RGB")
            hr_img = Image.open(row["hr"]).convert("RGB")
            
            w, h = lr_img.size
            
            # Skip if image is somehow smaller than patch
            if w < LR_SIZE or h < LR_SIZE:
                continue

            # Sliding Window Crop
            for y in range(0, h - LR_SIZE + 1, STRIDE):
                for x in range(0, w - LR_SIZE + 1, STRIDE):
                    
                    lr_patch = lr_img.crop((x, y, x + LR_SIZE, y + LR_SIZE))
                    
                    hr_x = x * SCALE
                    hr_y = y * SCALE
                    hr_patch = hr_img.crop((hr_x, hr_y, hr_x + HR_SIZE, hr_y + HR_SIZE))
                    
                    filename = f"{idx}_{x}_{y}.png"
                    lr_save_path = OUTPUT_ROOT / "lr" / filename
                    hr_save_path = OUTPUT_ROOT / "hr" / filename
                    
                    lr_patch.save(lr_save_path, format="PNG", compress_level=0)
                    hr_patch.save(hr_save_path, format="PNG", compress_level=0)
                    
                    new_rows.append({
                        "lr": str(lr_save_path),
                        "hr": str(hr_save_path)
                    })
                    
        except Exception as e:
            pass # Skip broken images

    output_csv = OUTPUT_ROOT / "train_patches.csv"
    pd.DataFrame(new_rows).to_csv(output_csv, index=False)
    
    print(f"\nSUCCESS! Generated {len(new_rows)} patches.")
    print(f"New Training CSV: {output_csv}")

if __name__ == "__main__":
    process_dataset()