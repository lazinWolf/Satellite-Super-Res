# src/data/preview_pairs.py
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import random

OUT = Path("data/subset")
pairs = sorted([p for p in OUT.glob("pair_*_lr.png")])
if not pairs:
    raise SystemExit("No pair files found in data/subset")

sample = random.sample(pairs, min(8, len(pairs)))

fig, axes = plt.subplots(len(sample), 2, figsize=(10, 4 * len(sample)))
for i, lr_path in enumerate(sample):
    hr_path = OUT / lr_path.name.replace("_lr.png", "_hr.png")
    lr = Image.open(lr_path)
    hr = Image.open(hr_path)
    axes[i, 0].imshow(lr)
    axes[i, 0].set_title(f"{lr_path.name} (LR)")
    axes[i, 0].axis("off")
    axes[i, 1].imshow(hr)
    axes[i, 1].set_title(f"{hr_path.name} (HR)")
    axes[i, 1].axis("off")

plt.tight_layout()
plt.show()
