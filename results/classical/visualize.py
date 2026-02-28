import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

CSV = Path("metrics.csv")
SCATTER_THRESHOLD = 5000   
HEXBIN_GRIDSIZE = 70
BINS = 30

if not CSV.exists():
    print("metrics.csv not found in the current folder.")
    sys.exit(1)

df = pd.read_csv(CSV)
cols_lower = {c.lower(): c for c in df.columns}
for needed in ("patch", "psnr", "ssim"):
    if needed not in cols_lower:
        print(f"CSV must contain column '{needed}' (case-insensitive). Found: {list(df.columns)}")
        sys.exit(1)
df = df.rename(columns={cols_lower['patch']:'patch', cols_lower['psnr']:'psnr', cols_lower['ssim']:'ssim'})
df = df[['patch','psnr','ssim']].dropna().reset_index(drop=True)

n = len(df)
print(f"Loaded {n} rows from metrics.csv")

# PSNR histogram
plt.figure(figsize=(7,4))
plt.hist(df['psnr'], bins=BINS, edgecolor='k', alpha=0.7)
plt.xlabel("PSNR (dB)")
plt.ylabel("Count")
plt.title("PSNR distribution")
plt.grid(alpha=0.12)
plt.tight_layout()
plt.savefig("psnr_hist.png", dpi=150)
plt.close()

# SSIM histogram
plt.figure(figsize=(7,4))
plt.hist(df['ssim'], bins=BINS, edgecolor='k', alpha=0.7)
plt.xlabel("SSIM")
plt.ylabel("Count")
plt.title("SSIM distribution")
plt.grid(alpha=0.12)
plt.tight_layout()
plt.savefig("ssim_hist.png", dpi=150)
plt.close()

# PSNR vs SSIM
x = df['psnr'].values
y = df['ssim'].values
plt.figure(figsize=(7,6))
if n <= SCATTER_THRESHOLD:
    plt.scatter(x, y, s=12, alpha=0.6)
    if n >= 3:
        m, b = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 200)
        plt.plot(xs, m*xs + b, linestyle='--', linewidth=1.2, alpha=0.9)
        plt.text(0.02, 0.97, f"trend: y={m:.3f}x+{b:.3f}", transform=plt.gca().transAxes, va='top', fontsize=9)
else:
    hb = plt.hexbin(x, y, gridsize=HEXBIN_GRIDSIZE, mincnt=1)
    cb = plt.colorbar(hb)
    cb.set_label("counts")
    try:
        m, b = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 200)
        plt.plot(xs, m*xs + b, linestyle='--', linewidth=1.2, alpha=0.9, color='white')
        plt.text(0.02, 0.97, f"trend: y={m:.3f}x+{b:.3f}", transform=plt.gca().transAxes, va='top', fontsize=9, color='white')
    except Exception:
        pass

plt.xlabel("PSNR (dB)")
plt.ylabel("SSIM")
plt.title("PSNR vs SSIM")
plt.grid(alpha=0.12)
plt.tight_layout()
plt.savefig("psnr_vs_ssim.png", dpi=150)
plt.close()

print("Saved: psnr_hist.png, ssim_hist.png, psnr_vs_ssim.png")
