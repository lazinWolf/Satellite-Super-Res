from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

FNAME = "metrics.csv"
SCATTER_THRESHOLD = 5000   # <=: scatter, >: hexbin
HEXBIN_GRID = 70
BINS = 30

def find_csv():
    p = Path.cwd() / FNAME
    if p.exists(): return p
    try:
        script_dir = Path(__file__).resolve().parent
    except NameError:
        script_dir = Path.cwd()
    p2 = script_dir / FNAME
    if p2.exists(): return p2
    return None

def safe_num(s):
    return pd.to_numeric(s, errors='coerce')

def hist_plot(arr, xlabel, outpath):
    plt.figure(figsize=(7,4))
    plt.hist(arr, bins=BINS, edgecolor='k', alpha=0.7)
    plt.xlabel(xlabel); plt.ylabel("Count")
    plt.grid(alpha=0.12); plt.tight_layout()
    plt.savefig(outpath, dpi=150); plt.close()

def xy_plot(x, y, xlabel, ylabel, outpath):
    n = len(x)
    plt.figure(figsize=(7,6))
    if n <= SCATTER_THRESHOLD:
        plt.scatter(x, y, s=10, alpha=0.6)
        if n >= 3:
            try:
                m, b = np.polyfit(x, y, 1)
                xs = np.linspace(np.min(x), np.max(x), 200)
                plt.plot(xs, m*xs + b, linestyle='--', linewidth=1.2, alpha=0.9)
                plt.text(0.02, 0.97, f"trend: y={m:.3f}x+{b:.3f}", transform=plt.gca().transAxes,
                         va='top', fontsize=9)
            except Exception:
                pass
    else:
        hb = plt.hexbin(x, y, gridsize=HEXBIN_GRID, mincnt=1)
        cb = plt.colorbar(hb); cb.set_label("counts")
        try:
            m, b = np.polyfit(x, y, 1)
            xs = np.linspace(np.min(x), np.max(x), 200)
            plt.plot(xs, m*xs + b, linestyle='--', linewidth=1.2, alpha=0.9, color='white')
            plt.text(0.02, 0.97, f"trend: y={m:.3f}x+{b:.3f}", transform=plt.gca().transAxes,
                     va='top', fontsize=9, color='white')
        except Exception:
            pass
    plt.xlabel(xlabel); plt.ylabel(ylabel); plt.grid(alpha=0.12); plt.tight_layout()
    plt.savefig(outpath, dpi=150); plt.close()

def main():
    csv_path = find_csv()
    if csv_path is None:
        print(f"{FNAME} not found in cwd or script folder. Run this in the folder containing {FNAME}.")
        print("cwd:", Path.cwd())
        sys.exit(1)

    print("Using metrics file:", csv_path)
    df = pd.read_csv(csv_path)

    cols = {c.lower(): c for c in df.columns}
    needed = ['psnr', 'ssim', 'lpips']
    for k in needed:
        if k not in cols:
            print(f"CSV must contain column '{k}' (case-insensitive). Found: {list(df.columns)}")
            sys.exit(1)

    # numeric conversions
    df['psnr_num'] = safe_num(df[cols['psnr']])
    df['ssim_num'] = safe_num(df[cols['ssim']])
    df['lpips_num'] = safe_num(df[cols['lpips']])

    # histogram
    psnr_vals = df['psnr_num'].dropna().values
    ssim_vals = df['ssim_num'].dropna().values
    lpips_vals = df['lpips_num'].dropna().values

    out_dir = csv_path.parent

    if len(psnr_vals) > 0:
        hist_plot(psnr_vals, "PSNR (dB)", out_dir / "psnr_hist.png")
        print("Saved: psnr_hist.png")
    else:
        print("No numeric PSNR values found; skipped psnr_hist.png")

    if len(ssim_vals) > 0:
        hist_plot(ssim_vals, "SSIM", out_dir / "ssim_hist.png")
        print("Saved: ssim_hist.png")
    else:
        print("No numeric SSIM values found; skipped ssim_hist.png")

    if len(lpips_vals) > 0:
        hist_plot(lpips_vals, "LPIPS", out_dir / "lpips_hist.png")
        print("Saved: lpips_hist.png")
    else:
        print("No numeric LPIPS values found; skipped lpips_hist.png")

    # paired rows for PSNR vs SSIM
    paired = df.dropna(subset=['psnr_num','ssim_num']).reset_index(drop=True)
    if len(paired) > 0:
        xy_plot(paired['psnr_num'].values, paired['ssim_num'].values, "PSNR (dB)", "SSIM", out_dir / "psnr_vs_ssim.png")
        print("Saved: psnr_vs_ssim.png")
    else:
        print("Insufficient paired PSNR+SSIM numeric rows; skipped psnr_vs_ssim.png")

    # paired rows for PSNR/SSIM vs LPIPS
    paired_lp = df.dropna(subset=['psnr_num','lpips_num']).reset_index(drop=True)
    if len(paired_lp) > 0:
        xy_plot(paired_lp['psnr_num'].values, paired_lp['lpips_num'].values, "PSNR (dB)", "LPIPS", out_dir / "psnr_vs_lpips.png")
        print("Saved: psnr_vs_lpips.png")
    else:
        print("Insufficient paired PSNR+LPIPS numeric rows; skipped psnr_vs_lpips.png")

    paired_lp2 = df.dropna(subset=['ssim_num','lpips_num']).reset_index(drop=True)
    if len(paired_lp2) > 0:
        xy_plot(paired_lp2['ssim_num'].values, paired_lp2['lpips_num'].values, "SSIM", "LPIPS", out_dir / "ssim_vs_lpips.png")
        print("Saved: ssim_vs_lpips.png")
    else:
        print("Insufficient paired SSIM+LPIPS numeric rows; skipped ssim_vs_lpips.png")

    print("Done. Plots are in:", out_dir)

if __name__ == "__main__":
    main()
