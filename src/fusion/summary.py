# src/fusion/summary.py
"""
Load all metric CSVs (classical, deep, hybrid), build summaries, and create plots.

This is a robust version that automatically finds the project root by locating
a folder that contains both "results" and "src". It also handles the case
where some metric CSVs are missing and will not crash — it will print a helpful
message and exit gracefully if nothing is found.

Outputs (when data present):
 - results/metrics/fusion_overview.csv
 - results/metrics/fusion_merged.csv
 - results/metrics/fusion_summary.tex
 - results/plots/*.png
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys

# Optional: nicer boxplots when seaborn is available
try:
    import seaborn as sns
    sns.set(style="whitegrid")
except Exception:
    sns = None

# -------------------------------------------------------------------
# AUTO-DETECT PROJECT ROOT
# -------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent


def find_project_root(start: Path):
    """
    Walk upward from `start` and return the first path that contains both
    'results' and 'src' directories — assumed to be the project root.
    """
    for p in [start, *start.parents]:
        if (p / "results").exists() and (p / "src").exists():
            return p
    # fallback: assume two levels up (common), but warn
    fallback = SCRIPT_DIR.parents[2] if len(SCRIPT_DIR.parents) >= 2 else Path.cwd()
    print(
        f"[WARN] Could not auto-detect project root by searching upward. "
        f"Falling back to {fallback}. If this is incorrect, fix project structure.",
        file=sys.stderr,
    )
    return fallback


ROOT = find_project_root(SCRIPT_DIR)

# -------------------------------------------------------------------
# Paths for outputs
# -------------------------------------------------------------------
METRICS_DIR = ROOT / "results" / "metrics"
PLOTS_DIR = ROOT / "results" / "plots"

METRICS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------------------------
# Expected CSV FILE LOCATIONS
# Edit if your filenames differ.
# -------------------------------------------------------------------
FILES = {
    # Classical metrics
    "bicubic": ROOT / "results" / "classical" / "bicubic" / "metrics-bicubic.csv",
    "lanczos": ROOT / "results" / "classical" / "metrics-lanczos_lpips.csv",
    "wavelet": ROOT / "results" / "classical" / "metrics-wavelet_lpips.csv",

    # Deep learning metrics
    "srcnn_v3": ROOT / "results" / "srcnn_v3" / "metrics.csv",
    "srresnet_v3": ROOT / "results" / "srresnet_v3" / "metrics.csv",
    "sen2sr_mlstac": ROOT / "results" / "sen2sr_mlstac" / "metrics.csv",

    # Hybrid SR metrics (expected from eval_fusion.py)
    "bicubic__srcnn_v3": METRICS_DIR / "hybrid_bicubic__srcnn_v3.csv",
    "bicubic__srresnet_v3": METRICS_DIR / "hybrid_bicubic__srresnet_v3.csv",
    "lanczos__srcnn_v3": METRICS_DIR / "hybrid_lanczos__srcnn_v3.csv",
    "lanczos__srresnet_v3": METRICS_DIR / "hybrid_lanczos__srresnet_v3.csv",
    "wavelet__srcnn_v3": METRICS_DIR / "hybrid_wavelet__srcnn_v3.csv",
    "wavelet__srresnet_v3": METRICS_DIR / "hybrid_wavelet__srresnet_v3.csv",
}

METRICS = ["psnr", "ssim", "lpips"]

# -------------------------------------------------------------------
# CSV LOADING UTILITY
# -------------------------------------------------------------------
def read_metrics_csv(path: Path):
    """Load metrics CSV, normalize columns and ensure psnr/ssim/lpips exist."""
    if not path.exists():
        print(f"[WARN] Missing file: {path}", file=sys.stderr)
        return None

    try:
        df = pd.read_csv(path)
    except Exception as e:
        print(f"[ERROR] Failed to read {path}: {e}", file=sys.stderr)
        return None

    # Normalize column names
    df.columns = [c.lower().strip() for c in df.columns]

    # Detect image column (a few common names)
    possible_img_cols = [c for c in df.columns if c in ("image", "name", "file", "id")]
    img_col = possible_img_cols[0] if possible_img_cols else None

    if img_col is None:
        # If no obvious column, create a synthetic 'image' index
        df.insert(0, "image", [f"pair_{i:05d}" for i in range(len(df))])
    else:
        df = df.rename(columns={img_col: "image"})

    # Normalize/parse metric columns; if missing, add NaNs
    df["image"] = df["image"].astype(str).apply(lambda s: Path(s).stem)
    for m in METRICS:
        if m in df.columns:
            df[m] = pd.to_numeric(df[m], errors="coerce")
        else:
            # try to find a column that contains the metric name
            candidates = [c for c in df.columns if m in c]
            if candidates:
                df[m] = pd.to_numeric(df[candidates[0]], errors="coerce")
            else:
                df[m] = np.nan

    return df[["image"] + METRICS]


# -------------------------------------------------------------------
# Load files
# -------------------------------------------------------------------
method_dfs = {}
for name, path in FILES.items():
    df = read_metrics_csv(path)
    if df is None:
        continue
    method_dfs[name] = df

print(f"\nLoaded {len(method_dfs)}/{len(FILES)} metric files from {ROOT / 'results'}.")

# If nothing loaded, bail out gracefully with guidance.
if len(method_dfs) == 0:
    print(
        "\nNo metric CSVs were found. Please check the following:\n"
        f" - Are your metric CSVs located under {ROOT / 'results'} ?\n"
        " - Expected example paths:\n"
        "     results/classical/bicubic/metrics-bicubic.csv\n"
        "     results/srcnn_v3/metrics.csv\n"
        "     results/metrics/hybrid_bicubic__srresnet_v3.csv\n"
        "\nIf your files are named differently, either rename them or edit the"
        " FILES dictionary at the top of this script.\n",
        file=sys.stderr,
    )
    sys.exit(0)

# -------------------------------------------------------------------
# Build summary table
# -------------------------------------------------------------------
summary_rows = []
for method, df in method_dfs.items():
    row = {"method": method, "count": int(len(df))}
    for m in METRICS:
        vals = df[m].dropna().values
        if vals.size == 0:
            row[f"{m}_mean"] = np.nan
            row[f"{m}_std"] = np.nan
            row[f"{m}_median"] = np.nan
        else:
            row[f"{m}_mean"] = float(np.mean(vals))
            row[f"{m}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            row[f"{m}_median"] = float(np.median(vals))
    summary_rows.append(row)

summary_df = pd.DataFrame(summary_rows)
if "psnr_mean" in summary_df.columns:
    summary_df = summary_df.sort_values("psnr_mean", ascending=False)
else:
    # fallback: keep as-is but warn
    print("[WARN] psnr_mean column missing in summary (unexpected).", file=sys.stderr)

summary_out = METRICS_DIR / "fusion_overview.csv"
summary_df.to_csv(summary_out, index=False)
print(f"Saved overview to {summary_out}")

# -------------------------------------------------------------------
# Build merged per-image (wide) table
# -------------------------------------------------------------------
all_images = sorted({img for df in method_dfs.values() for img in df["image"].tolist()})
merged = pd.DataFrame({"image": all_images})

for method, df in method_dfs.items():
    tmp = df.set_index("image")
    for m in METRICS:
        merged[f"{method}__{m}"] = merged["image"].map(tmp[m].to_dict())

merged_out = METRICS_DIR / "fusion_merged.csv"
merged.to_csv(merged_out, index=False)
print(f"Saved merged table to {merged_out}")

# -------------------------------------------------------------------
# Visualizations
# -------------------------------------------------------------------
methods = list(summary_df["method"])

# Avoid empty plots if a metric column is all NaN
def safe_metric_values(df, col):
    if col in df.columns:
        return df[col].fillna(0).values
    return np.zeros(len(df))

# PSNR mean ± std
plt.figure(figsize=(10, 5))
x = np.arange(len(methods))
psnr_means = safe_metric_values(summary_df, "psnr_mean")
psnr_stds = safe_metric_values(summary_df, "psnr_std")
plt.bar(x, psnr_means, yerr=psnr_stds, capsize=6)
plt.xticks(x, methods, rotation=45, ha="right")
plt.ylabel("PSNR (dB)")
plt.title("PSNR mean ± std")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "means_psnr.png", dpi=200)
plt.close()

# SSIM
plt.figure(figsize=(10, 5))
ssim_means = safe_metric_values(summary_df, "ssim_mean")
ssim_stds = safe_metric_values(summary_df, "ssim_std")
plt.bar(x, ssim_means, yerr=ssim_stds, capsize=6)
plt.xticks(x, methods, rotation=45, ha="right")
plt.ylabel("SSIM")
plt.title("SSIM mean ± std")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "means_ssim.png", dpi=200)
plt.close()

# LPIPS
plt.figure(figsize=(10, 5))
lpips_means = safe_metric_values(summary_df, "lpips_mean")
lpips_stds = safe_metric_values(summary_df, "lpips_std")
plt.bar(x, lpips_means, yerr=lpips_stds, capsize=6)
plt.xticks(x, methods, rotation=45, ha="right")
plt.ylabel("LPIPS (lower is better)")
plt.title("LPIPS mean ± std")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "means_lpips.png", dpi=200)
plt.close()

# Boxplots (distributions)
for metric in METRICS:
    data = []
    labels = []
    for method in methods:
        col = f"{method}__{metric}"
        if col in merged.columns:
            vals = merged[col].dropna().values
            if vals.size > 0:
                data.append(vals)
                labels.append(method)

    if len(data) == 0:
        print(f"[WARN] No data for boxplot metric {metric}. Skipping.", file=sys.stderr)
        continue

    plt.figure(figsize=(10, 6))
    if sns is not None:
        sns.boxplot(data=data)
        plt.xticks(range(len(labels)), labels, rotation=45, ha="right")
    else:
        plt.boxplot(data, labels=labels)
        plt.xticks(rotation=45, ha="right")
    plt.ylabel(metric.upper())
    plt.title(f"{metric.upper()} distribution across methods")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"boxplot_{metric}.png", dpi=200)
    plt.close()

# PSNR vs LPIPS scatter
plt.figure(figsize=(10, 7))
for method in methods:
    ps_col = f"{method}__psnr"
    lp_col = f"{method}__lpips"
    if ps_col in merged.columns and lp_col in merged.columns:
        ps = merged[ps_col].dropna().values
        lp = merged[lp_col].dropna().values
        if len(ps) == 0 or len(lp) == 0:
            continue
        # scatter (may be many points)
        plt.scatter(ps, lp, s=8, alpha=0.4, label=method)

# plot method means as X markers
if "psnr_mean" in summary_df.columns and "lpips_mean" in summary_df.columns:
    for _, row in summary_df.iterrows():
        if np.isfinite(row.get("psnr_mean", np.nan)) and np.isfinite(row.get("lpips_mean", np.nan)):
            plt.scatter(row["psnr_mean"], row["lpips_mean"], marker="X", s=140, edgecolor="black")
plt.xlabel("PSNR (dB)")
plt.ylabel("LPIPS")
plt.title("PSNR vs LPIPS (per-image scatter; X = method mean)")
plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "psnr_vs_lpips.png", dpi=200)
plt.close()

print(f"Saved plots to: {PLOTS_DIR}")

# -------------------------------------------------------------------
# LaTeX summary table
# -------------------------------------------------------------------
tex_out = METRICS_DIR / "fusion_summary.tex"
with open(tex_out, "w") as f:
    f.write("% Auto-generated SR summary table\n")
    f.write("\\begin{tabular}{lrrrrrr}\n")
    f.write("\\toprule\n")
    f.write("Method & PSNR (mean) & PSNR (std) & SSIM (mean) & SSIM (std) & LPIPS (mean) & LPIPS (std) \\\\\n")
    f.write("\\midrule\n")
    for _, r in summary_df.iterrows():
        # use get with fallback to nan to avoid KeyError
        p_mean = r.get("psnr_mean", np.nan)
        p_std = r.get("psnr_std", np.nan)
        s_mean = r.get("ssim_mean", np.nan)
        s_std = r.get("ssim_std", np.nan)
        l_mean = r.get("lpips_mean", np.nan)
        l_std = r.get("lpips_std", np.nan)
        f.write(f"{r['method']} & {p_mean:.3f} & {p_std:.3f} & {s_mean:.4f} & {s_std:.4f} & {l_mean:.4f} & {l_std:.4f} \\\\\n")
    f.write("\\bottomrule\n")
    f.write("\\end{tabular}\n")

print(f"LaTeX table saved to: {tex_out}")
print("\n✔ Summary complete.")
