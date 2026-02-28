# src/fusion/gen_error_maps.py
"""
Generate rule-based confidence maps using:
 - HR from data/patches_512/hr/
 - Classical SR from results/classical/...
 - Deep SR from results/srcnn_v3/... and srresnet_v3/...
"""

import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]

# ==== FIXED PATHS (correct ones) ====
HR_DIR = PROJECT_ROOT / "data" / "patches_512" / "hr"

CLASSICAL_DIRS = {
    "bicubic": PROJECT_ROOT / "results" / "classical" / "bicubic" / "images",
    "lanczos": PROJECT_ROOT / "results" / "classical" / "lanczos_images",
    "wavelet": PROJECT_ROOT / "results" / "classical" / "wavelet_images",
}

DEEP_DIRS = {
    "srcnn_v3": PROJECT_ROOT / "results" / "srcnn_v3" / "images",
    "srresnet_v3": PROJECT_ROOT / "results" / "srresnet_v3" / "images",
}

CONF_OUT = PROJECT_ROOT / "results" / "confidence_maps"
CONF_OUT.mkdir(parents=True, exist_ok=True)

EPS = 1e-6
SMOOTH_SIGMA = 1.2
KERNEL = (7, 7)

START_ID = 0
END_ID = 1999


def load_rgb_uint8(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def find_img(folder, base):
    for pat in [f"{base}*.png", f"{base}*.jpg"]:
        m = sorted(folder.glob(pat))
        if m:
            return m[0]
    return None


def compute_conf(hr, cla, dep):
    hr = hr.astype(np.float32)
    cla = cla.astype(np.float32)
    dep = dep.astype(np.float32)

    err_d = np.mean(np.abs(hr - dep), axis=2)
    err_c = np.mean(np.abs(hr - cla), axis=2)

    raw = (err_c - err_d) / (err_c + err_d + EPS)
    conf = (raw + 1) / 2
    conf = np.clip(conf, 0, 1)

    # smooth
    conf8 = (conf * 255).astype(np.uint8)
    conf8 = cv2.GaussianBlur(conf8, KERNEL, SMOOTH_SIGMA)
    conf = conf8.astype(np.float32) / 255.0

    return conf


def main():

    for c_name, c_folder in CLASSICAL_DIRS.items():
        for d_name, d_folder in DEEP_DIRS.items():

            combo = f"{c_name}__{d_name}"
            out_dir = CONF_OUT / combo
            out_dir.mkdir(parents=True, exist_ok=True)

            print(f"\n=== Generating confidence: {combo} ===")

            for idx in tqdm(range(START_ID, END_ID + 1)):
                base = f"pair_{idx:05d}"
                hr_path = HR_DIR / f"{base}_hr.png"

                if not hr_path.exists():
                    tqdm.write(f"Missing HR: {hr_path}")
                    continue

                cla_path = find_img(c_folder, base)
                dep_path = find_img(d_folder, base)

                if cla_path is None or dep_path is None:
                    tqdm.write(f"Missing SR for {base}")
                    continue

                hr = load_rgb_uint8(hr_path)
                cla = load_rgb_uint8(cla_path)
                dep = load_rgb_uint8(dep_path)

                if hr is None or cla is None or dep is None:
                    tqdm.write(f"Corrupt or missing image for {base}")
                    continue

                # all must be same resolution 512×512
                if cla.shape[:2] != hr.shape[:2]:
                    cla = cv2.resize(cla, (hr.shape[1], hr.shape[0]))
                if dep.shape[:2] != hr.shape[:2]:
                    dep = cv2.resize(dep, (hr.shape[1], hr.shape[0]))

                conf = compute_conf(hr, cla, dep)

                np.save(out_dir / f"{base}.npy", conf)
                cv2.imwrite(str(out_dir / f"{base}.png"), (conf * 255).astype(np.uint8))

    print("\n✔ All confidence maps generated successfully.")


if __name__ == "__main__":
    main()
