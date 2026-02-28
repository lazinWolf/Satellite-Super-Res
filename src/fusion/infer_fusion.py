# src/fusion/infer_fusion.py
"""
Fuse classical + deep SR using rule-based confidence maps.
"""

import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]

# classical/deep dirs (unchanged)
CLASSICAL_DIRS = {
    "bicubic": PROJECT_ROOT / "results" / "classical" / "bicubic" / "images",
    "lanczos": PROJECT_ROOT / "results" / "classical" / "lanczos_images",
    "wavelet": PROJECT_ROOT / "results" / "classical" / "wavelet_images",
}

DEEP_DIRS = {
    "srcnn_v3": PROJECT_ROOT / "results" / "srcnn_v3" / "images",
    "srresnet_v3": PROJECT_ROOT / "results" / "srresnet_v3" / "images",
}

CONF_DIR = PROJECT_ROOT / "results" / "confidence_maps"
OUT_DIR = PROJECT_ROOT / "results" / "outputs" / "hybrid"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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


def main():
    for c_name, c_folder in CLASSICAL_DIRS.items():
        for d_name, d_folder in DEEP_DIRS.items():

            combo = f"{c_name}__{d_name}"
            outdir = OUT_DIR / combo
            outdir.mkdir(parents=True, exist_ok=True)

            print(f"\n=== Fusing: {combo} ===")

            for idx in tqdm(range(START_ID, END_ID + 1)):
                base = f"pair_{idx:05d}"

                cla_path = find_img(c_folder, base)
                dep_path = find_img(d_folder, base)
                conf_path = CONF_DIR / combo / f"{base}.npy"

                if cla_path is None or dep_path is None or not conf_path.exists():
                    continue

                cla = load_rgb_uint8(cla_path)
                dep = load_rgb_uint8(dep_path)
                conf = np.load(conf_path)

                if cla is None or dep is None:
                    continue

                h, w = conf.shape[:2]
                if cla.shape[:2] != (h, w):
                    cla = cv2.resize(cla, (w, h))
                if dep.shape[:2] != (h, w):
                    dep = cv2.resize(dep, (w, h))

                conf = conf[..., None]
                hybrid = conf * dep.astype(np.float32) + (1 - conf) * cla.astype(np.float32)
                hybrid = np.clip(hybrid, 0, 255).astype(np.uint8)

                cv2.imwrite(
                    str(outdir / f"{base}.png"),
                    cv2.cvtColor(hybrid, cv2.COLOR_RGB2BGR)
                )

    print("\n✔ Hybrid fusion completed successfully.")


if __name__ == "__main__":
    main()
