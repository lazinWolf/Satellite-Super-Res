# src/data/create_splits.py

import json
import random
from pathlib import Path
from collections import defaultdict

random.seed(42)

PATCH_DIR = Path("data/patches/hr")   # folder containing patch files like pair_00000_000.png
OUT_JSON = Path("data/patches/splits.json")
OUT_TXT_DIR = Path("data/patches/split_lists")
OUT_TXT_DIR.mkdir(parents=True, exist_ok=True)

# split ratios
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

# collect tile -> list(patch filenames)
tile_to_patches = defaultdict(list)
for p in PATCH_DIR.glob("*.png"):
    # p.stem is filename without extension, e.g., "pair_00000_000"
    stem = p.stem
    if "_" not in stem:
        # fallback: treat whole stem as tile id (rare)
        tile = stem
    else:
        # rsplit once from right to remove patch id
        tile = stem.rsplit("_", 1)[0]
    tile_to_patches[tile].append(p.name)

tiles = sorted(tile_to_patches.keys())
n_tiles = len(tiles)

if n_tiles == 0:
    raise SystemExit(f"No patch files found in {PATCH_DIR}. Run extract_patches.py first.")

print(f"Found {n_tiles} unique tiles. Example tiles (first 10): {tiles[:10]}")

# shuffle tiles (deterministic because of seed)
random.shuffle(tiles)

n_train = int(TRAIN_RATIO * n_tiles)
n_val = int(VAL_RATIO * n_tiles)
# ensure everyone assigned (remainder to test)
train_tiles = tiles[:n_train]
val_tiles = tiles[n_train:n_train + n_val]
test_tiles = tiles[n_train + n_val:]

# if ratios produce empty splits, adjust minimally
if len(train_tiles) == 0 and n_tiles > 0:
    train_tiles = tiles[:max(1, n_tiles - 2)]
    val_tiles = tiles[len(train_tiles):len(train_tiles)+1]
    test_tiles = tiles[len(train_tiles)+1:]

summary = {
    "n_tiles": n_tiles,
    "counts": {"train_tiles": len(train_tiles), "val_tiles": len(val_tiles), "test_tiles": len(test_tiles)}
}

# write JSON of tile lists
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
with open(OUT_JSON, "w") as fh:
    json.dump({"train": train_tiles, "val": val_tiles, "test": test_tiles}, fh, indent=2)

# also write per-split patch filename lists for convenience and quick dataloader use
def write_patch_list(split_name, split_tiles):
    lines = []
    for t in split_tiles:
        for name in tile_to_patches[t]:
            lines.append(name)
    out_path = OUT_TXT_DIR / f"{split_name}.txt"
    with open(out_path, "w") as fh:
        fh.write("\n".join(sorted(lines)))
    print(f"Wrote {len(lines)} patch names to {out_path}")

write_patch_list("train", train_tiles)
write_patch_list("val", val_tiles)
write_patch_list("test", test_tiles)

print("Saved tile splits to", OUT_JSON)
print("Summary:", summary)
