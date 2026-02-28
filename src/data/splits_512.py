# src/data/create_splits_lr_hr.py
import argparse
from pathlib import Path
import json
import random
import shutil
import sys

def find_pairs(lr_dir: Path, hr_dir: Path):
    """Return sorted list of base ids that have both lr and hr (case-insensitive)."""
    lr_map = {}
    for p in lr_dir.glob("*"):
        if not p.is_file(): 
            continue
        stem_low = p.stem.lower()
        # remove trailing _lr if present
        if stem_low.endswith("_lr"):
            base = p.stem[:-3]
        else:
            base = p.stem
        lr_map[base] = p.name

    hr_map = {}
    for p in hr_dir.glob("*"):
        if not p.is_file():
            continue
        stem_low = p.stem.lower()
        if stem_low.endswith("_hr"):
            base = p.stem[:-3]
        else:
            base = p.stem
        hr_map[base] = p.name

    # intersection (keep base names that exist in both)
    common = sorted(set(lr_map.keys()) & set(hr_map.keys()))
    return common, lr_map, hr_map

def write_textlist(path: Path, entries):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for e in sorted(entries):
            f.write(e + "\n")

def main():
    parser = argparse.ArgumentParser(description="Create train/val/test splits for LR/HR paired dataset.")
    parser.add_argument("--root", type=str, default="data/patches_512", help="Root folder containing lr/ and hr/ subfolders")
    parser.add_argument("--train", type=float, default=0.6, help="Train ratio")
    parser.add_argument("--val", type=float, default=0.2, help="Val ratio")
    parser.add_argument("--test", type=float, default=0.2, help="Test ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--copy", action="store_true", help="Copy files into data/patches_512/splits/<split>/(lr|hr)/")
    parser.add_argument("--ext", type=str, default=".png", help="Preferred extension for outputs in split lists (default .png)")
    args = parser.parse_args()

    root = Path(args.root)
    lr_dir = root / "lr"
    hr_dir = root / "hr"
    if not lr_dir.exists() or not hr_dir.exists():
        print(f"Error: lr and hr folders must exist under {root}. Found lr: {lr_dir.exists()}, hr: {hr_dir.exists()}")
        sys.exit(1)

    common, lr_map, hr_map = find_pairs(lr_dir, hr_dir)
    n = len(common)
    if n == 0:
        print("No matching LR-HR pairs found. Check filenames (expected *_lr / *_hr or matching stems).")
        sys.exit(1)

    print(f"Found {n} matched LR-HR pairs (examples): {common[:10]}")

    # validate ratios
    total = args.train + args.val + args.test
    if abs(total - 1.0) > 1e-6:
        print("Train/Val/Test ratios must sum to 1.0")
        sys.exit(1)

    random.seed(args.seed)
    random.shuffle(common)

    n_train = int(n * args.train)
    n_val = int(n * args.val)
    train_bases = common[:n_train]
    val_bases = common[n_train:n_train + n_val]
    test_bases = common[n_train + n_val:]

    splits = {"train": train_bases, "val": val_bases, "test": test_bases}

    # save JSON with base ids
    out_json = root / "splits.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)
    print("Saved splits JSON ->", out_json)

    # write per-split lists (separate lr/hr files)
    split_lists_dir = root / "split_lists"
    split_lists_dir.mkdir(parents=True, exist_ok=True)
    for name, bases in splits.items():
        lr_names = [lr_map[b] for b in bases]
        hr_names = [hr_map[b] for b in bases]
        write_textlist(split_lists_dir / f"{name}_lr.txt", lr_names)
        write_textlist(split_lists_dir / f"{name}_hr.txt", hr_names)
        print(f"Wrote {len(bases)} entries to {split_lists_dir / (name + '_lr.txt')} and {split_lists_dir / (name + '_hr.txt')}")

    # optional: copy files into structured folders
    if args.copy:
        print("Copying files into splits folder (this may take time)...")
        splits_root = root / "splits"
        for split in ("train", "val", "test"):
            for sub in ("lr", "hr"):
                (splits_root / split / sub).mkdir(parents=True, exist_ok=True)

        for split, bases in splits.items():
            for b in bases:
                lr_name = lr_map[b]
                hr_name = hr_map[b]
                src_lr = lr_dir / lr_name
                src_hr = hr_dir / hr_name
                dst_lr = splits_root / split / "lr" / lr_name
                dst_hr = splits_root / split / "hr" / hr_name
                # copy preserving metadata
                shutil.copy2(src_lr, dst_lr)
                shutil.copy2(src_hr, dst_hr)
        print("Copy complete. Splits copied to:", splits_root)

    print("Done. Summary:")
    print(f"  total pairs: {n}")
    print(f"  train: {len(train_bases)}, val: {len(val_bases)}, test: {len(test_bases)}")
    print("Files written in:", split_lists_dir, "and", out_json)

if __name__ == "__main__":
    main()
