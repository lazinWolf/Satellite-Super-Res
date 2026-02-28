#!/usr/bin/env python3
"""
create_splits_in_subset.py

Scan data/subset_2 for pair_XXXXX_lr.png / pair_XXXXX_hr.png,
create train/val/internal CSVs and save them to data/subset_2/splits_csv/
with correct relative paths like: data/subset_2/pair_00001_lr.png

Run from project root:
    python create_splits_in_subset.py

Optional args:
    --val_frac 0.1 --int_frac 0.1 --seed 42
"""
import argparse
import random
import csv
from pathlib import Path
import re
import sys

def find_ids(data_dir: Path):
    ids = set()
    for p in data_dir.glob("pair_*_lr.png"):
        m = re.match(r"pair_(\d+)_lr\.png$", p.name)
        if m:
            ids.add(m.group(1))
    return sorted(ids)

def build_rows(ids, data_dir):
    rows = []
    for id in ids:
        # relative path from project root (so training scripts can use them directly)
        lr_rel = Path("data") / data_dir.name / f"pair_{id}_lr.png"
        hr_rel = Path("data") / data_dir.name / f"pair_{id}_hr.png"
        lr_abs = data_dir / f"pair_{id}_lr.png"
        hr_abs = data_dir / f"pair_{id}_hr.png"
        if lr_abs.exists() and hr_abs.exists():
            rows.append({
                "id": id,
                "lr": lr_rel.as_posix(),
                "hr": hr_rel.as_posix()
            })
        else:
            print(f"⚠️  Missing pair for ID {id}: "
                  f"{'LR missing' if not lr_abs.exists() else ''} "
                  f"{'HR missing' if not hr_abs.exists() else ''}")
    return rows

def write_csv(rows, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "lr", "hr"])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/subset_2", help="Path to subset_2 (relative to project root)")
    parser.add_argument("--val-frac", type=float, default=0.10, help="Fraction for validation set")
    parser.add_argument("--int-frac", type=float, default=0.10, help="Fraction for internal test set")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--shuffle", action="store_true", help="Shuffle ids (default: True)")
    args = parser.parse_args()

    project_root = Path.cwd()
    data_dir = project_root / Path(args.data_dir)
    if not data_dir.exists():
        print(f"ERROR: data directory not found: {data_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Scanning: {data_dir.resolve()}")

    ids = find_ids(data_dir)
    print(f"Found {len(ids)} candidate IDs (from LR filenames).")

    random.seed(args.seed)
    if args.shuffle:
        random.shuffle(ids)
    else:
        # still shuffle for reproducibility (older scripts used seed)
        random.shuffle(ids)

    n = len(ids)
    n_val = int(n * args.val_frac)
    n_int = int(n * args.int_frac)
    n_train = n - n_val - n_int
    if n_train <= 0:
        print("ERROR: not enough images for the requested split fractions", file=sys.stderr)
        sys.exit(1)

    train_ids = ids[:n_train]
    val_ids = ids[n_train:n_train + n_val]
    int_ids = ids[n_train + n_val:n_train + n_val + n_int]

    print(f"Split sizes -> Train: {len(train_ids)}, Val: {len(val_ids)}, Internal: {len(int_ids)}")

    # build rows and automatically skip missing pairs
    train_rows = build_rows(train_ids, data_dir)
    val_rows = build_rows(val_ids, data_dir)
    int_rows = build_rows(int_ids, data_dir)

    out_dir = data_dir / "splits_csv"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_csv = out_dir / "train.csv"
    val_csv = out_dir / "val.csv"
    int_csv = out_dir / "internal_test.csv"

    write_csv(train_rows, train_csv)
    write_csv(val_rows, val_csv)
    write_csv(int_rows, int_csv)

    print("✔ CSV files written to:", out_dir)
    print(f" - {train_csv} ({len(train_rows)} entries)")
    print(f" - {val_csv} ({len(val_rows)} entries)")
    print(f" - {int_csv} ({len(int_rows)} entries)")
    print("\nSample lines (first 3 of train.csv):")
    with train_csv.open() as f:
        for i, ln in enumerate(f):
            print(ln.strip())
            if i >= 3:
                break

if __name__ == "__main__":
    main()
