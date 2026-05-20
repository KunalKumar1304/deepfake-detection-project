"""
scripts/preprocessing/split_frames.py
---------------------------------------
Splits already-extracted frames into train/val/test
at the VIDEO level (no data leakage).

Groups frames by video ID, then splits VIDEO groups:
  70% videos → train
  15% videos → val
  15% videos → test

Usage:
    python scripts/preprocessing/split_frames.py \
        --real_dir  data/real \
        --fake_dir  data/fake \
        --output    data \
        --train     0.70 \
        --val       0.15 \
        --test      0.15
"""

import os
import shutil
import random
import argparse
from pathlib import Path
from collections import defaultdict

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def group_frames_by_video(folder):
    """
    Group frame files by their video ID.
    Works for filenames like:
        real_0001_f00000.jpg  → video ID = real_0001
        fake_0023_f00380.jpg  → video ID = fake_0023
    """
    groups = defaultdict(list)
    for p in sorted(Path(folder).iterdir()):
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        # video ID = everything before the last underscore+suffix
        # e.g. real_0001_f00000 → real_0001
        parts = p.stem.rsplit("_", 1)
        vid_id = parts[0] if len(parts) == 2 else p.stem
        groups[vid_id].append(str(p))
    return groups


def split_groups(groups_dict, train_r, val_r, seed=42):
    """Split video groups into train / val / test."""
    random.seed(seed)
    keys = list(groups_dict.keys())
    random.shuffle(keys)

    n       = len(keys)
    n_train = int(n * train_r)
    n_val   = int(n * val_r)

    train_keys = keys[:n_train]
    val_keys   = keys[n_train : n_train + n_val]
    test_keys  = keys[n_train + n_val:]

    return train_keys, val_keys, test_keys


def copy_frames(keys, groups, dest_dir):
    """Copy all frames for given video keys into dest_dir."""
    os.makedirs(dest_dir, exist_ok=True)
    count = 0
    for key in keys:
        for fpath in groups[key]:
            shutil.copy2(fpath, os.path.join(dest_dir, Path(fpath).name))
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real_dir", required=True,
                        help="Folder with all real frames e.g. data/real")
    parser.add_argument("--fake_dir", required=True,
                        help="Folder with all fake frames e.g. data/fake")
    parser.add_argument("--output",   default="data",
                        help="Output base folder")
    parser.add_argument("--train",    type=float, default=0.70)
    parser.add_argument("--val",      type=float, default=0.15)
    parser.add_argument("--test",     type=float, default=0.15)
    parser.add_argument("--seed",     type=int,   default=42)
    args = parser.parse_args()

    assert abs(args.train + args.val + args.test - 1.0) < 1e-5, \
        "ERROR: train + val + test must equal 1.0"

    print("\n" + "="*58)
    print("  Frame Splitter — Video-Level Split (No Data Leakage)")
    print("="*58)

    total_copied = 0

    for label, src_dir in [("real", args.real_dir),
                            ("fake", args.fake_dir)]:

        print(f"\n  Processing [{label.upper()}] from: {src_dir}")

        # Step 1: Group frames by video ID
        groups = group_frames_by_video(src_dir)
        total_frames = sum(len(v) for v in groups.values())

        print(f"  Found {len(groups)} videos  →  {total_frames} frames total")

        # Step 2: Split at VIDEO level
        train_keys, val_keys, test_keys = split_groups(
            groups, args.train, args.val, args.seed
        )

        print(f"  Split  →  train:{len(train_keys)} | "
              f"val:{len(val_keys)} | test:{len(test_keys)} videos")

        # Step 3: Copy frames into correct folders
        splits = [
            ("train", train_keys),
            ("val",   val_keys),
            ("test",  test_keys),
        ]

        for split_name, keys in splits:
            dest = os.path.join(args.output, split_name, label)
            n = copy_frames(keys, groups, dest)
            total_copied += n
            print(f"    {split_name:5s}/{label:4s}  →  {n:>6,} frames  →  {dest}")

    # Final summary
    print("\n" + "="*58)
    print("  Done! Final structure:")
    print("="*58)

    for split in ["train", "val", "test"]:
        for label in ["real", "fake"]:
            path = os.path.join(args.output, split, label)
            if os.path.exists(path):
                n = len([f for f in os.listdir(path)
                         if Path(f).suffix.lower() in IMAGE_EXTS])
                print(f"  data/{split:5s}/{label:4s}/  →  {n:>6,} frames")

    print(f"\n  Total frames copied : {total_copied:,}")
    print("="*58)
    print("""
  Next command to run:
    python scripts/training/train.py \\
        --config models/configs/efficientnet_config.yaml
    """)


if __name__ == "__main__":
    main()