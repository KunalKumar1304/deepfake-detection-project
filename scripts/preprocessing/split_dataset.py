"""
scripts/preprocessing/split_dataset.py
----------------------------------------
Split a flat directory of images into train/val/test maintaining class balance.

Usage:
    python scripts/preprocessing/split_dataset.py \
        --real_dir data/raw/real_faces \
        --fake_dir data/raw/fake_faces \
        --output   data \
        --train    0.70 --val 0.15 --test 0.15
"""

import os
import shutil
import random
import argparse
import logging
from pathlib import Path

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def get_images(d):
    return sorted(str(p) for p in Path(d).rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def split_list(items, ratios, seed=42):
    random.seed(seed)
    s = items.copy()
    random.shuffle(s)
    n = len(s)
    a = int(n * ratios[0])
    b = int(n * ratios[1])
    return s[:a], s[a:a+b], s[a+b:]


def copy_files(files, dest):
    os.makedirs(dest, exist_ok=True)
    for src in files:
        shutil.copy2(src, os.path.join(dest, Path(src).name))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--real_dir", required=True)
    p.add_argument("--fake_dir", required=True)
    p.add_argument("--output",   default="data")
    p.add_argument("--train",    type=float, default=0.70)
    p.add_argument("--val",      type=float, default=0.15)
    p.add_argument("--test",     type=float, default=0.15)
    p.add_argument("--seed",     type=int,   default=42)
    args = p.parse_args()

    assert abs(args.train + args.val + args.test - 1.0) < 1e-6
    ratios = (args.train, args.val, args.test)

    print(f"\n{'='*52}")
    print("  Dataset Split Summary")
    print(f"{'='*52}")

    for label, src in [("real", args.real_dir), ("fake", args.fake_dir)]:
        imgs = get_images(src)
        log.info(f"Found {len(imgs)} {label} images")
        tr, va, te = split_list(imgs, ratios, args.seed)
        for split, lst in [("train", tr), ("val", va), ("test", te)]:
            dest = os.path.join(args.output, split, label)
            copy_files(lst, dest)
            print(f"  {split:5s}/{label:4s}: {len(lst):>6,} → {dest}")

    print(f"{'='*52}\n")


if __name__ == "__main__":
    main()
