"""
scripts/utils/generate_dataset.py
----------------------------------
Generates 2000+ synthetic face images for testing the pipeline.
Real images: warm skin tones, natural texture
Fake images: cool/blue tint + DCT-like frequency artifacts (GAN signature simulation)

Usage:
    python scripts/utils/generate_dataset.py --total 2000 --output data
"""

import os
import argparse
import logging
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def draw_face(img, cx, cy, rx, ry):
    """Draw a simple oval face region."""
    Y, X = np.ogrid[:img.shape[0], :img.shape[1]]
    return ((Y - cy) ** 2 / ry ** 2 + (X - cx) ** 2 / rx ** 2) < 1.0


def generate_real_face(idx: int, size: int = 224) -> np.ndarray:
    """Simulate a real face: warm skin tones, natural noise, soft gradients."""
    np.random.seed(idx * 7 + 1)
    img = np.zeros((size, size, 3), dtype=np.float32)

    # Background gradient
    for i in range(size):
        img[i, :, 0] = 0.35 + 0.15 * i / size
        img[i, :, 1] = 0.28 + 0.10 * i / size
        img[i, :, 2] = 0.20 + 0.08 * i / size

    # Face oval - warm skin
    cx, cy = size // 2, size // 2
    rx, ry = int(size * 0.30), int(size * 0.38)
    mask = draw_face(img, cx, cy, rx, ry)
    skin_r = 0.78 + np.random.uniform(-0.05, 0.05)
    skin_g = 0.58 + np.random.uniform(-0.05, 0.05)
    skin_b = 0.44 + np.random.uniform(-0.05, 0.05)
    noise = np.random.randn(size, size, 3) * 0.025
    img[mask, 0] = np.clip(skin_r + noise[mask, 0], 0, 1)
    img[mask, 1] = np.clip(skin_g + noise[mask, 1], 0, 1)
    img[mask, 2] = np.clip(skin_b + noise[mask, 2], 0, 1)

    # Eyes
    for ex in [int(cx - rx * 0.45), int(cx + rx * 0.45)]:
        ey = int(cy - ry * 0.15)
        Y, X = np.ogrid[:size, :size]
        eye_mask = ((Y - ey) ** 2 / 64 + (X - ex) ** 2 / 100) < 1.0
        img[eye_mask] = [0.15, 0.10, 0.08]

    # Natural lighting variation
    light = np.random.uniform(0.92, 1.08, (1, size, 3))
    img = np.clip(img * light, 0, 1)

    return (img * 255).astype(np.uint8)


def generate_fake_face(idx: int, size: int = 224) -> np.ndarray:
    """Simulate a deepfake: cool tint, DCT artifacts, blending seam."""
    np.random.seed(idx * 13 + 3)
    img = np.zeros((size, size, 3), dtype=np.float32)

    # Background - slightly different from real
    for i in range(size):
        img[i, :, 0] = 0.28 + 0.10 * i / size
        img[i, :, 1] = 0.30 + 0.12 * i / size
        img[i, :, 2] = 0.38 + 0.15 * i / size

    # Face oval - cooler/bluer skin (GAN-typical)
    cx, cy = size // 2, size // 2
    rx, ry = int(size * 0.30), int(size * 0.38)
    mask = draw_face(img, cx, cy, rx, ry)
    skin_r = 0.68 + np.random.uniform(-0.04, 0.04)
    skin_g = 0.63 + np.random.uniform(-0.04, 0.04)
    skin_b = 0.72 + np.random.uniform(-0.04, 0.04)
    noise = np.random.randn(size, size, 3) * 0.018
    img[mask, 0] = np.clip(skin_r + noise[mask, 0], 0, 1)
    img[mask, 1] = np.clip(skin_g + noise[mask, 1], 0, 1)
    img[mask, 2] = np.clip(skin_b + noise[mask, 2], 0, 1)

    # DCT-like frequency artifacts (GAN fingerprint)
    x_lin = np.linspace(0, 8 * np.pi, size)
    freq_art = (np.sin(x_lin[:, None]) * np.cos(x_lin[None, :])) * 0.035
    img[:, :, 0] = np.clip(img[:, :, 0] + freq_art * 0.7, 0, 1)
    img[:, :, 1] = np.clip(img[:, :, 1] + freq_art * 0.5, 0, 1)

    # Blending seam artifact near jaw
    jaw_y = int(cy + ry * 0.55)
    seam_noise = np.random.randn(8, size, 3) * 0.06
    if jaw_y + 8 < size:
        img[jaw_y:jaw_y + 8, :, :] = np.clip(
            img[jaw_y:jaw_y + 8, :, :] + seam_noise, 0, 1
        )

    # Eyes (slightly off - asymmetric)
    for i, ex in enumerate([int(cx - rx * 0.44), int(cx + rx * 0.46)]):
        ey = int(cy - ry * 0.14)
        Y, X = np.ogrid[:size, :size]
        eye_mask = ((Y - ey) ** 2 / 60 + (X - ex) ** 2 / 95) < 1.0
        img[eye_mask] = [0.12, 0.09, 0.07]

    return (img * 255).astype(np.uint8)


def generate_dataset(total: int = 2000, output_dir: str = "data", image_size: int = 224,
                     train_ratio: float = 0.70, val_ratio: float = 0.15):
    """
    Generate synthetic dataset with `total` images (50% real, 50% fake).

    Split: train / val / test by ratio.
    Minimum: 2000 samples guaranteed.
    """
    total = max(total, 2000)
    n_per_class = total // 2
    n_train = int(n_per_class * train_ratio)
    n_val = int(n_per_class * val_ratio)
    n_test = n_per_class - n_train - n_val

    splits = [("train", n_train), ("val", n_val), ("test", n_test)]
    generators = {"real": generate_real_face, "fake": generate_fake_face}

    log.info(f"Generating {total} synthetic images ({n_per_class} real + {n_per_class} fake)")
    log.info(f"Split → train:{n_train*2} | val:{n_val*2} | test:{n_test*2} (per class)")

    total_created = 0
    summary = {}

    for label, gen_fn in generators.items():
        offset = 0
        for split, count in splits:
            out_dir = os.path.join(output_dir, split, label)
            os.makedirs(out_dir, exist_ok=True)
            desc = f"  {split:5s}/{label:4s}"

            for i in tqdm(range(count), desc=desc, leave=False):
                global_idx = offset + i + (0 if label == "real" else 100000)
                img_rgb = gen_fn(global_idx, image_size)
                img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
                fname = f"synthetic_{label}_{global_idx:07d}.jpg"
                cv2.imwrite(os.path.join(out_dir, fname), img_bgr,
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                total_created += 1

            summary[f"{split}/{label}"] = count
            offset += count

    # Print summary table
    print("\n" + "=" * 58)
    print("  ✅  Synthetic Dataset Generated Successfully")
    print("=" * 58)
    print(f"  {'Split/Label':<18} {'Count':>8}  {'Path'}")
    print("  " + "-" * 54)
    for key, count in summary.items():
        split, label = key.split("/")
        path = os.path.join(output_dir, split, label)
        print(f"  {key:<18} {count:>8}  {path}")
    print("  " + "-" * 54)
    print(f"  {'TOTAL':<18} {total_created:>8}")
    print("=" * 58)
    print("\n  ⚠️  SYNTHETIC data only — replace with real datasets")
    print("     for production. See docs/DATASETS.md for links.\n")
    return total_created


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic deepfake dataset")
    parser.add_argument("--total",      type=int,   default=2000)
    parser.add_argument("--output",     type=str,   default="data")
    parser.add_argument("--image_size", type=int,   default=224)
    parser.add_argument("--train_ratio",type=float, default=0.70)
    parser.add_argument("--val_ratio",  type=float, default=0.15)
    args = parser.parse_args()
    generate_dataset(args.total, args.output, args.image_size,
                     args.train_ratio, args.val_ratio)
