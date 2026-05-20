"""
scripts/utils/dataset.py
-------------------------
PyTorch Dataset classes and DataLoader factory for deepfake detection.
Supports frame-level (single image) and video-level (sequence) modes.
"""

import os
import cv2
import torch
import numpy as np
from pathlib import Path
from typing import Optional, Tuple
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2

LABEL_MAP = {"real": 0, "fake": 1}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def get_train_transforms(image_size=224):
    return A.Compose([
        A.Resize(image_size, image_size),
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(rotate_limit=10, p=0.5),
        A.OneOf([
            A.ImageCompression(quality_lower=60, p=1.0),
            A.GaussNoise(var_limit=(10, 50), p=1.0),
            A.GaussianBlur(blur_limit=(3, 7), p=1.0),
        ], p=0.4),
        A.ColorJitter(brightness=0.2, contrast=0.2, p=0.4),
        A.CoarseDropout(max_holes=8, max_height=16, max_width=16, p=0.2),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])


def get_val_transforms(image_size=224):
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])


class DeepfakeFrameDataset(Dataset):
    """Frame-level dataset. Root must contain real/ and fake/ subdirs."""

    def __init__(self, root, transform=None, image_size=224):
        self.transform = transform or get_val_transforms(image_size)
        self.samples = []
        for label_name, label_idx in LABEL_MAP.items():
            d = Path(root) / label_name
            if d.exists():
                for p in sorted(d.iterdir()):
                    if p.suffix.lower() in IMAGE_EXTS:
                        self.samples.append((str(p), label_idx))
        if not self.samples:
            raise RuntimeError(f"No images found in {root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        return self.transform(image=img)["image"], label

    def class_counts(self):
        c = {0: 0, 1: 0}
        for _, l in self.samples:
            c[l] += 1
        return {"real": c[0], "fake": c[1]}


class DeepfakeVideoDataset(Dataset):
    """
    Video-level dataset returning frame sequences.
    Frames named: {video_id}_frame{N}.jpg
    Returns (T, C, H, W) tensor.
    """

    def __init__(self, root, transform=None, frames_per_video=20, image_size=224):
        self.transform = transform or get_val_transforms(image_size)
        self.frames_per_video = frames_per_video
        self.videos = {}

        for label_name, label_idx in LABEL_MAP.items():
            d = Path(root) / label_name
            if not d.exists():
                continue
            for p in sorted(d.iterdir()):
                if p.suffix.lower() not in IMAGE_EXTS:
                    continue
                vid_id = "_".join(p.stem.split("_")[:-1]) or p.stem
                key = (label_name, vid_id)
                if key not in self.videos:
                    self.videos[key] = ([], label_idx)
                self.videos[key][0].append(str(p))

        self.video_list = list(self.videos.items())

    def __len__(self):
        return len(self.video_list)

    def _load_frames(self, paths):
        n = len(paths)
        idxs = [int(i * n / self.frames_per_video) for i in range(min(self.frames_per_video, n))]
        tensors = []
        for i in idxs:
            img = cv2.cvtColor(cv2.imread(paths[i]), cv2.COLOR_BGR2RGB)
            tensors.append(self.transform(image=img)["image"])
        while len(tensors) < self.frames_per_video:
            tensors.append(tensors[-1])
        return torch.stack(tensors)

    def __getitem__(self, idx):
        (_, _), (frame_paths, label) = self.video_list[idx]
        return self._load_frames(sorted(frame_paths)), label


def build_dataloaders(config):
    """Build train/val/test DataLoaders from YAML config dict."""
    img_size = config["data"]["image_size"]
    batch    = config["training"]["batch_size"]
    workers  = config["hardware"]["num_workers"]
    use_seq  = config["model"]["name"] == "EfficientNetLSTM"
    T        = config["model"].get("frames_per_video", 20)

    Cls = DeepfakeVideoDataset if use_seq else DeepfakeFrameDataset
    extra = {"frames_per_video": T} if use_seq else {}

    train_ds = Cls(config["paths"]["train_dir"], get_train_transforms(img_size), **extra)
    val_ds   = Cls(config["paths"]["val_dir"],   get_val_transforms(img_size),   **extra)
    test_ds  = Cls(config["paths"]["test_dir"],  get_val_transforms(img_size),   **extra)

    def mkloader(ds, shuffle):
        return DataLoader(ds, batch_size=batch, shuffle=shuffle,
                          num_workers=workers, pin_memory=True, drop_last=shuffle)

    return mkloader(train_ds, True), mkloader(val_ds, False), mkloader(test_ds, False)
