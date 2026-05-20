"""
scripts/preprocessing/extract_faces.py
----------------------------------------
Extract face crops from raw video files using MTCNN detector.
Saves 224x224 face JPEGs into data/{split}/{label}/ directories.

Usage:
    python scripts/preprocessing/extract_faces.py \
        --input  data/raw/FaceForensics/fake_videos \
        --output data \
        --split  train \
        --label  fake \
        --frames 20
"""

import os
import cv2
import argparse
import logging
from pathlib import Path
from typing import List, Optional

import numpy as np
from PIL import Image
from tqdm import tqdm
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


class FaceExtractor:
    def __init__(self, image_size=224, face_margin=0.3, frames_per_video=20, device=None):
        self.image_size = image_size
        self.face_margin = face_margin
        self.frames_per_video = frames_per_video
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        try:
            from facenet_pytorch import MTCNN
            self.detector = MTCNN(keep_all=False, device=self.device,
                                  post_process=False, select_largest=True)
            log.info(f"MTCNN loaded on {self.device}")
        except ImportError:
            self.detector = None
            log.warning("facenet-pytorch not installed; skipping face detection (full frame used)")

    def _sample_indices(self, total):
        n = min(self.frames_per_video, total)
        return [int(i * total / n) for i in range(n)]

    def _add_margin(self, box, w, h):
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        mx, my = int(bw * self.face_margin), int(bh * self.face_margin)
        return max(0, x1 - mx), max(0, y1 - my), min(w, x2 + mx), min(h, y2 + my)

    def extract_from_video(self, video_path: str, output_dir: str) -> int:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return 0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        os.makedirs(output_dir, exist_ok=True)
        stem = Path(video_path).stem
        saved = 0

        for idx in self._sample_indices(total):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                continue
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w = frame_rgb.shape[:2]
            crop = frame_rgb

            if self.detector is not None:
                pil = Image.fromarray(frame_rgb)
                boxes, _ = self.detector.detect(pil)
                if boxes is not None and len(boxes) > 0:
                    x1, y1, x2, y2 = [int(v) for v in boxes[0]]
                    x1, y1, x2, y2 = self._add_margin((x1, y1, x2, y2), w, h)
                    crop = frame_rgb[y1:y2, x1:x2]
                    if crop.size == 0:
                        crop = frame_rgb

            face = cv2.resize(crop, (self.image_size, self.image_size))
            out_path = os.path.join(output_dir, f"{stem}_f{idx:05d}.jpg")
            cv2.imwrite(out_path, cv2.cvtColor(face, cv2.COLOR_RGB2BGR))
            saved += 1

        cap.release()
        return saved

    def process_directory(self, input_dir: str, output_dir: str) -> dict:
        exts = {".mp4", ".avi", ".mov", ".mkv"}
        videos = [str(p) for p in Path(input_dir).rglob("*") if p.suffix.lower() in exts]
        if not videos:
            log.warning(f"No videos found in {input_dir}")
            return {"total": 0, "faces": 0}

        log.info(f"Processing {len(videos)} videos...")
        total_faces, failed = 0, 0
        for vp in tqdm(videos, desc="Extracting faces"):
            try:
                total_faces += self.extract_from_video(vp, output_dir)
            except Exception as e:
                log.error(f"Failed {vp}: {e}")
                failed += 1

        return {"total": len(videos), "faces": total_faces, "failed": failed}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input",  required=True)
    p.add_argument("--output", default="data")
    p.add_argument("--split",  default="train", choices=["train", "val", "test"])
    p.add_argument("--label",  default="fake",  choices=["real", "fake"])
    p.add_argument("--frames", type=int, default=20)
    p.add_argument("--size",   type=int, default=224)
    p.add_argument("--margin", type=float, default=0.3)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    out = os.path.join(args.output, args.split, args.label)
    extractor = FaceExtractor(args.size, args.margin, args.frames, args.device)
    stats = extractor.process_directory(args.input, out)

    print(f"\n{'='*46}\n  Face Extraction Done\n{'='*46}")
    print(f"  Videos:  {stats['total']}")
    print(f"  Faces:   {stats['faces']}")
    print(f"  Failed:  {stats.get('failed', 0)}")
    print(f"  Output:  {out}\n{'='*46}")


if __name__ == "__main__":
    main()
