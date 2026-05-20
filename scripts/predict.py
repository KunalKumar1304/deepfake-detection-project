"""
scripts/predict.py
-------------------
Run deepfake detection on a single video or image file.

Usage:
    python scripts/predict.py \
        --input  path/to/video.mp4 \
        --model  models/checkpoints/best_model.pth \
        --config models/configs/efficientnet_config.yaml
"""

import os, sys, yaml, argparse, warnings
from pathlib import Path

import cv2, torch
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.model import build_model
from scripts.utils.dataset import get_val_transforms

warnings.filterwarnings("ignore")

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


class DeepfakePredictor:
    def __init__(self, model_path, config_path="models/configs/efficientnet_config.yaml",
                 device=None, threshold=0.5):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        self.threshold  = threshold
        self.img_size   = self.config["data"]["image_size"]
        self.frames_n   = self.config["model"].get("frames_per_video", 20)
        self.use_seq    = self.config["model"]["name"] == "EfficientNetLSTM"
        self.transform  = get_val_transforms(self.img_size)
        dev_str         = device or (self.config["hardware"]["device"]
                          if torch.cuda.is_available() else "cpu")
        self.device     = torch.device(dev_str)
        self.model      = build_model(self.config["model"]).to(self.device)
        ckpt = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        try:
            from facenet_pytorch import MTCNN
            self.detector = MTCNN(keep_all=False, device=self.device,
                                  post_process=False, select_largest=True)
        except ImportError:
            self.detector = None

    def _face_crop(self, frame_rgb):
        if self.detector is None:
            return frame_rgb
        try:
            boxes, _ = self.detector.detect(Image.fromarray(frame_rgb))
            if boxes is None:
                return frame_rgb
            h, w = frame_rgb.shape[:2]
            x1,y1,x2,y2 = [int(v) for v in boxes[0]]
            m = 0.3
            dx = int((x2-x1)*m); dy = int((y2-y1)*m)
            x1,y1 = max(0,x1-dx), max(0,y1-dy)
            x2,y2 = min(w,x2+dx), min(h,y2+dy)
            crop = frame_rgb[y1:y2, x1:x2]
            return crop if crop.size > 0 else frame_rgb
        except Exception:
            return frame_rgb

    def _prep(self, frame_rgb):
        face = cv2.resize(self._face_crop(frame_rgb), (self.img_size, self.img_size))
        return self.transform(image=face)["image"]

    def _sample_video(self, path):
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        n = min(self.frames_n, total)
        idxs = [int(i * total / n) for i in range(n)]
        frames = []
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, fr = cap.read()
            if ret:
                frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        cap.release()
        return frames

    @torch.no_grad()
    def predict(self, path):
        ext = Path(path).suffix.lower()
        if ext in IMAGE_EXTS:
            img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
            t = self._prep(img).unsqueeze(0).to(self.device)
            logits = self.model(t)
            probs  = torch.softmax(logits, dim=1)[0]
            fp = probs[1].item()
            frames = 1
            scores = None
        elif ext in VIDEO_EXTS:
            raw_frames = self._sample_video(path)
            if not raw_frames:
                return {"error": "No frames extracted"}
            if self.use_seq:
                tensors = [self._prep(f) for f in raw_frames]
                while len(tensors) < self.frames_n:
                    tensors.append(tensors[-1])
                seq = torch.stack(tensors[:self.frames_n]).unsqueeze(0).to(self.device)
                logits = self.model(seq)
                probs  = torch.softmax(logits, dim=1)[0]
                fp = probs[1].item()
                scores = None
            else:
                scores = []
                for fr in raw_frames:
                    t = self._prep(fr).unsqueeze(0).to(self.device)
                    s = torch.softmax(self.model(t), dim=1)[0][1].item()
                    scores.append(round(s, 4))
                fp = float(np.mean(scores))
            frames = len(raw_frames)
        else:
            raise ValueError(f"Unsupported: {ext}")

        label = "FAKE" if fp >= self.threshold else "REAL"
        return {
            "file": path, "prediction": label,
            "fake_probability": round(fp, 4),
            "real_probability": round(1 - fp, 4),
            "confidence": round(max(fp, 1 - fp), 4),
            "frames_analyzed": frames,
            "frame_scores": scores,
        }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input",     required=True)
    p.add_argument("--model",     required=True)
    p.add_argument("--config",    default="models/configs/efficientnet_config.yaml")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--device",    default=None)
    args = p.parse_args()

    predictor = DeepfakePredictor(args.model, args.config, args.device, args.threshold)
    r = predictor.predict(args.input)

    RED, GRN, RST = "\033[91m", "\033[92m", "\033[0m"
    color = RED if r["prediction"] == "FAKE" else GRN
    print(f"\n{'='*50}")
    print(f"  DeepFake Detection Result")
    print(f"{'='*50}")
    print(f"  File        : {r['file']}")
    print(f"  Prediction  : {color}{r['prediction']}{RST}")
    print(f"  Fake Prob   : {r['fake_probability']:.4f}")
    print(f"  Real Prob   : {r['real_probability']:.4f}")
    print(f"  Confidence  : {r['confidence']:.4f}")
    print(f"  Frames      : {r['frames_analyzed']}")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()
