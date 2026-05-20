import sys
import torch
import cv2
import yaml
import warnings
import numpy as np
import time
from PIL import Image
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Dynamic path resolution
CURRENT_FILE_PATH = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE_PATH.parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.model import build_model
from scripts.utils.dataset import get_val_transforms

class DeepfakePredictor:
    def __init__(self, model_checkpoint_path, config_path, device=None):
        self.config_path = Path(config_path)
        with open(self.config_path, "r") as f:
            self.config = yaml.
            safe_load(f)

        self.img_size = self.config["data"]["image_size"]
        self.frames_n = self.config["model"].get("frames_per_video", 20)
        self.transform = get_val_transforms(self.img_size)

        dev_str = self.config["hardware"]["device"] if torch.cuda.is_available() else "cpu"
        self.device = torch.device(dev_str)

        self.model = build_model(self.config["model"]).to(self.device)
        ckpt = torch.load(model_checkpoint_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        from facenet_pytorch import MTCNN
        self.detector = MTCNN(keep_all=False, device=self.device, post_process=False, select_largest=True)

    def _prep(self, frame_rgb):
        try:
            face, _ = self.detector(Image.fromarray(frame_rgb), return_prob=True)
            if face is None: face = cv2.resize(frame_rgb, (self.img_size, self.img_size))
            else: face = cv2.resize(face.permute(1, 2, 0).numpy(), (self.img_size, self.img_size))
        except:
            face = cv2.resize(frame_rgb, (self.img_size, self.img_size))
        return self.transform(image=face)["image"]

    @torch.no_grad()
    def predict(self, path):
        start_time = time.time() # Capture start time
        
        cap = cv2.VideoCapture(str(path))
        frames = []
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total == 0: return {"error": "Video file corrupt."}
        
        idxs = [int(i * total / self.frames_n) for i in range(self.frames_n)]
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, fr = cap.read()
            if ret: frames.append(self._prep(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
        cap.release()

        seq = torch.stack(frames).unsqueeze(0).to(self.device)
        logits = self.model(seq)
        probs = torch.softmax(logits, dim=1)[0]
        
        end_time = time.time() # Capture end time
        duration = round((end_time - start_time) * 1000, 2)

        return {
            "prediction": "FAKE" if probs[1].item() >= 0.5 else "REAL",
            "fake_probability": round(probs[1].item(), 4),
            "real_probability": round(probs[0].item(), 4),
            "confidence": round(max(probs[0].item(), probs[1].item()), 4),
            "frames_analyzed": len(frames),
            "processing_time": f"{duration} ms"
        }

MODEL_CHECKPOINT = PROJECT_ROOT / "models" / "checkpoints" / "best_model.pth"
CONFIG_BLUEPRINT = PROJECT_ROOT / "models" / "configs" / "efficientnet_config.yaml"

_predictor = None

def predict_video(video_path):
    global _predictor
    if _predictor is None:
        _predictor = DeepfakePredictor(MODEL_CHECKPOINT, CONFIG_BLUEPRINT)
    return _predictor.predict(video_path)