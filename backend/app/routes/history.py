"""backend/app/routes/history.py"""
import random
from datetime import datetime, timedelta
from flask import Blueprint, jsonify

history_bp = Blueprint("history", __name__)

_HISTORY = []
for i in range(12):
    fp = round(random.uniform(0.05, 0.97), 4)
    _HISTORY.append({
        "id": f"hist-{i:03d}",
        "filename": random.choice(["interview.mp4","portrait.jpg","news.avi","speech.mp4","post.png"]),
        "file_type": random.choice(["video","image"]),
        "prediction": "FAKE" if fp >= 0.5 else "REAL",
        "fake_probability": fp,
        "confidence": round(max(fp, 1 - fp), 4),
        "timestamp": (datetime.utcnow() - timedelta(hours=i*3)).isoformat(),
        "model": "EfficientNet-B4 + BiLSTM",
        "frames_analyzed": 20 if random.random() > 0.3 else 1,
    })


@history_bp.route("/", methods=["GET"])
def get_history():
    return jsonify({"results": _HISTORY, "total": len(_HISTORY)})


@history_bp.route("/<rid>", methods=["DELETE"])
def delete(rid):
    global _HISTORY
    _HISTORY = [r for r in _HISTORY if r["id"] != rid]
    return jsonify({"message": "Deleted"}), 200
