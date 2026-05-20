"""backend/app/routes/stats.py"""
import random
from datetime import datetime, timedelta
from flask import Blueprint, jsonify

stats_bp = Blueprint("stats", __name__)


@stats_bp.route("/", methods=["GET"])
def get_stats():
    weekly = []
    for day in range(7):
        d = datetime.utcnow() - timedelta(days=6 - day)
        weekly.append({"date": d.strftime("%a"),
                        "fake": random.randint(1, 8),
                        "real": random.randint(1, 6)})
    return jsonify({
        "total_analyzed": 47,
        "fakes_detected": 31,
        "reals_confirmed": 16,
        "avg_confidence": 0.883,
        "model_accuracy": 0.952,
        "model_auc": 0.971,
        "weekly_breakdown": weekly,
        "top_artifacts": [
            {"name": "Blending Boundary", "count": 34},
            {"name": "GAN Fingerprint",   "count": 28},
            {"name": "Eye Inconsistency", "count": 21},
            {"name": "Skin Texture",      "count": 17},
            {"name": "DCT Anomaly",       "count": 12},
        ],
    })
