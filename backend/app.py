from flask import Flask, request, jsonify
from flask_cors import CORS
import random

app = Flask(__name__)
CORS(app)

@app.route("/")
def home():
    return {"message": "DeepFake Detection API Running"}

@app.route("/predict", methods=["POST"])
def predict():
    if "video" not in request.files:
        return jsonify({"error": "No video uploaded"}), 400

    video = request.files["video"]

    # TEMPORARY FAKE PREDICTION
    # Replace later with real model inference

    prediction = random.choice(["REAL", "FAKE"])
    confidence = round(random.uniform(0.85, 0.99), 2)

    return jsonify({
        "prediction": prediction,
        "confidence": confidence,
        "filename": video.filename
    })

if __name__ == "__main__":
    app.run(debug=True)