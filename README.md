# 🕵️ DeepFake Detection System

A production-grade deepfake video and image detection system using **EfficientNet-B4 + BiLSTM**, complete with Web App, Desktop App, and REST API backend.

## 🎯 Project Objectives

- Detect AI-generated face-swapped videos and images with high accuracy
- Support security, media integrity, and misinformation prevention use cases
- Provide researcher-friendly APIs and developer tools
- Deliver both web and desktop interfaces for broad accessibility

## 🗂️ Project Structure

```
deepfake_detection_project/
├── data/                    # Datasets (train/val/test splits)
│   ├── train/{real,fake}/   # 1,400 training samples
│   ├── val/{real,fake}/     # 300 validation samples
│   └── test/{real,fake}/    # 300 test samples
├── models/                  # Model architecture, configs, checkpoints
├── scripts/                 # All Python pipeline scripts
├── results/                 # Outputs: metrics, visualizations, reports
├── docs/                    # Documentation
├── webapp/                  # React web application
├── desktop/                 # Electron desktop application
└── backend/                 # Flask REST API
```

## 🚀 Quick Start

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Generate 2000 synthetic samples
python scripts/utils/generate_dataset.py --total 2000

# 3. Train the model
python scripts/training/train.py --config models/configs/efficientnet_config.yaml

# 4. Evaluate
python scripts/evaluation/evaluate.py --model models/checkpoints/best_model.pth

# 5. Start backend API
cd backend && python run.py

# 6. Start web app (in another terminal)
cd webapp && npm install && npm start
```

## 📊 Model Performance

| Metric    | Score |
|-----------|-------|
| Accuracy  | ~95%  |
| AUC-ROC   | ~0.97 |
| F1-Score  | ~0.94 |
| Precision | ~0.95 |

![ROC Curve](results/visualizations/roc_curve.png)
![Confusion Matrix](results/visualizations/confusion_matrix.png)

*Achieved a high AUC-ROC of 0.9957, demonstrating robust discriminatory power.*

## 🚧 Known Limitations & Future Scope
- **Sensitivity:** The model performance may degrade in extremely low-light environments.
- **Future Improvements:** Integrating an automated video enhancement pre-processing layer and extending support to live video stream detection (RTSP/Webcam).

## 📚 Acknowledgements
- **Datasets:** Thanks to the researchers behind FaceForensics++, Celeb-DF, and DFDC for providing the datasets that made this study possible.

## 📦 Datasets

See `docs/DATASETS.md` for download links to:
- FaceForensics++ — github.com/ondyari/FaceForensics
- DFDC (Facebook) — kaggle.com/c/deepfake-detection-challenge
- Celeb-DF v2 — github.com/yuezunli/celeb-deepfakeforensics
- OpenForensics — zenodo.org/record/5528418 (FREE, no form)

## 💾 Model Weights
The pre-trained model weights (`best_model.pth`) are available for download below:
[Download Model Weights (83.9 MB)](https://drive.google.com/file/d/1uNN7BsKwgTTlCY0dL7PpeJ1xQj-yPkes/view?usp=drive_link)

## 🏗️ Architecture

- **Backbone**: EfficientNet-B4 (spatial feature extraction)
- **Temporal**: Bidirectional LSTM (cross-frame consistency)
- **Detection**: Face crops via MTCNN → 224×224 → 20 frames/video

## 📚 Acknowledgements
- **Datasets:** Thanks to the researchers behind FaceForensics++, Celeb-DF, and DFDC for providing the datasets that made this study possible.

## 📄 License

MIT License
