"""
models/model.py
---------------
EfficientNet-B4 + BiLSTM deepfake detection architecture.
Also includes ResNet50 baseline for comparison.
"""

import torch
import torch.nn as nn
import timm
from typing import Tuple


class EfficientNetLSTM(nn.Module):
    """
    Spatial-Temporal deepfake detector.

    Architecture:
        Frames (B,T,C,H,W) → EfficientNet-B4 → BiLSTM → MLP → [real/fake]
    """

    def __init__(self, backbone="efficientnet_b4", num_classes=2,
                 lstm_hidden=512, lstm_layers=2, lstm_bidirectional=True,
                 dropout=0.4, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained,
                                          num_classes=0, global_pool="avg")
        feat_dim = self.backbone.num_features

        self.lstm = nn.LSTM(input_size=feat_dim, hidden_size=lstm_hidden,
                            num_layers=lstm_layers, batch_first=True,
                            dropout=dropout if lstm_layers > 1 else 0,
                            bidirectional=lstm_bidirectional)

        lstm_out = lstm_hidden * (2 if lstm_bidirectional else 1)
        self.classifier = nn.Sequential(
            nn.LayerNorm(lstm_out), nn.Dropout(dropout),
            nn.Linear(lstm_out, 256), nn.GELU(),
            nn.Dropout(dropout / 2), nn.Linear(256, num_classes)
        )

    def extract_features(self, x):
        B, T, C, H, W = x.shape
        feats = self.backbone(x.view(B * T, C, H, W))
        return feats.view(B, T, -1)

    def forward(self, x):
        feats = self.extract_features(x)
        lstm_out, _ = self.lstm(feats)
        return self.classifier(lstm_out[:, -1, :])


class ResNetBaseline(nn.Module):
    """Lightweight single-frame baseline using ResNet50."""

    def __init__(self, backbone="resnet50", num_classes=2, dropout=0.5, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained,
                                          num_classes=0, global_pool="avg")
        feat_dim = self.backbone.num_features
        self.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(feat_dim, 256),
            nn.ReLU(), nn.Dropout(dropout / 2), nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.backbone(x))


def build_model(config: dict) -> nn.Module:
    """Factory: build model from config dict."""
    name = config["name"]
    if name == "EfficientNetLSTM":
        return EfficientNetLSTM(
            backbone=config["backbone"], num_classes=config["num_classes"],
            lstm_hidden=config["lstm"]["hidden_size"],
            lstm_layers=config["lstm"]["num_layers"],
            lstm_bidirectional=config["lstm"]["bidirectional"],
            dropout=config["dropout"],
        )
    elif name == "ResNetBaseline":
        return ResNetBaseline(backbone=config["backbone"],
                              num_classes=config["num_classes"],
                              dropout=config["dropout"])
    raise ValueError(f"Unknown model: {name}")


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    model = EfficientNetLSTM(pretrained=False)
    dummy = torch.randn(2, 20, 3, 224, 224)
    out = model(dummy)
    print(f"Output shape: {out.shape}")  # (2, 2)
    total, trainable = count_parameters(model)
    print(f"Params: {trainable:,} trainable / {total:,} total")
