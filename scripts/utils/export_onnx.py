"""
scripts/utils/export_onnx.py
------------------------------
Export trained PyTorch model to ONNX for deployment.

Usage:
    python scripts/utils/export_onnx.py \
        --model  models/checkpoints/best_model.pth \
        --config models/configs/efficientnet_config.yaml \
        --output models/checkpoints/model.onnx \
        --verify
"""

import sys, os, yaml, argparse, logging
from pathlib import Path
import torch, onnx, onnxruntime as ort, numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.model import build_model

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def export(model, config, output_path, opset=17):
    model.eval()
    use_seq = config["model"]["name"] == "EfficientNetLSTM"
    T = config["model"].get("frames_per_video", 20)
    H = W = config["data"]["image_size"]

    dummy = torch.randn(1, T, 3, H, W) if use_seq else torch.randn(1, 3, H, W)
    names = ["video_frames"] if use_seq else ["image"]
    axes  = {names[0]: {0: "batch"}, "output": {0: "batch"}}

    torch.onnx.export(model, dummy, output_path, opset_version=opset,
                      input_names=names, output_names=["output"],
                      dynamic_axes=axes, do_constant_folding=True)
    log.info(f"Exported → {output_path}")
    return dummy


def verify(model_path, dummy, pt_model):
    onnx.checker.check_model(onnx.load(model_path))
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    ort_out = sess.run(None, {iname: dummy.numpy()})[0]
    with torch.no_grad():
        pt_out = pt_model(dummy).numpy()
    diff = abs(pt_out - ort_out).max()
    log.info(f"Max output diff: {diff:.6f}")
    print("✅ ONNX verified" if diff < 1e-4 else f"⚠️  Diff={diff}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model",  required=True)
    p.add_argument("--config", default="models/configs/efficientnet_config.yaml")
    p.add_argument("--output", default="models/checkpoints/model.onnx")
    p.add_argument("--opset",  type=int, default=17)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    model = build_model(config["model"])
    ckpt  = torch.load(args.model, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    dummy = export(model, config, args.output, args.opset)
    if args.verify:
        verify(args.output, dummy, model)
    mb = os.path.getsize(args.output) / 1024 / 1024
    log.info(f"ONNX size: {mb:.1f} MB")


if __name__ == "__main__":
    main()
