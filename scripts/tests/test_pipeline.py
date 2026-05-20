"""
scripts/tests/test_pipeline.py
--------------------------------
Unit tests for model, metrics, and transforms.
Run: pytest scripts/tests/test_pipeline.py -v
"""

import sys, pytest, torch, numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.model import EfficientNetLSTM, ResNetBaseline, build_model, count_parameters
from scripts.utils.metrics import compute_metrics, find_best_threshold
from scripts.utils.dataset import get_train_transforms, get_val_transforms


class TestModels:
    def test_efficientnet_lstm_shape(self):
        m = EfficientNetLSTM(pretrained=False)
        assert m(torch.randn(2, 20, 3, 224, 224)).shape == (2, 2)

    def test_resnet_baseline_shape(self):
        m = ResNetBaseline(pretrained=False)
        assert m(torch.randn(4, 3, 224, 224)).shape == (4, 2)

    def test_build_efficientnet(self):
        cfg = {"name":"EfficientNetLSTM","backbone":"efficientnet_b4","num_classes":2,
               "dropout":0.4,"lstm":{"hidden_size":256,"num_layers":1,
               "bidirectional":False,"dropout":0.1},"frames_per_video":5}
        assert isinstance(build_model(cfg), EfficientNetLSTM)

    def test_build_resnet(self):
        cfg = {"name":"ResNetBaseline","backbone":"resnet50","num_classes":2,"dropout":0.5}
        assert isinstance(build_model(cfg), ResNetBaseline)

    def test_parameter_count(self):
        m = ResNetBaseline(pretrained=False)
        total, trainable = count_parameters(m)
        assert total > 0 and trainable <= total

    def test_gradient_flow(self):
        m = ResNetBaseline(pretrained=False)
        loss = torch.nn.CrossEntropyLoss()(m(torch.randn(2,3,224,224)), torch.tensor([0,1]))
        loss.backward()
        grads = [p.grad for p in m.parameters() if p.requires_grad and p.grad is not None]
        assert len(grads) > 0
        assert all(not torch.isnan(g).any() for g in grads)


class TestMetrics:
    def test_perfect(self):
        m = compute_metrics([0,0,1,1],[0.1,0.1,0.9,0.9])
        assert m["acc"] == 1.0 and m["auc"] == 1.0

    def test_random(self):
        np.random.seed(42)
        m = compute_metrics([0,1]*100, np.random.uniform(0,1,200).tolist())
        assert 0.3 < m["auc"] < 0.7

    def test_keys_present(self):
        m = compute_metrics([0,1,0,1],[0.3,0.7,0.4,0.6])
        for k in ["acc","auc","f1","precision","recall","tp","tn","fp","fn"]:
            assert k in m

    def test_best_threshold(self):
        t = find_best_threshold([0,0,1,1]*25, [0.1,0.2,0.8,0.9]*25)
        assert 0.1 < t < 0.9


class TestTransforms:
    def test_train_shape(self):
        t = get_train_transforms(224)
        out = t(image=np.random.randint(0,255,(256,256,3),dtype=np.uint8))["image"]
        assert out.shape == (3, 224, 224)

    def test_val_shape(self):
        t = get_val_transforms(224)
        out = t(image=np.random.randint(0,255,(300,400,3),dtype=np.uint8))["image"]
        assert out.shape == (3, 224, 224)

    def test_output_is_tensor(self):
        t = get_val_transforms(224)
        out = t(image=np.random.randint(0,255,(224,224,3),dtype=np.uint8))["image"]
        assert isinstance(out, torch.Tensor)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
