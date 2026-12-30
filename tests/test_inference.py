"""真实权重的 CPU 集成测试。"""
import math
import torch
from PIL import Image
from mnist_app.common import ROOT, DEFAULT_WEIGHTS
from mnist_app.model import Net
from mnist_app.inference import predict, load_model

def test_strict_weights():
    model = Net()
    result = model.load_state_dict(torch.load(DEFAULT_WEIGHTS, map_location="cpu", weights_only=True), strict=True)
    assert not result.missing_keys and not result.unexpected_keys

def test_full_inference():
    with Image.open(ROOT / "examples/images/sample_digit.png") as image:
        digit, probabilities, preview = predict(image)
    assert set(probabilities) == {str(i) for i in range(10)}
    assert all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities.values())
    assert abs(sum(probabilities.values())-1) < 1e-5
    assert digit == max(probabilities, key=probabilities.get)
    assert preview.size == (28,28)
    assert not load_model().training
