import numpy as np
import onnxruntime as ort
import pytest

from src.export_onnx import export
from src.models import SimpleClassifier
from src.pipeline import IN_FEATURES, NUM_CLASSES


@pytest.mark.unit
@pytest.mark.parametrize("batch", [1, 5, 33])
def test_onnx_dynamic_batch_and_parity(tmp_path, batch):
    model = SimpleClassifier(IN_FEATURES, NUM_CLASSES, hidden_dim=8)
    path = tmp_path / "m.onnx"
    assert export(model, path) < 1e-4
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).normal(size=(batch, IN_FEATURES)).astype(np.float32)
    out = np.asarray(session.run(None, {"features": x})[0])
    assert out.shape == (batch, NUM_CLASSES)
