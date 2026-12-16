"""Export a SimpleClassifier to ONNX with a dynamic batch dimension."""

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from src.pipeline import IN_FEATURES


def export(model: nn.Module, path: str | Path, seed: int = 0) -> float:
    """Save ONNX model; return max |torch - onnxruntime| on a random batch."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    dummy = torch.randn(4, IN_FEATURES, generator=generator)
    torch.onnx.export(
        model,
        (dummy,),
        str(path),
        input_names=["features"],
        output_names=["logits"],
        dynamic_axes={"features": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    x = torch.randn(7, IN_FEATURES, generator=generator)  # != export batch size
    with torch.no_grad():
        expected = model(x).numpy()
    actual = session.run(None, {"features": x.numpy()})[0]
    return float(np.abs(expected - actual).max())
