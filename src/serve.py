"""ONNX-only HTTP inference service (no PyTorch needed)."""

import hmac
import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

IN_FEATURES = 8


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = Path(os.getenv("MODEL_PATH", "/models/model.onnx"))
    app.state.session = ort.InferenceSession(
        str(path), providers=["CPUExecutionProvider"]
    )
    yield


app = FastAPI(title="MLOps course classifier", lifespan=lifespan)


class PredictRequest(BaseModel):
    features: list[list[float]]


def _api_key() -> str:
    file = os.getenv("API_KEY_FILE")
    if file:
        return Path(file).read_text(encoding="utf-8").strip()
    return os.getenv("API_KEY", "")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": os.getenv("MODEL_VERSION", "local")}


@app.post("/predict")
def predict(
    payload: PredictRequest, x_api_key: str = Header(default="")
) -> dict[str, list]:
    key = _api_key()
    if key and not hmac.compare_digest(x_api_key.encode(), key.encode()):
        raise HTTPException(401, "Invalid API key")
    max_batch = int(os.getenv("MAX_BATCH", "256"))
    if not payload.features or len(payload.features) > max_batch:
        raise HTTPException(422, "Invalid batch size")
    if any(len(row) != IN_FEATURES for row in payload.features):
        raise HTTPException(422, f"Expected {IN_FEATURES} features per row")
    x = np.asarray(payload.features, dtype=np.float32)
    if not np.isfinite(x).all():
        raise HTTPException(422, "Features must be finite")
    logits = app.state.session.run(None, {"features": x})[0]
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = exp / exp.sum(axis=1, keepdims=True)
    return {
        "predictions": probs.argmax(axis=1).tolist(),
        "probabilities": probs.tolist(),
    }
