import pytest
from fastapi.testclient import TestClient

from src.export_onnx import export
from src.models import SimpleClassifier
from src.pipeline import IN_FEATURES, NUM_CLASSES
from src.serve import app

ROW = [0.1] * IN_FEATURES


@pytest.fixture
def client(tmp_path, monkeypatch):
    path = tmp_path / "model.onnx"
    export(SimpleClassifier(IN_FEATURES, NUM_CLASSES, hidden_dim=4), path)
    monkeypatch.setenv("MODEL_PATH", str(path))
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("API_KEY_FILE", raising=False)
    monkeypatch.delenv("MAX_BATCH", raising=False)
    with TestClient(app) as c:
        yield c


@pytest.mark.e2e
def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


@pytest.mark.e2e
def test_predict(client):
    body = client.post("/predict", json={"features": [ROW, ROW]}).json()
    assert len(body["predictions"]) == 2
    assert abs(sum(body["probabilities"][0]) - 1) < 1e-5


@pytest.mark.e2e
def test_wrong_feature_count(client):
    assert client.post("/predict", json={"features": [[1, 2]]}).status_code == 422


@pytest.mark.e2e
def test_api_key_and_max_batch(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "secret")
    monkeypatch.setenv("MAX_BATCH", "1")
    assert client.post("/predict", json={"features": [ROW]}).status_code == 401
    ok = client.post(
        "/predict", json={"features": [ROW]}, headers={"X-API-Key": "secret"}
    )
    assert ok.status_code == 200
    big = client.post(
        "/predict", json={"features": [ROW, ROW]}, headers={"X-API-Key": "secret"}
    )
    assert big.status_code == 422
