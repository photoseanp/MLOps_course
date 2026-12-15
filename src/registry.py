"""Train a candidate, export it to ONNX, register it in MLflow Model Registry.

The alias `champion` moves to the new version only if its accuracy is not worse
than the current champion's.

Run (tracking server must be running, see README):
    uv run python -m src.registry --lr 0.0005 --hidden-dim 4
    uv run python -m src.registry --lr 0.02 --hidden-dim 32
"""

import argparse
import io
import os
import sys
import tempfile
from pathlib import Path

import mlflow
import mlflow.onnx
import numpy as np
import onnx
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.export_onnx import export
from src.pipeline import IN_FEATURES, load_params, train

for stream in (sys.stdout, sys.stderr):
    if isinstance(stream, io.TextIOWrapper):
        stream.reconfigure(encoding="utf-8")

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT_NAME = "model_registry"
MODEL_NAME = "mlops-course-classifier"
ALIAS = "champion"


def register_candidate(lr: float, hidden_dim: int, epochs: int | None = None) -> str:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient()

    params = load_params()
    params.update(lr=lr, hidden_dim=hidden_dim)
    if epochs is not None:
        params["epochs"] = epochs
    model, metrics = train(**params)

    with tempfile.TemporaryDirectory() as tmp:
        onnx_path = Path(tmp) / "model.onnx"
        parity = export(model, onnx_path, seed=int(params["seed"]))
        with mlflow.start_run(run_name=f"candidate_lr_{lr}_h_{hidden_dim}") as run:
            mlflow.log_params(params)
            mlflow.log_metrics(
                {
                    "accuracy": metrics["accuracy"],
                    "loss": metrics["loss"],
                    "onnx_max_abs_error": parity,
                }
            )
            info = mlflow.onnx.log_model(
                onnx.load(str(onnx_path)),
                name="onnx-model",
                input_example=np.zeros((1, IN_FEATURES), dtype=np.float32),
            )
            version = mlflow.register_model(info.model_uri, MODEL_NAME)
        run_id = run.info.run_id

    client.set_model_version_tag(
        MODEL_NAME, version.version, "accuracy", str(metrics["accuracy"])
    )
    client.set_model_version_tag(MODEL_NAME, version.version, "source_run", run_id)

    try:
        current = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
        best = float((current.tags or {}).get("accuracy", "-inf"))
    except MlflowException:
        best = float("-inf")
    if metrics["accuracy"] >= best:
        client.set_registered_model_alias(MODEL_NAME, ALIAS, version.version)

    champion = client.get_model_version_by_alias(MODEL_NAME, ALIAS).version
    print(
        f"registered v{version.version} accuracy={metrics['accuracy']:.4f} "
        f"onnx_err={parity:.2e} | champion=v{champion}"
    )
    return run_id


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    register_candidate(args.lr, args.hidden_dim, args.epochs)


if __name__ == "__main__":
    main()
