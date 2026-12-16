"""Load the `champion` model from the MLflow Registry and run inference (CPU)."""

import os

import mlflow
import mlflow.pyfunc
import numpy as np

from src.registry import ALIAS, MODEL_NAME, TRACKING_URI


def main() -> None:
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", TRACKING_URI))
    model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{ALIAS}")
    x = np.array([[1.0] * 8, [-1.0] * 8], dtype=np.float32)
    out = model.predict(x)
    logits = out["logits"] if isinstance(out, dict) else np.asarray(out)
    print("logits:\n", logits)
    print("classes:", logits.argmax(axis=1).tolist())


if __name__ == "__main__":
    main()
