"""DVC stage `train`: read params.yaml, train, save weights and metrics.

Run: uv run python -m src.train_dvc
"""

import json
from pathlib import Path

import torch

from src.pipeline import load_params, train


def main() -> None:
    params = load_params()
    model, metrics = train(**params)
    out = Path("artifacts")
    out.mkdir(exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(metrics)


if __name__ == "__main__":
    main()
