"""Shared training pipeline: params -> trained model + metrics."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import yaml

from src.dataset import SyntheticDataset, create_dataloader
from src.models import SimpleClassifier
from src.trainer import Trainer

IN_FEATURES = 8
NUM_CLASSES = 2

Callback = Callable[[int, float], None]


def load_params(path: str | Path = "params.yaml") -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def train(
    lr: float = 0.01,
    epochs: int = 10,
    batch_size: int = 16,
    hidden_dim: int = 32,
    seed: int = 42,
    num_samples: int = 200,
    callback: Callback | None = None,
) -> tuple[SimpleClassifier, dict[str, float]]:
    """Train SimpleClassifier; return model and final metrics.

    `callback(epoch, loss)` is called after every epoch (used for RSS sampling).
    """
    torch.manual_seed(seed)
    dataset = SyntheticDataset(
        num_samples=num_samples, in_features=IN_FEATURES, seed=seed
    )
    loader = create_dataloader(dataset, batch_size=batch_size, shuffle=True)
    model = SimpleClassifier(IN_FEATURES, NUM_CLASSES, hidden_dim=hidden_dim)
    trainer = Trainer(model=model, lr=lr)
    for epoch in range(epochs):
        loss = trainer.fit(loader, epochs=1)[0]["loss"]
        if callback is not None:
            callback(epoch, loss)
    final = trainer.evaluate(loader)
    return model, {"loss": final["loss"], "accuracy": final["accuracy"]}
