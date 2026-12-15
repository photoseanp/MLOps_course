"""Train with params.yaml and export ONNX. Entry point of the training image.

Run: python -m src.export_model [--out PATH] [--lr 0.01] [--hidden-dim 32]
"""

import argparse
import os

from src.export_onnx import export
from src.pipeline import load_params, train


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.getenv("MODEL_PATH", "/models/model.onnx"))
    parser.add_argument("--lr", type=float)
    parser.add_argument("--hidden-dim", type=int)
    args = parser.parse_args()

    params = load_params()
    if args.lr is not None:
        params["lr"] = args.lr
    if args.hidden_dim is not None:
        params["hidden_dim"] = args.hidden_dim
    model, metrics = train(**params)
    parity = export(model, args.out, seed=int(params["seed"]))
    print(f"saved {args.out} accuracy={metrics['accuracy']:.4f} onnx_err={parity:.2e}")


if __name__ == "__main__":
    main()
