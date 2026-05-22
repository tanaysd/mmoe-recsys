import argparse
import logging
from pathlib import Path

from recsys_retrieval.train import TrainConfig, train_retrieval

logging.basicConfig(level=logging.INFO)


def main():
    parser = argparse.ArgumentParser(description="Train Two-Tower retrieval model")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts/compiled"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/models/retrieval"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    metrics = train_retrieval(args.artifacts_dir, args.output_dir, cfg)
    logging.info(f"Training complete. Metrics: {metrics}")


if __name__ == "__main__":
    main()
