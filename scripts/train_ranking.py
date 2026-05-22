import argparse
import logging
from pathlib import Path

from recsys_ranking.train import TrainConfig, train_ranking

logging.basicConfig(level=logging.INFO)


def main():
    parser = argparse.ArgumentParser(description="Train MMoE-DeepFM ranking model")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts/compiled"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/models/ranking"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    metrics = train_ranking(args.artifacts_dir, args.output_dir, cfg)
    logging.info(f"Training complete. Metrics: {metrics}")


if __name__ == "__main__":
    main()
