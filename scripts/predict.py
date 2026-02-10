#!/usr/bin/env python3
"""Run inference using a deployed MNIST digit classifier.

Loads the latest production model and generates predictions on sample
images. Supports both batch and real-time prediction modes.

Usage:
    python scripts/predict.py
    python scripts/predict.py --mode batch --num-images 200
    python scripts/predict.py --mode realtime --return-probabilities
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch

from src.deployment.model_store import LocalModelStore
from src.inference.predictor import BatchPredictor, RealtimePredictor
from src.utils.config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    parser.add_argument(
        "--mode", choices=["batch", "realtime"], default="batch",
        help="Prediction mode (default: batch)",
    )
    parser.add_argument("--num-images", type=int, default=100, help="Number of sample images")
    parser.add_argument(
        "--return-probabilities", action="store_true",
        help="Return full probability distributions (realtime mode only)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    model_store = LocalModelStore(config["deployment"]["models_dir"])

    # Check for available models
    available = model_store.list_models()
    if not available:
        logger.error("No deployed models found in %s", config["deployment"]["models_dir"])
        sys.exit(1)

    logger.info("Found %d model(s), using latest: %s", len(available), available[0])

    # Generate sample images (normalized random data for demonstration)
    sample_images = torch.randn(args.num_images, 1, 28, 28)

    if args.mode == "batch":
        logger.info("Running batch prediction on %d images...", args.num_images)
        predictor = BatchPredictor(
            model_store=model_store,
            batch_size=config["inference"]["batch_size"],
            confidence_threshold=config["inference"]["confidence_threshold"],
            device=config["inference"].get("device", "auto"),
        )
        results = predictor.predict(sample_images)
        logger.info("Predictions: %d total", len(results["predictions"]))
        logger.info("Low confidence predictions: %d", results["low_confidence_count"])

    else:
        logger.info("Running real-time prediction on %d images...", args.num_images)
        predictor = RealtimePredictor(
            model_store=model_store,
            confidence_threshold=config["inference"]["confidence_threshold"],
            return_probabilities=args.return_probabilities,
            device=config["inference"].get("device", "auto"),
        )
        results = predictor.predict(sample_images)
        logger.info("Predictions: %d total", len(results["predictions"]))

    # Print sample predictions
    logger.info("Sample predictions (first 10):")
    for i in range(min(10, len(results["predictions"]))):
        logger.info(
            "  Image %d: predicted=%d, confidence=%.3f",
            i, results["predictions"][i], results["confidences"][i],
        )

    logger.info("Inference complete.")


if __name__ == "__main__":
    main()
