#!/usr/bin/env python3
"""Evaluate a trained MNIST digit classifier.

Loads the latest trained model and evaluates it on the MNIST test set,
generating per-class metrics, a confusion matrix, and summary statistics.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --config config/default.yaml
    python scripts/evaluate.py --save-confusion-matrix confusion_matrix.png
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset import load_raw_mnist
from src.deployment.model_store import LocalModelStore
from src.evaluation.evaluator import ModelEvaluator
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
        "--model-name", type=str, default=None,
        help="Specific model name to evaluate (default: latest)",
    )
    parser.add_argument(
        "--save-confusion-matrix", type=str, default=None,
        help="Path to save confusion matrix plot",
    )
    args = parser.parse_args()

    config = load_config(args.config)

    # Load test data
    logger.info("Loading MNIST test data...")
    raw_data = load_raw_mnist(
        data_dir=config["data"]["data_dir"],
        mean=config["data"]["mnist_mean"],
        std=config["data"]["mnist_std"],
    )

    # Load model
    model_store = LocalModelStore(config["deployment"]["models_dir"])
    available_models = model_store.list_models()

    if not available_models:
        logger.error("No trained models found in %s", config["deployment"]["models_dir"])
        sys.exit(1)

    model_name = args.model_name or available_models[0]
    logger.info("Evaluating model: %s", model_name)

    model = model_store.load_model(model_name)
    if isinstance(model, dict) and "model" in model:
        model = model["model"]

    # Run evaluation
    evaluator = ModelEvaluator(
        batch_size=config["evaluation"]["batch_size"],
        device=config["training"].get("device", "auto"),
    )
    results = evaluator.evaluate(model, raw_data["test_data"], raw_data["test_labels"])

    # Print results
    logger.info("Test accuracy: %.4f", results["test_accuracy"])
    threshold = config["evaluation"]["accuracy_threshold"]
    if results["test_accuracy"] >= threshold:
        logger.info("PASS: Accuracy %.4f meets threshold %.4f", results["test_accuracy"], threshold)
    else:
        logger.warning("FAIL: Accuracy %.4f below threshold %.4f", results["test_accuracy"], threshold)

    # Save confusion matrix if requested
    if args.save_confusion_matrix:
        ModelEvaluator.plot_confusion_matrix(
            results["confusion_matrix"],
            save_path=args.save_confusion_matrix,
        )

    logger.info("Evaluation complete.")


if __name__ == "__main__":
    main()
