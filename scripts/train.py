#!/usr/bin/env python3
"""Train an MNIST digit classifier using a three-layer CNN.

Downloads the MNIST dataset, preprocesses it with stratified splitting,
trains a configurable CNN model, evaluates on the test set, and optionally
deploys to production based on quality gates.

Usage:
    python scripts/train.py
    python scripts/train.py --config config/default.yaml
    python scripts/train.py --config config/default.yaml --force-deploy
    python scripts/train.py --epochs 10 --lr 0.0005 --batch-size 128
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset import load_raw_mnist, preprocess_mnist
from src.deployment.deployer import ModelDeployer
from src.deployment.model_store import LocalModelStore
from src.evaluation.evaluator import ModelEvaluator
from src.models.cnn import DigitCNN
from src.training.trainer import Trainer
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
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML config file (default: built-in defaults)",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override max epochs")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument(
        "--force-deploy", action="store_true",
        help="Deploy model regardless of accuracy threshold",
    )
    parser.add_argument(
        "--skip-deploy", action="store_true",
        help="Skip the deployment step entirely",
    )
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Apply CLI overrides
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.lr is not None:
        config["training"]["learning_rate"] = args.lr
    if args.batch_size is not None:
        config["training"]["batch_size"] = args.batch_size

    # Step 1: Data Ingestion
    logger.info("=" * 60)
    logger.info("Step 1: Loading and preprocessing MNIST data")
    logger.info("=" * 60)

    raw_data = load_raw_mnist(
        data_dir=config["data"]["data_dir"],
        mean=config["data"]["mnist_mean"],
        std=config["data"]["mnist_std"],
    )

    processed = preprocess_mnist(
        raw_data,
        validation_split=config["data"]["validation_split"],
        random_seed=config["data"]["random_seed"],
    )

    logger.info(
        "Data ready: train=%d, val=%d, test=%d",
        len(processed["train_data"]),
        len(processed["val_data"]),
        len(processed["test_data"]),
    )

    # Step 2: Model Training
    logger.info("=" * 60)
    logger.info("Step 2: Training DigitCNN model")
    logger.info("=" * 60)

    model = DigitCNN(config["model"])
    total_params = sum(p.numel() for p in model.parameters())
    logger.info("Model parameters: %d", total_params)

    trainer = Trainer(config["training"])
    trained_model, train_losses, val_accuracies = trainer.train(
        model=model,
        train_data=processed["train_data"],
        train_labels=processed["train_labels"],
        val_data=processed["val_data"],
        val_labels=processed["val_labels"],
    )

    best_val_acc = max(val_accuracies) if val_accuracies else 0.0
    logger.info("Best validation accuracy: %.2f%%", best_val_acc)

    # Step 3: Evaluation
    logger.info("=" * 60)
    logger.info("Step 3: Evaluating model on test set")
    logger.info("=" * 60)

    evaluator = ModelEvaluator(
        batch_size=config["evaluation"]["batch_size"],
        device=config["training"].get("device", "auto"),
    )
    results = evaluator.evaluate(
        trained_model,
        processed["test_data"],
        processed["test_labels"],
    )

    test_accuracy = results["test_accuracy"]
    logger.info("Test accuracy: %.4f", test_accuracy)

    # Print per-class metrics
    report = results["classification_report"]
    logger.info("Per-class F1 scores:")
    for digit in range(10):
        digit_key = str(digit)
        if digit_key in report:
            logger.info(
                "  Digit %d: precision=%.3f, recall=%.3f, f1=%.3f",
                digit,
                report[digit_key]["precision"],
                report[digit_key]["recall"],
                report[digit_key]["f1-score"],
            )

    # Step 4: Deployment
    if not args.skip_deploy:
        logger.info("=" * 60)
        logger.info("Step 4: Deployment decision")
        logger.info("=" * 60)

        model_store = LocalModelStore(config["deployment"]["models_dir"])
        deployer = ModelDeployer(
            model_store=model_store,
            accuracy_threshold=config["deployment"]["accuracy_threshold"],
        )
        deploy_result = deployer.deploy(
            model=trained_model,
            test_accuracy=test_accuracy,
            force=args.force_deploy or config["deployment"]["force_deploy"],
        )
        logger.info("Deployment result: %s", deploy_result["status"])
    else:
        logger.info("Deployment skipped (--skip-deploy)")

    logger.info("=" * 60)
    logger.info("Pipeline complete!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
