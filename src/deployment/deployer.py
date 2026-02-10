"""Model deployment with configurable quality gates.

Determines whether a trained model should be promoted to production
based on accuracy thresholds, with support for force deployment and
custom model selection.
"""

import logging
from datetime import datetime, timezone
from typing import Any

import torch.nn as nn

from src.deployment.model_store import ModelStore

logger = logging.getLogger(__name__)


class ModelDeployer:
    """Manages model deployment decisions based on quality gates.

    Supports three deployment strategies:
        1. Quality-based: Automatic deployment if accuracy exceeds threshold.
        2. Force deploy: Bypass quality gates (for development).
        3. Custom model: Deploy a specific named model.

    Args:
        model_store: Storage backend for model persistence.
        accuracy_threshold: Minimum accuracy for auto-deployment.
    """

    def __init__(
        self,
        model_store: ModelStore,
        accuracy_threshold: float = 0.90,
    ):
        self.model_store = model_store
        self.accuracy_threshold = accuracy_threshold

    def deploy(
        self,
        model: nn.Module,
        test_accuracy: float,
        force: bool = False,
    ) -> dict[str, Any]:
        """Evaluate and optionally deploy a model to production.

        Args:
            model: Trained PyTorch model.
            test_accuracy: Accuracy from evaluation on test set.
            force: If True, deploy regardless of accuracy.

        Returns:
            Dictionary with deployment outcome:
                - status: "deployed", "skipped", or "deployed_forced"
                - accuracy: The model's test accuracy
                - threshold: The configured accuracy threshold
                - model_name: Name of saved model (if deployed)
        """
        timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
        accuracy_str = f"{test_accuracy:.4f}".replace(".", "p")

        if force:
            model_name = f"production_forced_{timestamp}_{accuracy_str}"
            self.model_store.save_model(model, model_name)
            logger.info(
                "Force deploying model (accuracy=%.4f) as %s",
                test_accuracy, model_name,
            )
            return {
                "status": "deployed_forced",
                "accuracy": test_accuracy,
                "threshold": self.accuracy_threshold,
                "model_name": model_name,
            }

        if test_accuracy >= self.accuracy_threshold:
            model_name = f"production_{timestamp}_{accuracy_str}"
            self.model_store.save_model(model, model_name)
            logger.info(
                "Deploying model (accuracy=%.4f >= threshold=%.4f) as %s",
                test_accuracy, self.accuracy_threshold, model_name,
            )
            return {
                "status": "deployed",
                "accuracy": test_accuracy,
                "threshold": self.accuracy_threshold,
                "model_name": model_name,
            }

        logger.warning(
            "Model accuracy %.4f below threshold %.4f - skipping deployment",
            test_accuracy, self.accuracy_threshold,
        )
        return {
            "status": "skipped",
            "accuracy": test_accuracy,
            "threshold": self.accuracy_threshold,
        }
