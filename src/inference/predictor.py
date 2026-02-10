"""Batch and real-time prediction services.

Loads a deployed production model and provides inference capabilities
for both high-throughput batch processing and low-latency real-time
prediction scenarios.
"""

import logging
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.deployment.model_store import ModelStore
from src.utils.helpers import get_device

logger = logging.getLogger(__name__)


class BatchPredictor:
    """Batch prediction service for high-throughput processing.

    Loads the latest production model and processes images in batches
    for efficient GPU utilization.

    Args:
        model_store: Storage backend to load the production model from.
        batch_size: Batch size for processing.
        confidence_threshold: Threshold for flagging low-confidence predictions.
        device: Compute device preference.
    """

    def __init__(
        self,
        model_store: ModelStore,
        batch_size: int = 64,
        confidence_threshold: float = 0.8,
        device: str = "auto",
    ):
        self.model_store = model_store
        self.batch_size = batch_size
        self.confidence_threshold = confidence_threshold
        self.device = get_device(device)
        self._model: torch.nn.Module | None = None

    def _load_model(self) -> torch.nn.Module:
        """Load the latest production model."""
        models = self.model_store.list_models()
        if not models:
            raise RuntimeError("No production models available")

        model = self.model_store.load_model(models[0])
        if isinstance(model, dict) and "model" in model:
            model = model["model"]

        model.to(self.device)
        model.eval()
        self._model = model
        logger.info("Loaded production model: %s", models[0])
        return model

    def predict(self, images: torch.Tensor) -> dict[str, Any]:
        """Run batch predictions on a set of images.

        Args:
            images: Input tensor of shape (N, 1, 28, 28).

        Returns:
            Dictionary with:
                - predictions (list[int]): Predicted digit classes.
                - confidences (list[float]): Prediction confidence scores.
                - low_confidence_count (int): Number of low-confidence predictions.
        """
        if self._model is None:
            self._load_model()

        dataset = TensorDataset(images)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)

        all_predictions: list[int] = []
        all_confidences: list[float] = []

        with torch.no_grad():
            for (data,) in loader:
                data = data.to(self.device)
                outputs = self._model(data)
                probabilities = torch.softmax(outputs, dim=1)
                predicted = torch.argmax(probabilities, dim=1)
                confidence = torch.max(probabilities, dim=1)[0]

                all_predictions.extend(predicted.cpu().numpy().tolist())
                all_confidences.extend(confidence.cpu().numpy().tolist())

        low_conf = sum(1 for c in all_confidences if c < self.confidence_threshold)

        logger.info(
            "Batch prediction: %d images, avg confidence: %.3f, low confidence: %d",
            len(all_predictions), float(np.mean(all_confidences)), low_conf,
        )

        return {
            "predictions": all_predictions,
            "confidences": all_confidences,
            "low_confidence_count": low_conf,
        }


class RealtimePredictor:
    """Real-time prediction service for interactive applications.

    Optimized for low-latency single or small-batch inference with
    optional probability distribution output.

    Args:
        model_store: Storage backend to load the production model from.
        confidence_threshold: Threshold for confidence warnings.
        return_probabilities: Whether to include full probability distributions.
        device: Compute device preference.
    """

    def __init__(
        self,
        model_store: ModelStore,
        confidence_threshold: float = 0.9,
        return_probabilities: bool = False,
        device: str = "auto",
    ):
        self.model_store = model_store
        self.confidence_threshold = confidence_threshold
        self.return_probabilities = return_probabilities
        self.device = get_device(device)
        self._model: torch.nn.Module | None = None

    def _load_model(self) -> torch.nn.Module:
        """Load the latest production model."""
        models = self.model_store.list_models()
        if not models:
            raise RuntimeError("No production models available")

        model = self.model_store.load_model(models[0])
        if isinstance(model, dict) and "model" in model:
            model = model["model"]

        model.to(self.device)
        model.eval()
        self._model = model
        return model

    def predict(self, images: torch.Tensor) -> dict[str, Any]:
        """Run inference on input images.

        Args:
            images: Input tensor of shape (N, 1, 28, 28).

        Returns:
            Dictionary with:
                - predictions (list[int]): Predicted digit classes.
                - confidences (list[float]): Confidence scores.
                - probabilities (list[list[float]]): Full distributions (optional).
        """
        if self._model is None:
            self._load_model()

        with torch.no_grad():
            data = images.to(self.device)
            outputs = self._model(data)
            probabilities = torch.softmax(outputs, dim=1)
            predicted = torch.argmax(probabilities, dim=1)
            confidence = torch.max(probabilities, dim=1)[0]

        result: dict[str, Any] = {
            "predictions": predicted.cpu().numpy().tolist(),
            "confidences": confidence.cpu().numpy().tolist(),
        }

        if self.return_probabilities:
            result["probabilities"] = probabilities.cpu().numpy().tolist()

        avg_conf = float(np.mean(result["confidences"]))
        if avg_conf < self.confidence_threshold:
            logger.warning(
                "Average confidence %.3f below threshold %.3f",
                avg_conf, self.confidence_threshold,
            )

        return result
