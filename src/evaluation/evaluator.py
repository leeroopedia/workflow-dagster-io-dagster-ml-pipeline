"""Model evaluation with per-class metrics and confusion matrix analysis.

Provides comprehensive evaluation of trained models including accuracy,
precision, recall, F1 scores per class, and confusion matrix generation.
Uses scikit-learn for standardized metric computation.
"""

import logging
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset

from src.utils.helpers import get_device

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Evaluates a trained PyTorch model on held-out test data.

    Generates per-class metrics, confusion matrices, and summary
    statistics for model performance assessment.

    Args:
        batch_size: Batch size for evaluation data loader.
        device: Compute device preference ("auto", "cpu", "cuda").
    """

    def __init__(self, batch_size: int = 64, device: str = "auto"):
        self.batch_size = batch_size
        self.device = get_device(device)

    def evaluate(
        self,
        model: torch.nn.Module,
        test_data: torch.Tensor,
        test_labels: torch.Tensor,
    ) -> dict[str, Any]:
        """Run evaluation on a test dataset.

        Args:
            model: Trained PyTorch model.
            test_data: Test input tensors.
            test_labels: Test target tensors.

        Returns:
            Dictionary containing:
                - test_accuracy (float): Overall accuracy on test set.
                - predictions (list[int]): Model predictions.
                - labels (list[int]): Ground truth labels.
                - classification_report (dict): Per-class metrics.
                - confusion_matrix (np.ndarray): Confusion matrix.
        """
        model.to(self.device)
        model.eval()

        test_dataset = TensorDataset(test_data, test_labels)
        test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False)

        all_predictions: list[int] = []
        all_labels: list[int] = []

        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                outputs = model(data)
                _, predicted = torch.max(outputs.data, 1)
                all_predictions.extend(predicted.cpu().numpy().tolist())
                all_labels.extend(target.cpu().numpy().tolist())

        predictions_arr = np.array(all_predictions)
        labels_arr = np.array(all_labels)

        test_accuracy = float(np.mean(predictions_arr == labels_arr))
        cm = confusion_matrix(labels_arr, predictions_arr)
        class_report = classification_report(labels_arr, predictions_arr, output_dict=True)

        logger.info("Test accuracy: %.4f (%d samples)", test_accuracy, len(labels_arr))
        logger.info(
            "Macro avg - Precision: %.4f, Recall: %.4f, F1: %.4f",
            class_report["macro avg"]["precision"],
            class_report["macro avg"]["recall"],
            class_report["macro avg"]["f1-score"],
        )

        return {
            "test_accuracy": test_accuracy,
            "predictions": all_predictions,
            "labels": all_labels,
            "classification_report": class_report,
            "confusion_matrix": cm,
        }

    @staticmethod
    def plot_confusion_matrix(
        cm: np.ndarray,
        save_path: str | None = None,
    ) -> plt.Figure:
        """Generate a confusion matrix heatmap.

        Args:
            cm: Confusion matrix from evaluate().
            save_path: Optional path to save the figure.

        Returns:
            Matplotlib Figure object.
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_title("Confusion Matrix - Test Set")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

        if save_path:
            fig.savefig(save_path, bbox_inches="tight", dpi=150)
            logger.info("Confusion matrix saved to %s", save_path)

        return fig
