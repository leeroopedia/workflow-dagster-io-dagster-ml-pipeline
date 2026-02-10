"""Model training loop with early stopping and learning rate scheduling.

Implements a configurable training loop for PyTorch models with support
for validation monitoring, early stopping, and StepLR scheduling.
"""

import logging
from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from src.utils.helpers import get_device, get_optimizer

logger = logging.getLogger(__name__)


class Trainer:
    """Trains a PyTorch model with configurable hyperparameters.

    Supports early stopping based on validation accuracy, learning rate
    scheduling via StepLR, and comprehensive logging of training progress.

    Args:
        config: Training configuration dictionary with keys:
            - batch_size (int): Batch size for data loaders. Default: 64.
            - learning_rate (float): Initial learning rate. Default: 0.001.
            - epochs (int): Maximum training epochs. Default: 30.
            - optimizer (str): "adam" or "sgd". Default: "adam".
            - use_lr_scheduler (bool): Enable StepLR. Default: True.
            - lr_step_size (int): StepLR step size. Default: 10.
            - lr_gamma (float): StepLR gamma. Default: 0.1.
            - use_early_stopping (bool): Enable early stopping. Default: True.
            - patience (int): Early stopping patience. Default: 7.
            - min_delta (float): Minimum improvement. Default: 0.001.
            - device (str): Compute device. Default: "auto".
    """

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.device = get_device(config.get("device", "auto"))
        self.train_losses: list[float] = []
        self.val_accuracies: list[float] = []

    def train(
        self,
        model: nn.Module,
        train_data: torch.Tensor,
        train_labels: torch.Tensor,
        val_data: torch.Tensor,
        val_labels: torch.Tensor,
    ) -> tuple[nn.Module, list[float], list[float]]:
        """Run the full training loop.

        Args:
            model: PyTorch model to train.
            train_data: Training input tensors.
            train_labels: Training target tensors.
            val_data: Validation input tensors.
            val_labels: Validation target tensors.

        Returns:
            Tuple of (trained_model, train_losses, val_accuracies).
        """
        batch_size = self.config.get("batch_size", 64)
        epochs = self.config.get("epochs", 30)
        use_early_stopping = self.config.get("use_early_stopping", True)
        patience = self.config.get("patience", 7)
        min_delta = self.config.get("min_delta", 0.001)

        model.to(self.device)

        # Create data loaders
        train_dataset = TensorDataset(train_data, train_labels)
        val_dataset = TensorDataset(val_data, val_labels)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        # Setup optimizer and criterion
        optimizer = get_optimizer(self.config, model.parameters())
        criterion = nn.CrossEntropyLoss()

        # Setup learning rate scheduler
        scheduler = None
        if self.config.get("use_lr_scheduler", True):
            step_size = self.config.get("lr_step_size", 10)
            gamma = self.config.get("lr_gamma", 0.1)
            scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
            logger.info("Using StepLR scheduler (step_size=%d, gamma=%.2f)", step_size, gamma)

        train_losses: list[float] = []
        val_accuracies: list[float] = []
        best_val_accuracy = 0.0
        patience_counter = 0
        final_epoch = 0

        logger.info(
            "Starting training: batch_size=%d, max_epochs=%d, lr=%.5f",
            batch_size, epochs, self.config.get("learning_rate", 0.001),
        )

        for epoch in range(epochs):
            final_epoch = epoch + 1

            # Training phase
            model.train()
            running_loss = 0.0
            batch_count = 0
            correct_train = 0
            total_train = 0

            for batch_idx, (data, target) in enumerate(train_loader):
                data, target = data.to(self.device), target.to(self.device)
                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()

                running_loss += loss.item()
                batch_count += 1
                _, predicted = torch.max(output.data, 1)
                total_train += target.size(0)
                correct_train += (predicted == target).sum().item()

                if (batch_idx + 1) % 100 == 0:
                    logger.debug(
                        "Epoch %d/%d [%d/%d] Loss: %.4f",
                        epoch + 1, epochs, batch_idx + 1, len(train_loader), loss.item(),
                    )

            avg_loss = running_loss / batch_count
            train_acc = 100.0 * correct_train / total_train
            train_losses.append(avg_loss)

            # Validation phase
            model.eval()
            val_correct = 0
            val_total = 0

            with torch.no_grad():
                for data, target in val_loader:
                    data, target = data.to(self.device), target.to(self.device)
                    outputs = model(data)
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += target.size(0)
                    val_correct += (predicted == target).sum().item()

            val_accuracy = 100.0 * val_correct / val_total
            val_accuracies.append(val_accuracy)

            logger.info(
                "Epoch %d/%d - Loss: %.4f - Train Acc: %.2f%% - Val Acc: %.2f%% - LR: %.6f",
                epoch + 1, epochs, avg_loss, train_acc, val_accuracy,
                optimizer.param_groups[0]["lr"],
            )

            # Early stopping
            if use_early_stopping:
                if val_accuracy > best_val_accuracy + min_delta:
                    best_val_accuracy = val_accuracy
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        logger.info(
                            "Early stopping at epoch %d (best val acc: %.2f%%)",
                            epoch + 1, best_val_accuracy,
                        )
                        break

            if scheduler is not None:
                scheduler.step()

        logger.info(
            "Training complete: %d epochs, best val accuracy: %.2f%%",
            final_epoch, max(val_accuracies) if val_accuracies else 0.0,
        )

        self.train_losses = train_losses
        self.val_accuracies = val_accuracies
        return model, train_losses, val_accuracies
