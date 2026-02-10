"""Shared utility functions for the ML pipeline.

Provides common operations used across data processing, training,
evaluation, and inference stages.
"""

import logging
from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim

logger = logging.getLogger(__name__)


def get_device(preferred: str = "auto") -> torch.device:
    """Select the best available compute device.

    Args:
        preferred: Device preference - "auto", "cpu", "cuda", or "mps".

    Returns:
        A torch.device for computation.
    """
    if preferred == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    elif preferred == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but not available, falling back to CPU")
        device = torch.device("cpu")
    elif preferred == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        logger.warning("MPS requested but not available, falling back to CPU")
        device = torch.device("cpu")
    else:
        device = torch.device(preferred)

    logger.info("Using device: %s", device)
    return device


def get_optimizer(config: Any, model_params: Any) -> optim.Optimizer:
    """Create an optimizer from configuration.

    Args:
        config: Configuration object or dict with optimizer settings.
        model_params: Model parameters to optimize.

    Returns:
        Configured PyTorch optimizer.
    """
    if isinstance(config, dict):
        optimizer_type = config.get("optimizer", "adam")
        lr = config.get("learning_rate", 0.001)
        weight_decay = config.get("weight_decay", 1e-5)
        momentum = config.get("momentum", 0.9)
    else:
        optimizer_type = getattr(config, "optimizer_type", "adam")
        lr = getattr(config, "learning_rate", 0.001)
        weight_decay = getattr(config, "weight_decay", 1e-5)
        momentum = getattr(config, "momentum", 0.9)

    if optimizer_type.lower() == "adam":
        return optim.Adam(model_params, lr=lr, weight_decay=weight_decay)
    elif optimizer_type.lower() == "sgd":
        return optim.SGD(
            model_params, lr=lr, momentum=momentum, weight_decay=weight_decay
        )
    else:
        logger.warning("Unknown optimizer '%s', defaulting to Adam", optimizer_type)
        return optim.Adam(model_params, lr=lr, weight_decay=weight_decay)


def create_conv_block(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    use_batch_norm: bool = True,
) -> nn.Sequential:
    """Create a reusable convolutional block.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        kernel_size: Size of the convolving kernel.
        use_batch_norm: Whether to include batch normalization.

    Returns:
        A sequential block of Conv2d -> BatchNorm/Identity -> ReLU.
    """
    layers: list[nn.Module] = [
        nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2),
    ]
    if use_batch_norm:
        layers.append(nn.BatchNorm2d(out_channels))
    else:
        layers.append(nn.Identity())
    layers.append(nn.ReLU())
    return nn.Sequential(*layers)
