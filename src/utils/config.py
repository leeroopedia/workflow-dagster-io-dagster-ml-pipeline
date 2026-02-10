"""Configuration loading utilities.

Loads YAML configuration files and provides default values for all
pipeline parameters. Supports merging multiple config files for
experiment management.
"""

from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG = {
    "data": {
        "data_dir": "./data",
        "validation_split": 0.2,
        "random_seed": 42,
        "mnist_mean": 0.1307,
        "mnist_std": 0.3081,
        "num_classes": 10,
    },
    "model": {
        "conv1_channels": 32,
        "conv2_channels": 64,
        "conv3_channels": 128,
        "dropout1_rate": 0.1,
        "dropout2_rate": 0.2,
        "hidden_size": 256,
        "use_batch_norm": True,
    },
    "training": {
        "batch_size": 64,
        "learning_rate": 0.001,
        "epochs": 30,
        "optimizer": "adam",
        "momentum": 0.9,
        "weight_decay": 1e-5,
        "use_lr_scheduler": True,
        "lr_step_size": 10,
        "lr_gamma": 0.1,
        "use_early_stopping": True,
        "patience": 7,
        "min_delta": 0.001,
    },
    "evaluation": {
        "batch_size": 64,
        "accuracy_threshold": 0.90,
    },
    "deployment": {
        "accuracy_threshold": 0.90,
        "models_dir": "./models",
        "force_deploy": False,
    },
    "inference": {
        "batch_size": 64,
        "confidence_threshold": 0.8,
        "device": "auto",
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override dict into base dict."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load configuration from a YAML file, merged with defaults.

    Args:
        config_path: Path to a YAML config file. If None, returns defaults.

    Returns:
        Complete configuration dictionary with all parameters.
    """
    config = DEFAULT_CONFIG.copy()

    if config_path is not None:
        config_path = Path(config_path)
        if config_path.exists():
            with open(config_path) as f:
                user_config = yaml.safe_load(f) or {}
            config = _deep_merge(config, user_config)

    return config
