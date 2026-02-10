"""Model storage abstraction for local and cloud backends.

Provides a consistent interface for saving, loading, and listing trained
models. Supports local filesystem storage for development and S3 for
production deployments.
"""

import io
import logging
import os
import pickle
from abc import ABC, abstractmethod
from typing import Any

logger = logging.getLogger(__name__)


class ModelStore(ABC):
    """Abstract interface for model persistence."""

    @abstractmethod
    def save_model(self, model_data: Any, model_name: str) -> None:
        """Save a model with the given name."""

    @abstractmethod
    def load_model(self, model_name: str) -> Any:
        """Load a model by name."""

    @abstractmethod
    def list_models(self) -> list[str]:
        """List available models, newest first."""


class LocalModelStore(ModelStore):
    """Store models as pickle files on the local filesystem.

    Args:
        models_dir: Directory for model storage. Created if it doesn't exist.
    """

    def __init__(self, models_dir: str = "./models"):
        self.models_dir = models_dir
        os.makedirs(models_dir, exist_ok=True)

    def save_model(self, model_data: Any, model_name: str) -> None:
        """Save model data as a pickle file.

        Args:
            model_data: Model object or dict to persist.
            model_name: Name for the saved model (without extension).
        """
        path = os.path.join(self.models_dir, f"{model_name}.pkl")
        with open(path, "wb") as f:
            pickle.dump(model_data, f)
        logger.info("Model saved to %s", path)

    def load_model(self, model_name: str) -> Any:
        """Load a model from a pickle file.

        Args:
            model_name: Name of the model to load (without extension).

        Returns:
            The deserialized model object.

        Raises:
            FileNotFoundError: If the model file doesn't exist.
        """
        path = os.path.join(self.models_dir, f"{model_name}.pkl")
        with open(path, "rb") as f:
            model = pickle.load(f)
        logger.info("Model loaded from %s", path)
        return model

    def list_models(self) -> list[str]:
        """List available models sorted by modification time (newest first).

        Returns:
            List of model names without file extensions.
        """
        if not os.path.exists(self.models_dir):
            return []

        model_files = [f for f in os.listdir(self.models_dir) if f.endswith(".pkl")]
        model_files.sort(
            key=lambda x: os.path.getmtime(os.path.join(self.models_dir, x)),
            reverse=True,
        )
        return [os.path.splitext(f)[0] for f in model_files]


class S3ModelStore(ModelStore):
    """Store models in Amazon S3 for production use.

    Requires boto3 and valid AWS credentials. Models are saved using
    PyTorch's state_dict serialization.

    Args:
        bucket_name: S3 bucket for model storage.
        prefix: Key prefix for all model files.
    """

    def __init__(self, bucket_name: str, prefix: str = "models/"):
        self.bucket_name = bucket_name
        self.prefix = prefix

    def save_model(self, model_data: Any, model_name: str) -> None:
        """Save a model's state dict to S3.

        Args:
            model_data: PyTorch model with state_dict().
            model_name: Name for the saved model.
        """
        import boto3
        import torch

        buffer = io.BytesIO()
        torch.save(model_data.state_dict(), buffer)
        buffer.seek(0)

        key = f"{self.prefix}{model_name}.pth"
        s3 = boto3.client("s3")
        s3.upload_fileobj(buffer, self.bucket_name, key)
        logger.info("Model saved to s3://%s/%s", self.bucket_name, key)

    def load_model(self, model_name: str) -> Any:
        """Load a model state dict from S3.

        Args:
            model_name: Name of the model to load.

        Returns:
            Model state dict.
        """
        import boto3
        import torch

        buffer = io.BytesIO()
        key = f"{self.prefix}{model_name}.pth"

        s3 = boto3.client("s3")
        s3.download_fileobj(self.bucket_name, key, buffer)
        buffer.seek(0)

        return torch.load(buffer, weights_only=True)

    def list_models(self) -> list[str]:
        """List models in S3 sorted by last modified (newest first).

        Returns:
            List of model names without file extensions.
        """
        import boto3

        s3 = boto3.client("s3")
        try:
            response = s3.list_objects_v2(Bucket=self.bucket_name, Prefix=self.prefix)
            if "Contents" not in response:
                return []

            objects = [
                {"key": obj["Key"], "modified": obj["LastModified"]}
                for obj in response["Contents"]
                if obj["Key"].endswith(".pth")
            ]
            objects.sort(key=lambda x: x["modified"], reverse=True)
            return [os.path.splitext(os.path.basename(o["key"]))[0] for o in objects]
        except Exception:
            logger.exception("Failed to list models from S3")
            return []
