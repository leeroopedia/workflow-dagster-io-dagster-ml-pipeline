"""Tests for the data processing pipeline."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset import preprocess_mnist


def test_preprocess_split_sizes():
    """Test that preprocessing creates correct split sizes."""
    # Create mock raw data
    raw_data = {
        "train_data": torch.randn(100, 1, 28, 28),
        "train_labels": torch.randint(0, 10, (100,)),
        "test_data": torch.randn(20, 1, 28, 28),
        "test_labels": torch.randint(0, 10, (20,)),
    }

    processed = preprocess_mnist(raw_data, validation_split=0.2, random_seed=42)

    assert len(processed["train_data"]) == 80
    assert len(processed["val_data"]) == 20
    assert len(processed["test_data"]) == 20


def test_preprocess_preserves_test_set():
    """Test that the test set is not modified during preprocessing."""
    test_data = torch.randn(20, 1, 28, 28)
    test_labels = torch.randint(0, 10, (20,))

    raw_data = {
        "train_data": torch.randn(100, 1, 28, 28),
        "train_labels": torch.randint(0, 10, (100,)),
        "test_data": test_data.clone(),
        "test_labels": test_labels.clone(),
    }

    processed = preprocess_mnist(raw_data)
    assert torch.equal(processed["test_data"], test_data)
    assert torch.equal(processed["test_labels"], test_labels)


if __name__ == "__main__":
    test_preprocess_split_sizes()
    test_preprocess_preserves_test_set()
    print("All tests passed!")
