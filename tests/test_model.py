"""Tests for the DigitCNN model architecture."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.cnn import DigitCNN


def test_default_model_forward_pass():
    """Test that default model produces correct output shape."""
    model = DigitCNN()
    x = torch.randn(4, 1, 28, 28)
    output = model(x)
    assert output.shape == (4, 10), f"Expected (4, 10), got {output.shape}"


def test_custom_config_model():
    """Test model with custom configuration."""
    config = {
        "conv1_channels": 16,
        "conv2_channels": 32,
        "conv3_channels": 64,
        "hidden_size": 128,
        "use_batch_norm": False,
    }
    model = DigitCNN(config)
    x = torch.randn(2, 1, 28, 28)
    output = model(x)
    assert output.shape == (2, 10)


def test_model_no_nan_outputs():
    """Test that model outputs contain no NaN values."""
    model = DigitCNN()
    x = torch.randn(8, 1, 28, 28)
    output = model(x)
    assert not torch.isnan(output).any(), "Model produced NaN outputs"


def test_model_gradients():
    """Test that gradients flow through the model."""
    model = DigitCNN()
    x = torch.randn(2, 1, 28, 28)
    output = model(x)
    loss = output.sum()
    loss.backward()

    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"No gradient for {name}"


if __name__ == "__main__":
    test_default_model_forward_pass()
    test_custom_config_model()
    test_model_no_nan_outputs()
    test_model_gradients()
    print("All tests passed!")
