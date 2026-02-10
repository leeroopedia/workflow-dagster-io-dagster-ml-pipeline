# Dagster ML Pipeline: MNIST Digit Classification

> Production-ready ML pipeline that trains, evaluates, and deploys a CNN digit classifier using Dagster orchestration and PyTorch.

## Overview

### What is this?

A complete machine learning pipeline that takes raw image data and produces a deployed, production-ready model for recognizing handwritten digits. It handles everything from downloading data through training a neural network, evaluating its performance, and deciding whether the model is good enough to deploy -- all orchestrated through Dagster's asset-based framework.

### Why use this?

Building ML systems involves many interdependent steps that need to run in the right order with proper quality checks. Without a structured pipeline, teams end up with fragile scripts, inconsistent preprocessing between training and inference, and no visibility into what happened between model versions. This pipeline provides reproducible data splits, automated quality gates, configurable hyperparameters, and full lineage tracking from data to deployment.

### When to use this?

Use this workflow when you need to:

- Build a reproducible ML training pipeline with automated quality assurance
- Standardize model training across a team with configurable experiments
- Enforce accuracy thresholds before models reach production
- Maintain audit trails from data preparation through inference

**Example use cases:**

- Training and deploying image classification models with quality gates
- Setting up a reference ML pipeline architecture for a new project
- Learning how Dagster orchestrates multi-step ML workflows
- Experimenting with CNN hyperparameters using YAML configuration

---

## Quick Start

### Prerequisites

- Python 3.10+
- ~500 MB disk space (for MNIST data and model artifacts)
- GPU optional (automatically detected; CPU works fine for MNIST)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-dagster-io-dagster-ml-pipeline.git
cd workflow-dagster-io-dagster-ml-pipeline
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run the full pipeline: data → training → evaluation → deployment
python scripts/train.py

# Use a custom config file
python scripts/train.py --config config/default.yaml

# Quick experiment with fewer epochs
python scripts/train.py --epochs 5 --lr 0.0005

# Force deploy regardless of accuracy threshold
python scripts/train.py --force-deploy
```

---

## Project Structure

```
workflow-dagster-io-dagster-ml-pipeline/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Hyperparameters and pipeline settings
├── src/
│   ├── data/
│   │   └── dataset.py            # MNIST download, normalization, splitting
│   ├── models/
│   │   └── cnn.py                # DigitCNN architecture (3-layer CNN)
│   ├── training/
│   │   └── trainer.py            # Training loop with early stopping + LR scheduling
│   ├── evaluation/
│   │   └── evaluator.py          # Per-class metrics, confusion matrix
│   ├── deployment/
│   │   ├── model_store.py        # Local and S3 model storage backends
│   │   └── deployer.py           # Quality gate logic for production deployment
│   ├── inference/
│   │   └── predictor.py          # Batch and real-time prediction services
│   └── utils/
│       ├── config.py             # YAML configuration loader
│       └── helpers.py            # Device selection, optimizer factory
├── dagster_pipeline/
│   └── definitions.py            # Dagster assets, jobs, and resource definitions
├── scripts/
│   ├── train.py                  # Full pipeline entry point
│   ├── evaluate.py               # Standalone model evaluation
│   ├── predict.py                # Run inference on sample images
│   └── run_dagster.py            # Launch Dagster webserver
└── tests/
    ├── test_model.py             # CNN architecture tests
    └── test_data.py              # Data preprocessing tests
```

**Why this structure?** The pipeline is organized by ML lifecycle stage (data, models, training, evaluation, deployment, inference) rather than by file type. This matches how ML practitioners think about the workflow and makes it clear where to look when debugging a specific stage. The `scripts/` directory provides standalone entry points, while `dagster_pipeline/` adds orchestration on top of the same core code.

---

## Configuration

All parameters are configurable through `config/default.yaml`. Create additional YAML files in `config/` for different experiments.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `data.validation_split` | Fraction of training data for validation | `0.2` |
| `data.random_seed` | Seed for reproducible splits | `42` |
| `model.conv1_channels` | First conv layer channels | `32` |
| `model.conv2_channels` | Second conv layer channels | `64` |
| `model.conv3_channels` | Third conv layer channels | `128` |
| `model.hidden_size` | First FC layer size | `256` |
| `training.batch_size` | Training batch size | `64` |
| `training.learning_rate` | Initial learning rate | `0.001` |
| `training.epochs` | Maximum training epochs | `30` |
| `training.optimizer` | Optimizer type (`adam` or `sgd`) | `adam` |
| `training.patience` | Early stopping patience (epochs) | `7` |
| `deployment.accuracy_threshold` | Minimum accuracy for auto-deploy | `0.90` |
| `inference.confidence_threshold` | Low-confidence prediction threshold | `0.8` |

---

## Detailed Usage

### Step-by-Step Guide

**1. Data Ingestion and Preprocessing**

Downloads the MNIST dataset (60,000 training + 10,000 test images), normalizes pixel values using precomputed statistics (mean=0.1307, std=0.3081), and creates a stratified 80/20 train/validation split.

**2. Model Training**

Trains a three-layer CNN (DigitCNN) with batch normalization, dropout, and adaptive pooling. Supports early stopping based on validation accuracy and StepLR scheduling.

**3. Model Evaluation**

Evaluates on the held-out test set with per-class precision/recall/F1 scores and confusion matrix visualization.

**4. Deployment with Quality Gates**

Checks if test accuracy meets the configured threshold (default: 90%). Supports three strategies: automatic quality-based deployment, force deployment, and custom model selection.

**5. Inference**

Loads the deployed model for batch or real-time predictions with confidence scoring.

### Running with Dagster

For orchestrated execution with the Dagster UI:

```bash
# Install Dagster if not already installed
pip install dagster dagster-webserver

# Launch the webserver
python scripts/run_dagster.py

# Or directly:
dagster dev -f dagster_pipeline/definitions.py
```

Open http://127.0.0.1:3000 to access the Dagster UI where you can trigger jobs, monitor runs, and inspect asset metadata.

### Standalone Scripts

```bash
# Evaluate a specific saved model
python scripts/evaluate.py --model-name production_20240101_120000_0p9543

# Save confusion matrix visualization
python scripts/evaluate.py --save-confusion-matrix confusion_matrix.png

# Batch inference with 200 sample images
python scripts/predict.py --mode batch --num-images 200

# Real-time inference with probability distributions
python scripts/predict.py --mode realtime --return-probabilities
```

### CLI Options

All scripts support `--help` for full documentation:

```bash
python scripts/train.py --help
python scripts/evaluate.py --help
python scripts/predict.py --help
```

---

## Development

### Running Tests

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test file
python -m pytest tests/test_model.py -v

# Run without pytest
python tests/test_model.py
python tests/test_data.py
```

### Code Style

The project follows standard Python conventions with type hints on all public functions and module-level docstrings.

---

## References

- [Dagster ML Pipeline Tutorial](https://docs.dagster.io/examples/full-pipelines/ml) - Original tutorial this workflow is based on
- [Dagster Documentation](https://docs.dagster.io) - Dagster framework documentation
- [PyTorch Documentation](https://pytorch.org/docs/) - PyTorch deep learning framework
- [MNIST Database](https://en.wikipedia.org/wiki/MNIST_database) - The handwritten digit dataset used in this pipeline

---

## License

Apache License 2.0
