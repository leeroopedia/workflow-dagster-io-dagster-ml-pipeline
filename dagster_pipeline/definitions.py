"""Dagster definitions for the ML Pipeline.

Registers all assets, resources, jobs, and schedules with Dagster
for orchestrated execution through the webserver UI.
"""

import sys
from pathlib import Path
from typing import Any, Optional

import dagster as dg

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset import load_raw_mnist, preprocess_mnist
from src.deployment.deployer import ModelDeployer
from src.deployment.model_store import LocalModelStore
from src.evaluation.evaluator import ModelEvaluator
from src.models.cnn import DigitCNN
from src.training.trainer import Trainer
from src.utils.config import load_config

# Load default configuration
CONFIG = load_config(Path(__file__).parent.parent / "config" / "default.yaml")


# --- Resources ---


class ModelStoreResource(dg.ConfigurableResource):
    """Dagster resource wrapping the local model store."""

    models_path: str = "./models"

    def get_store(self) -> LocalModelStore:
        return LocalModelStore(self.models_path)


# --- Assets ---


@dg.asset(
    description="Download and load raw MNIST dataset with normalization",
    group_name="data_processing",
)
def raw_mnist_data(context: dg.AssetExecutionContext) -> dict[str, Any]:
    """Download the MNIST dataset with proper normalization."""
    data = load_raw_mnist(
        data_dir=CONFIG["data"]["data_dir"],
        mean=CONFIG["data"]["mnist_mean"],
        std=CONFIG["data"]["mnist_std"],
    )
    context.log.info("Loaded %d training and %d test samples", len(data["train_data"]), len(data["test_data"]))
    return data


@dg.asset(
    description="Preprocess MNIST with stratified train/validation split",
    group_name="data_processing",
)
def processed_mnist_data(context: dg.AssetExecutionContext, raw_mnist_data: dict[str, Any]) -> dict:
    """Create stratified train/validation/test splits."""
    processed = preprocess_mnist(
        raw_mnist_data,
        validation_split=CONFIG["data"]["validation_split"],
        random_seed=CONFIG["data"]["random_seed"],
    )
    context.add_output_metadata({
        "train_samples": len(processed["train_data"]),
        "val_samples": len(processed["val_data"]),
        "test_samples": len(processed["test_data"]),
        "num_classes": CONFIG["data"]["num_classes"],
    })
    return processed


class ModelConfig(dg.Config):
    """Configurable training hyperparameters exposed through Dagster UI."""

    batch_size: int = CONFIG["training"]["batch_size"]
    learning_rate: float = CONFIG["training"]["learning_rate"]
    epochs: int = CONFIG["training"]["epochs"]
    optimizer: str = CONFIG["training"]["optimizer"]
    use_early_stopping: bool = CONFIG["training"]["use_early_stopping"]
    patience: int = CONFIG["training"]["patience"]


@dg.asset(
    description="Train CNN digit classifier with configurable parameters",
    group_name="model_pipeline",
)
def digit_classifier(
    context: dg.AssetExecutionContext,
    processed_mnist_data: dict,
    config: ModelConfig,
) -> DigitCNN:
    """Train the DigitCNN model on preprocessed MNIST data."""
    training_config = {**CONFIG["training"]}
    training_config["batch_size"] = config.batch_size
    training_config["learning_rate"] = config.learning_rate
    training_config["epochs"] = config.epochs
    training_config["optimizer"] = config.optimizer
    training_config["use_early_stopping"] = config.use_early_stopping
    training_config["patience"] = config.patience

    model = DigitCNN(CONFIG["model"])
    trainer = Trainer(training_config)

    trained_model, losses, accuracies = trainer.train(
        model=model,
        train_data=processed_mnist_data["train_data"],
        train_labels=processed_mnist_data["train_labels"],
        val_data=processed_mnist_data["val_data"],
        val_labels=processed_mnist_data["val_labels"],
    )

    context.add_output_metadata({
        "final_val_accuracy": accuracies[-1] if accuracies else 0.0,
        "training_epochs": len(losses),
        "model_parameters": sum(p.numel() for p in trained_model.parameters()),
    })
    return trained_model


@dg.asset(
    description="Evaluate model performance on test set",
    group_name="model_pipeline",
)
def model_evaluation(
    context: dg.AssetExecutionContext,
    digit_classifier: DigitCNN,
    raw_mnist_data: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate the trained model with per-class metrics."""
    evaluator = ModelEvaluator(batch_size=CONFIG["evaluation"]["batch_size"])
    results = evaluator.evaluate(digit_classifier, raw_mnist_data["test_data"], raw_mnist_data["test_labels"])

    report = results["classification_report"]
    context.add_output_metadata({
        "test_accuracy": results["test_accuracy"],
        "precision_macro": float(report["macro avg"]["precision"]),
        "recall_macro": float(report["macro avg"]["recall"]),
        "f1_macro": float(report["macro avg"]["f1-score"]),
    })
    return results


class DeploymentConfig(dg.Config):
    """Deployment configuration exposed through Dagster UI."""

    accuracy_threshold: float = CONFIG["deployment"]["accuracy_threshold"]
    force_deploy: bool = CONFIG["deployment"]["force_deploy"]


@dg.asset(
    description="Deploy model to production if it meets quality threshold",
    group_name="model_pipeline",
)
def production_digit_classifier(
    context: dg.AssetExecutionContext,
    digit_classifier: DigitCNN,
    model_evaluation: dict[str, Any],
    config: DeploymentConfig,
) -> Optional[DigitCNN]:
    """Deploy the model based on quality gates."""
    model_store = LocalModelStore(CONFIG["deployment"]["models_dir"])
    deployer = ModelDeployer(model_store, config.accuracy_threshold)

    result = deployer.deploy(
        model=digit_classifier,
        test_accuracy=model_evaluation["test_accuracy"],
        force=config.force_deploy,
    )

    context.add_output_metadata({
        "deployment_status": result["status"],
        "accuracy": result["accuracy"],
        "threshold": result["threshold"],
    })

    if result["status"] in ("deployed", "deployed_forced"):
        return digit_classifier
    return None


# --- Jobs ---

training_job = dg.define_asset_job(
    name="digit_classifier_training",
    selection=[raw_mnist_data, processed_mnist_data, digit_classifier, model_evaluation],
    description="Train and evaluate digit classification model",
)

deployment_job = dg.define_asset_job(
    name="model_deployment",
    selection=[production_digit_classifier],
    description="Deploy model to production if quality threshold is met",
)

full_pipeline_job = dg.define_asset_job(
    name="full_ml_pipeline",
    selection="*",
    description="Complete ML pipeline from data to deployment",
)


# --- Definitions ---

defs = dg.Definitions(
    assets=[
        raw_mnist_data,
        processed_mnist_data,
        digit_classifier,
        model_evaluation,
        production_digit_classifier,
    ],
    jobs=[training_job, deployment_job, full_pipeline_job],
)
