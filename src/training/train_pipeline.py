"""
Training Pipeline for Binary Classifier.
Trains the novel consistency classifier on the JSONL dataset.
"""

from pathlib import Path
from src.utils import load_yaml_config, get_logger, get_project_root
from src.data.jsonl_dataset import load_jsonl_dataset
from src.models.binary_classifier import BinaryClassifier


def main():
    """Main training function."""
    logger = get_logger(__name__)
    project_root = get_project_root()

    logger.info("Starting training pipeline...")

    # Load configurations
    paths_config = load_yaml_config(str(project_root / "configs" / "paths.yaml"))
    models_config = load_yaml_config(str(project_root / "configs" / "models.yaml"))

    # Load dataset
    jsonl_path = paths_config.get("labels_path", "data/raw/stories.jsonl")
    dataset = load_jsonl_dataset(jsonl_path)

    if not dataset:
        logger.error("No dataset loaded, exiting")
        return

    # Initialize and train classifier
    classifier = BinaryClassifier()
    metrics = classifier.train(dataset, models_config)

    logger.info(f"Training completed. Validation accuracy: {metrics['accuracy']:.3f}")
    logger.info(f"Model saved to {classifier.model_path}")


if __name__ == "__main__":
    main()