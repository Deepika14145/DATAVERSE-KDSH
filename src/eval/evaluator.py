"""
Evaluation Module for Novel-Backstory Consistency Classification.

This module provides evaluation functionality for the LLM-based classifier,
computing metrics like accuracy and binary cross-entropy loss on JSONL datasets.
"""

import math
from typing import List, Dict, Any
from src.data.json_dataset import iter_examples
from src.models.llm_classifier import LLMConsistencyClassifier


def binary_cross_entropy_loss(p_true: float) -> float:
    """
    Compute binary cross-entropy loss for a single prediction.

    Uses the formula: -log(p_true + epsilon) where epsilon prevents log(0).

    Args:
        p_true: Probability assigned to the correct class (0.0 to 1.0)

    Returns:
        Loss value (0.0 for perfect prediction, >0 for imperfect predictions)

    Examples:
        >>> binary_cross_entropy_loss(1.0)  # Perfect prediction
        0.0
        >>> binary_cross_entropy_loss(0.5)  # Uncertain
        0.6931471805599453
        >>> binary_cross_entropy_loss(0.1)  # Wrong/confident in wrong class
        2.302585092994046
    """
    epsilon = 1e-8  # Small value to prevent log(0)
    return -math.log(p_true + epsilon)


def evaluate_dataset(jsonl_path: str, classifier: LLMConsistencyClassifier) -> List[Dict[str, Any]]:
    """
    Evaluate the classifier on a JSONL dataset.

    Processes each example in the dataset, gets predictions from the classifier,
    and computes evaluation metrics including loss.

    Args:
        jsonl_path: Path to the JSONL dataset file
        classifier: Trained/predictive classifier instance

    Returns:
        List of evaluation result dictionaries, each containing:
        - story_id: Unique identifier for the example
        - actual_label: Ground truth label (0=consistent, 1=contradictory)
        - predicted_label: Classifier prediction (0 or 1)
        - loss: Binary cross-entropy loss for this example
        - reason: Natural language explanation from classifier
    """
    results = []

    for story_id, text_input, actual_label in iter_examples(jsonl_path):
        # Get classifier prediction
        prediction = classifier.score_example(text_input)

        predicted_label = prediction["predicted_label"]
        probabilities = prediction["probabilities"]
        reason = prediction["reason"]

        # Compute loss using probability of the actual label
        p_true = probabilities[str(actual_label)]
        loss = binary_cross_entropy_loss(p_true)

        # Create result dictionary
        result = {
            "story_id": story_id,
            "actual_label": actual_label,
            "predicted_label": predicted_label,
            "loss": loss,
            "reason": reason
        }

        results.append(result)

    return results


def print_metrics(results: List[Dict[str, Any]]) -> None:
    """
    Print summary metrics for evaluation results.

    Computes and displays accuracy and average loss across all examples.

    Args:
        results: List of evaluation result dictionaries from evaluate_dataset()

    Prints:
        - Number of examples evaluated
        - Accuracy (percentage of correct predictions)
        - Average loss (mean binary cross-entropy loss)
    """
    if not results:
        print("No results to evaluate")
        return

    total_examples = len(results)
    correct_predictions = sum(1 for r in results if r["actual_label"] == r["predicted_label"])
    total_loss = sum(r["loss"] for r in results)

    accuracy = correct_predictions / total_examples * 100.0
    average_loss = total_loss / total_examples

    print("Evaluation Metrics:")
    print(f"  Examples evaluated: {total_examples}")
    print(f"  Accuracy: {accuracy:.2f}%")
    print(f"  Average loss: {average_loss:.4f}")


# Example usage and testing
if __name__ == "__main__":
    from src.models.llm_classifier import LLMConsistencyClassifier

    # Test the evaluator with mock classifier
    classifier = LLMConsistencyClassifier("test-model", temperature=0.0)

    jsonl_path = "data/raw/novel_backstories.jsonl"

    print("Running evaluation...")
    results = evaluate_dataset(jsonl_path, classifier)

    print(f"\nEvaluated {len(results)} examples")
    print("\nFirst few results:")
    for i, result in enumerate(results[:3]):
        print(f"  {i+1}. Story {result['story_id']}: actual={result['actual_label']}, predicted={result['predicted_label']}, loss={result['loss']:.4f}")

    print("\nSummary metrics:")
    print_metrics(results)