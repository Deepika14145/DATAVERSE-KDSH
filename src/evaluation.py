"""
Offline evaluation harness for story consistency predictions.
"""

import csv
import os
from dataclasses import dataclass
from typing import Dict


@dataclass
class EvaluationResult:
    """Evaluation metrics for predictions vs ground truth."""
    total: int
    correct: int
    accuracy: float
    tp: int  # True positives: label=1, pred=1
    tn: int  # True negatives: label=0, pred=0
    fp: int  # False positives: label=0, pred=1
    fn: int  # False negatives: label=1, pred=0


def load_ground_truth(labels_path: str) -> Dict[str, int]:
    """
    Load ground truth labels from a JSON file or CSV file.

    For JSON format (preferred):
    {
      "stories": [
        {"story_id": "001", "label": 1, "short_description": "..."},
        ...
      ]
    }

    For CSV format (fallback):
    story_id,label
    001,1
    002,0

    Args:
        labels_path: Path to the JSON or CSV file

    Returns:
        Dict mapping story_id to label (0 or 1). Empty dict if file missing or invalid.
    """
    ground_truth = {}
    if not os.path.exists(labels_path):
        return ground_truth

    try:
        # Try JSON first
        if labels_path.endswith('.json'):
            from src.data_ingestion import load_labels_from_json
            # Extract directory and filename from path
            labels_dir = os.path.dirname(labels_path)
            json_filename = os.path.basename(labels_path)
            labels_data = load_labels_from_json(labels_dir, json_filename)
            for item in labels_data:
                story_id = item.get('story_id', '').strip()
                label = item.get('label')
                if story_id and isinstance(label, int) and label in (0, 1):
                    ground_truth[story_id] = label
        else:
            # Fallback to CSV
            with open(labels_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    story_id = row.get('story_id', '').strip()
                    label_str = row.get('label', '').strip()
                    if story_id and label_str in ('0', '1'):
                        ground_truth[story_id] = int(label_str)
    except Exception:
        # If any error reading the file, return empty dict
        pass

    return ground_truth


def evaluate_predictions(
    ground_truth: Dict[str, int],
    predictions: Dict[str, int],
) -> EvaluationResult:
    """
    Evaluate predictions against ground truth for overlapping story_ids.
    
    Args:
        ground_truth: Dict of story_id -> true label (0 or 1)
        predictions: Dict of story_id -> predicted label (0 or 1)
        
    Returns:
        EvaluationResult with metrics
    """
    # Only consider story_ids present in both
    common_ids = set(ground_truth.keys()) & set(predictions.keys())
    
    if not common_ids:
        return EvaluationResult(total=0, correct=0, accuracy=0.0, tp=0, tn=0, fp=0, fn=0)
    
    tp = tn = fp = fn = 0
    
    for story_id in common_ids:
        true_label = ground_truth[story_id]
        pred_label = predictions[story_id]
        
        if true_label == 1 and pred_label == 1:
            tp += 1
        elif true_label == 0 and pred_label == 0:
            tn += 1
        elif true_label == 0 and pred_label == 1:
            fp += 1
        elif true_label == 1 and pred_label == 0:
            fn += 1
    
    total = len(common_ids)
    correct = tp + tn
    accuracy = correct / total if total > 0 else 0.0
    
    return EvaluationResult(
        total=total,
        correct=correct,
        accuracy=accuracy,
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn
    )
