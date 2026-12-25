"""
JSONL Dataset Loader for Novel Consistency Classification.
Loads data from JSONL file where each line is a JSON object with story_id, novel, backstory, label.
"""

import json
from pathlib import Path
from typing import List, Dict, Any


def load_jsonl_dataset(jsonl_path: str) -> List[Dict[str, Any]]:
    """
    Load dataset from JSONL file.

    Each line should be a JSON object with:
    {
        "story_id": "001",
        "novel": "full novel text...",
        "backstory": "backstory text...",
        "label": 0 or 1
    }

    Args:
        jsonl_path: Path to the JSONL file

    Returns:
        List of story dictionaries
    """
    stories = []
    try:
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    story = json.loads(line)
                    # Validate required fields
                    required_fields = ['story_id', 'novel', 'backstory', 'label']
                    if not all(field in story for field in required_fields):
                        print(f"Warning: Line {line_num} missing required fields, skipping")
                        continue
                    if not isinstance(story['label'], int) or story['label'] not in [0, 1]:
                        print(f"Warning: Line {line_num} has invalid label, skipping")
                        continue
                    stories.append(story)
                except json.JSONDecodeError as e:
                    print(f"Warning: Line {line_num} has invalid JSON: {e}, skipping")
                    continue
    except FileNotFoundError:
        print(f"Error: JSONL file not found at {jsonl_path}")
        return []
    except Exception as e:
        print(f"Error loading JSONL file: {e}")
        return []

    print(f"Loaded {len(stories)} stories from {jsonl_path}")
    return stories


def get_novels_from_dataset(dataset: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Extract novels from dataset for processing.

    Args:
        dataset: List of story dicts

    Returns:
        List of dicts with story_id, split="novel", text
    """
    return [
        {
            "story_id": story["story_id"],
            "split": "novel",
            "text": story["novel"]
        }
        for story in dataset
    ]


def get_backstories_from_dataset(dataset: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Extract backstories from dataset for processing.

    Args:
        dataset: List of story dicts

    Returns:
        List of dicts with story_id, split="backstory", text
    """
    return [
        {
            "story_id": story["story_id"],
            "split": "backstory",
            "text": story["backstory"]
        }
        for story in dataset
    ]


def get_labels_from_dataset(dataset: List[Dict[str, Any]]) -> Dict[str, int]:
    """
    Extract labels from dataset for evaluation.

    Args:
        dataset: List of story dicts

    Returns:
        Dict mapping story_id to label (0 or 1)
    """
    return {story["story_id"]: story["label"] for story in dataset}