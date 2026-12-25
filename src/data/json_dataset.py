"""
JSONL Dataset Loader for Novel-Backstory Consistency Classification.

This module provides utilities to load datasets from JSONL files for training and inference.
Each line in the JSONL file should be a JSON object with the following structure:
{
    "story_id": "001",
    "novel": "Full novel text...",
    "backstory": "Character backstory text...",
    "label": 0 or 1  (0=consistent, 1=inconsistent)
}

Usage:
- Training code will use iter_examples() to get formatted text inputs for model training
- Inference code will use load_novel_backstory_dataset() to get structured data for prediction
- The text_input format combines novel and backstory with clear separators for the model
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple, Iterator, Any


def load_novel_backstory_dataset(path: str) -> List[Dict[str, Any]]:
    """
    Load the complete dataset from a JSONL file.

    Args:
        path: Path to the JSONL file

    Returns:
        List of dictionaries with keys: story_id, novel, backstory, label

    Raises:
        ValueError: If validation fails on any line
        FileNotFoundError: If the file doesn't exist
    """
    dataset = []
    path_obj = Path(path)

    if not path_obj.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    with open(path_obj, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            try:
                example = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON on line {line_num}: {e}")

            # Validate required fields
            required_fields = ['story_id', 'novel', 'backstory', 'label']
            missing_fields = [field for field in required_fields if field not in example]
            if missing_fields:
                raise ValueError(f"Missing required fields {missing_fields} on line {line_num}")

            # Validate label
            if not isinstance(example['label'], int) or example['label'] not in [0, 1]:
                raise ValueError(f"Invalid label {example['label']} on line {line_num}. Must be 0 or 1.")

            dataset.append(example)

    return dataset


def iter_examples(path: str) -> Iterator[Tuple[str, str, int]]:
    """
    Iterate over examples in the dataset, yielding formatted text inputs.

    This generator is designed for training pipelines that need:
    - story_id: for tracking and evaluation
    - text_input: concatenated novel + backstory with clear separators
    - label: ground truth for supervised learning

    The text_input format helps models distinguish between novel and backstory content.

    Args:
        path: Path to the JSONL file

    Yields:
        Tuples of (story_id, text_input, label)
    """
    dataset = load_novel_backstory_dataset(path)

    for example in dataset:
        story_id = example['story_id']
        novel = example['novel']
        backstory = example['backstory']
        label = example['label']

        # Create formatted text input
        text_input = f"<NOVEL>\n{novel}\n\n<BACKSTORY>\n{backstory}"

        yield story_id, text_input, label


if __name__ == "__main__":
    # Demo: load and inspect the dataset
    dataset_path = "data/raw/novel_backstories.jsonl"

    try:
        print(f"Loading dataset from {dataset_path}...")
        dataset = load_novel_backstory_dataset(dataset_path)
        print(f"Loaded {len(dataset)} examples")

        if dataset:
            print("\nFirst example:")
            first = dataset[0]
            print(f"  story_id: {first['story_id']}")
            print(f"  label: {first['label']}")
            print(f"  novel preview: {first['novel'][:100]}...")
            print(f"  backstory preview: {first['backstory'][:100]}...")

            print("\nFirst formatted text input:")
            examples_iter = iter_examples(dataset_path)
            story_id, text_input, label = next(examples_iter)
            print(f"  story_id: {story_id}")
            print(f"  label: {label}")
            print(f"  text_input preview: {text_input[:200]}...")

    except Exception as e:
        print(f"Error: {e}")