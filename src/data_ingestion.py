"""
Data ingestion module for Pathway tables.
Reads data from JSONL file containing labeled stories.
Uses real Pathway tables when available, falls back to Python lists.
"""

import json
from pathlib import Path
from typing import Any, List, Dict

try:
    import pathway as pw
    # Check if we have the essential Pathway components
    PATHWAY_AVAILABLE = hasattr(pw, 'Schema') and hasattr(pw, 'Table') and hasattr(pw, 'io')
except ImportError:
    PATHWAY_AVAILABLE = False
    # Mock pathway for fallback
    class MockPW:
        class Schema:
            pass
        class Table:
            pass
    pw = MockPW()


# Define schemas for Pathway tables (only if Pathway is available)
if PATHWAY_AVAILABLE:
    class StorySchema(pw.Schema):
        """Schema for story data with novel, backstory, and label."""
        story_id: str
        novel: str
        backstory: str
        label: int
        short_description: str


    class TextSplitSchema(pw.Schema):
        """Schema for text splits (novel/backstory passages)."""
        story_id: str
        split_type: str  # "novel" or "backstory"
        text: str


    class LabelSchema(pw.Schema):
        """Schema for labels and metadata."""
        story_id: str
        label: int
        short_description: str


def load_stories_from_jsonl(jsonl_path: str) -> Any:
    """
    Load stories from JSONL file.

    Returns Pathway table if available, otherwise Python list.
    """
    if PATHWAY_AVAILABLE:
        return pw.io.jsonlines.read(
            jsonl_path,
            schema=StorySchema,
            mode="static"  # Use static mode for batch processing
        )
    else:
        # Fallback: return Python list
        stories = []
        try:
            with open(jsonl_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        stories.append(json.loads(line))
        except Exception as e:
            print(f"Error loading JSONL file {jsonl_path}: {e}")
        return stories


def build_novels_table(jsonl_path: str) -> Any:
    """
    Extract novels from JSONL file.

    Returns Pathway table if available, otherwise Python list.
    """
    if PATHWAY_AVAILABLE:
        stories_table = load_stories_from_jsonl(jsonl_path)
        return stories_table.select(
            story_id=stories_table.story_id,
            split_type="novel",  # Set to "novel"
            text=stories_table.novel
        )
    else:
        # Fallback: return Python list
        stories = load_stories_from_jsonl(jsonl_path)
        rows = []
        for story in stories:
            rows.append({
                "story_id": story.get('story_id', ''),
                "split_type": "novel",
                "text": story.get('novel', ''),
            })
        return rows


def build_backstories_table(jsonl_path: str) -> Any:
    """
    Extract backstories from JSONL file.

    Returns Pathway table if available, otherwise Python list.
    """
    if PATHWAY_AVAILABLE:
        stories_table = load_stories_from_jsonl(jsonl_path)
        return stories_table.select(
            story_id=stories_table.story_id,
            split_type="backstory",  # Set to "backstory"
            text=stories_table.backstory
        )
    else:
        # Fallback: return Python list
        stories = load_stories_from_jsonl(jsonl_path)
        rows = []
        for story in stories:
            rows.append({
                "story_id": story.get('story_id', ''),
                "split_type": "backstory",
                "text": story.get('backstory', ''),
            })
        return rows


def load_labels_from_jsonl(jsonl_path: str) -> Any:
    """
    Load labels from JSONL file for evaluation.

    Returns Pathway table if available, otherwise Python list.
    """
    if PATHWAY_AVAILABLE:
        stories_table = load_stories_from_jsonl(jsonl_path)
        return stories_table.select(
            story_id=stories_table.story_id,
            label=stories_table.label,
            short_description=stories_table.short_description
        )
    else:
        # Fallback: return Python list
        stories = load_stories_from_jsonl(jsonl_path)
        labels = []
        for story in stories:
            labels.append({
                "story_id": story.get('story_id', ''),
                "label": story.get('label', 0),
                "short_description": story.get('short_description', ''),
            })
        return labels


def table_to_rows(table: Any) -> List[Dict[str, Any]]:
    """
    Convert Pathway table to list of dicts for compatibility.
    This is a helper for debugging/testing.
    """
    # For now, return empty list since we can't easily convert Pathway tables to Python lists
    # In production, you'd use output connectors instead
    return []
