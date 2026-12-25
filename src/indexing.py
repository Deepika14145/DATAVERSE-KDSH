"""
Vector indexing using Pathway tables.
Adds base_score field to chunk data.
"""

try:
    import pathway as pw
    # Check if we have the essential Pathway components
    PATHWAY_AVAILABLE = hasattr(pw, 'Schema') and hasattr(pw, 'Table') and hasattr(pw, 'io')
except ImportError:
    PATHWAY_AVAILABLE = False
    pw = None

from typing import Any, List, Dict


if PATHWAY_AVAILABLE:
    class ChunkIndexSchema(pw.Schema):
        """Schema for indexed chunks with base scores."""
        story_id: str
        chunk_id: int
        text: str
        position: int
        base_score: float
else:
    ChunkIndexSchema = Any  # Fallback type


def build_chunk_index(chunks_table: Any) -> Any:
    """
    Build a chunk index from chunks table.

    Args:
        chunks_table: Pathway table or list with chunk data

    Returns:
        Pathway table or list with base_score field added
    """
    if PATHWAY_AVAILABLE:
        return chunks_table.select(
            story_id=chunks_table.story_id,
            chunk_id=chunks_table.chunk_id,
            text=chunks_table.text,
            position=chunks_table.position,
            base_score=0.0  # dummy score for now
        )
    else:
        # Fallback: process Python list
        indexed_chunks = []
        for chunk in chunks_table:
            indexed_chunks.append({
                'story_id': chunk.get('story_id', ''),
                'chunk_id': chunk.get('chunk_id', 0),
                'text': chunk.get('text', ''),
                'position': chunk.get('position', 0),
                'base_score': 0.0  # dummy score for now
            })
        return indexed_chunks
