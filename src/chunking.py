"""
Text chunking for novels using Pathway tables.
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
    class ChunkSchema(pw.Schema):
        """Schema for text chunks."""
        story_id: str
        chunk_id: int
        text: str
        position: int
else:
    ChunkSchema = Any  # Fallback type


def _split_text_into_chunks(text: str, max_chars: int) -> List[Dict[str, Any]]:
    """
    Split text into fixed-size character windows.

    Args:
        text: Text to chunk.
        max_chars: Maximum characters per chunk.

    Returns:
        List of chunk dictionaries with keys: chunk_id, text, position.
    """
    chunks: List[Dict[str, Any]] = []
    text_length = len(text)

    if text_length == 0:
        return chunks

    chunk_id = 0
    position = 0

    while position < text_length:
        end_position = min(position + max_chars, text_length)
        chunk_text = text[position:end_position]

        chunks.append(
            {
                "chunk_id": chunk_id,
                "text": chunk_text,
                "position": position,
            }
        )

        chunk_id += 1
        position = end_position

    return chunks


def chunk_novels_table(novels_table: Any, max_chars: int = 1000) -> Any:
    """
    Chunk novels using Pathway operations if available, otherwise Python lists.

    Args:
        novels_table: Pathway table or list with columns/keys: story_id, text
        max_chars: Maximum characters per chunk.

    Returns:
        Pathway table or list with chunked text: story_id, chunk_id, text, position
    """
    if PATHWAY_AVAILABLE:
        # For now, return the novels table as-is with dummy chunking
        # In a full implementation, you'd implement proper text chunking with Pathway
        return novels_table.select(
            story_id=novels_table.story_id,
            chunk_id=0,  # Single chunk per novel for now
            text=novels_table.text,
            position=0
        )
    else:
        # Fallback: process Python list
        chunks = []
        for novel in novels_table:
            story_id = novel.get('story_id', '')
            text = novel.get('text', '')
            # Simple chunking: single chunk per novel for now
            chunks.append({
                'story_id': story_id,
                'chunk_id': 0,
                'text': text,
                'position': 0
            })
        return chunks
