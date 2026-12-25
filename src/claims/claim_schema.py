"""
Schema definitions for claims and evidence snippets.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class Claim:
    """
    Represents an atomic claim extracted from a backstory.
    """
    id: str
    story_id: str
    text: str
    character: Optional[str] = None
    time_info: Optional[str] = None
    type: Optional[str] = None
    polarity: Optional[str] = None  # e.g. "positive", "negative", "unknown"
    tense: Optional[str] = None     # e.g. "past", "present", "future", "unknown"
    
    def __repr__(self) -> str:
        return f"Claim(id={self.id}, story_id={self.story_id}, text={self.text[:50]}...)"


@dataclass
class EvidenceSnippet:
    """
    Represents a retrieved passage from the novel that serves as evidence
    for or against a claim.
    """
    story_id: str
    chunk_id: int
    text: str
    score: float
    
    def __repr__(self) -> str:
        return f"EvidenceSnippet(story_id={self.story_id}, chunk_id={self.chunk_id}, score={self.score:.2f}, text={self.text[:50]}...)"
