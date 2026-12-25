"""
Parse backstory text into atomic claims.
"""

import re
from typing import List
from .claim_schema import Claim
from ..nlp.preprocessing import split_into_sentences


def infer_polarity(sentence: str) -> str:
    """
    Infer polarity of a sentence using simple heuristics.
    
    Args:
        sentence: Input sentence
        
    Returns:
        "positive", "negative", or "unknown"
    """
    negation_words = ["not", "never", "no", "none", "n't", "cannot", "can't", "won't", "shouldn't"]
    lower_sentence = sentence.lower()
    
    # Check for negation words
    for word in negation_words:
        if word in lower_sentence:
            return "negative"
    
    # Default to positive if no negation found
    return "positive"


def infer_tense(sentence: str) -> str:
    """
    Infer tense of a sentence using simple heuristics.
    
    Args:
        sentence: Input sentence
        
    Returns:
        "past", "present", "future", or "unknown"
    """
    lower_sentence = sentence.lower()
    
    # Future markers
    if "will" in lower_sentence or "going to" in lower_sentence:
        return "future"
    
    # Past markers
    past_markers = ["was", "were", "had", "did", "went", "came", "saw", "said", "told", "asked"]
    for marker in past_markers:
        if marker in lower_sentence:
            return "past"
    
    # Check for verbs ending in "ed" (simple heuristic for past tense)
    # Look for word patterns like "worked", "played", etc.
    if re.search(r'\b\w+ed\b', lower_sentence):
        return "past"
    
    # Default to present
    return "present"


def parse_backstory_to_claims(story_id: str, backstory_text: str) -> List[Claim]:
    """
    Parse a backstory text into a list of atomic claims.
    
    Uses sentence splitting: spaCy if available, else simple split on ".".
    TODO: Replace with more sophisticated NLP-based parsing (dependency parsing,
    semantic role labeling, or LLM-based extraction).
    
    Args:
        story_id: Identifier for the story
        backstory_text: Full text of the backstory
        
    Returns:
        List of Claim objects
    """
    claims = []
    
    # Use improved sentence splitting
    sentences = split_into_sentences(backstory_text)
    
    # Create a claim for each non-empty sentence
    for i, sentence in enumerate(sentences):
        if len(sentence) < 5:  # Skip very short fragments
            continue
        
        claim_id = f"{story_id}_claim_{i}"
        
        # Infer polarity and tense
        polarity = infer_polarity(sentence)
        tense = infer_tense(sentence)
        
        claim = Claim(
            id=claim_id,
            story_id=story_id,
            text=sentence,
            character=None,  # TODO: Extract character using NER
            time_info=None,  # TODO: Extract temporal information using NLP
            type=None,  # TODO: Classify claim type (event, attribute, relationship, etc.)
            polarity=polarity,
            tense=tense
        )
        claims.append(claim)
    
    return claims
