"""
Rule-based scoring of claims against retrieved evidence.
Classical NLP heuristics for consistency checking.
"""

from dataclasses import dataclass
from typing import List
from src.claims.claim_schema import Claim, EvidenceSnippet


@dataclass
class ClaimEvidenceScore:
    """
    Score object representing the relationship between a claim and an evidence snippet.
    """
    claim_id: str
    story_id: str
    chunk_id: int
    support_score: float
    contradiction_score: float
    uncertainty_score: float


def score_claim_evidence_pair(claim: Claim, snippet_text: str) -> tuple[float, float, float]:
    """
    Compute simple heuristic scores for a single (claim, evidence snippet) pair.
    
    Uses very simple string-based heuristics:
    - support_score: fraction of claim tokens that appear in snippet_text
    - contradiction_score: based on polarity mismatch and token overlap
    - uncertainty_score: 1.0 - max(support_score, contradiction_score)
    
    TODO: Replace with real NLP techniques:
    - Negation detection ("did not", "never", "refused")
    - Antonym matching
    - Temporal consistency checking (claim says "before X" but evidence says "after X")
    - Entity matching (character names, locations)
    - Semantic similarity (using embeddings)
    - Coreference resolution
    
    Args:
        claim: The claim object (includes text and polarity)
        snippet_text: Text of the evidence snippet
        
    Returns:
        Tuple of (support_score, contradiction_score, uncertainty_score)
        All scores normalized to [0.0, 1.0]
    """
    claim_text = claim.text
    
    # Simple tokenization: split on whitespace and convert to lowercase
    claim_tokens = set(claim_text.lower().split())
    snippet_tokens = set(snippet_text.lower().split())
    
    # Remove empty strings and common stopwords (simple list)
    stopwords = {"the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by", "is", "was", "were", "are", "be", "been", "have", "has", "had", "do", "does", "did", "will", "would", "could", "should", "may", "might", "can", "shall"}
    claim_tokens = {t for t in claim_tokens if t and t not in stopwords}
    snippet_tokens = {t for t in snippet_tokens if t and t not in stopwords}
    
    # Support score: fraction of claim tokens that appear in snippet
    if len(claim_tokens) == 0:
        support_score = 0.0
    else:
        overlap = len(claim_tokens & snippet_tokens)
        support_score = overlap / len(claim_tokens)
    
    # Normalize to [0.0, 1.0]
    support_score = max(0.0, min(1.0, support_score))
    
    # Contradiction score: check for polarity mismatch and token overlap
    contradiction_score = 0.0
    if claim.polarity and len(claim_tokens) > 0 and len(snippet_tokens) > 0:
        # Check token overlap (same subject approximation)
        overlap_ratio = len(claim_tokens & snippet_tokens) / len(claim_tokens)
        
        if overlap_ratio > 0.3:  # Threshold for considering same subject
            # Check for negation in snippet
            negation_in_snippet = any(neg in snippet_text.lower() for neg in ["not", "never", "no", "none", "n't", "cannot", "can't", "won't", "shouldn't"])
            
            if claim.polarity == "positive" and negation_in_snippet:
                contradiction_score = 0.7  # Positive claim vs negative evidence
            elif claim.polarity == "negative" and not negation_in_snippet:
                contradiction_score = 0.6  # Negative claim vs positive evidence
    
    # Normalize contradiction_score
    contradiction_score = max(0.0, min(1.0, contradiction_score))
    
    # Uncertainty score: 1.0 - max(support_score, contradiction_score)
    uncertainty_score = 1.0 - max(support_score, contradiction_score)
    uncertainty_score = max(0.0, min(1.0, uncertainty_score))
    
    return (support_score, contradiction_score, uncertainty_score)


def score_claim_with_snippets(claim: Claim, snippets: List[EvidenceSnippet]) -> List[ClaimEvidenceScore]:
    """
    Score a claim against multiple evidence snippets.
    
    Computes scores for each (claim, snippet) pair individually.
    
    Args:
        claim: The claim to score
        snippets: List of evidence snippets to score against
        
    Returns:
        List of ClaimEvidenceScore objects, one per snippet
    """
    scores = []
    
    for snippet in snippets:
        support_score, contradiction_score, uncertainty_score = score_claim_evidence_pair(
            claim,
            snippet.text
        )
        
        score_obj = ClaimEvidenceScore(
            claim_id=claim.id,
            story_id=claim.story_id,
            chunk_id=snippet.chunk_id,
            support_score=support_score,
            contradiction_score=contradiction_score,
            uncertainty_score=uncertainty_score
        )
        scores.append(score_obj)
    
    return scores
