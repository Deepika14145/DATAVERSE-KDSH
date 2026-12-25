"""
Retrieval functions for finding relevant passages given claims.
"""

from typing import List, Dict, Any

from src.claims.claim_schema import Claim, EvidenceSnippet


def retrieve_passages_for_claim(
    claim: Claim,
    chunk_index: Any,
    top_k: int = 3,
) -> List[EvidenceSnippet]:
    """
    DEV version: retrieve top-k relevant passages for a claim from a list-of-dicts index.

    - Filters chunks by story_id.
    - Scores by simple token overlap between claim text and chunk text.
    - Returns EvidenceSnippet objects sorted by score.
    """
    evidence_snippets: List[EvidenceSnippet] = []

    # chunk_index is expected to be a list of dicts from build_chunk_index
    if not isinstance(chunk_index, list):
        return evidence_snippets

    # Filter chunks by story_id
    matching_chunks: List[Dict[str, Any]] = [
        chunk for chunk in chunk_index if chunk.get("story_id") == claim.story_id
    ]
    if not matching_chunks:
        return evidence_snippets

    # Simple heuristic: rank by token overlap with claim, then by text length
    claim_tokens = set(claim.text.lower().split())
    claim_tokens = {t for t in claim_tokens if t}

    chunk_scores = []
    for chunk in matching_chunks:
        chunk_text = chunk.get("text", "") or ""
        chunk_tokens = set(chunk_text.lower().split())
        chunk_tokens = {t for t in chunk_tokens if t}

        if claim_tokens:
            overlap = len(claim_tokens & chunk_tokens) / len(claim_tokens)
        else:
            overlap = 0.0

        text_length_score = min(1.0, len(chunk_text) / 1000.0)
        combined_score = (overlap * 0.7) + (text_length_score * 0.3)

        chunk_scores.append((chunk, combined_score))

    # Sort by combined score descending
    chunk_scores.sort(key=lambda x: x[1], reverse=True)

    # Take top_k chunks
    selected_chunks = [chunk for chunk, _ in chunk_scores[:top_k]]

    # Create EvidenceSnippet objects
    for i, chunk in enumerate(selected_chunks):
        score = max(0.0, 1.0 - i * 0.1)

        evidence_snippets.append(
            EvidenceSnippet(
                story_id=chunk.get("story_id", ""),
                chunk_id=chunk.get("chunk_id", 0),
                text=chunk.get("text", ""),
                score=score,
            )
        )

    return evidence_snippets


def retrieve_for_claims(
    claims: List[Claim],
    chunk_index: Any,
    top_k: int = 3,
) -> Dict[str, List[EvidenceSnippet]]:
    """
    Retrieve passages for multiple claims in batch.

    Args:
        claims: List of claims.
        chunk_index: List-of-dicts chunk index.
        top_k: Number of passages per claim.

    Returns:
        Dict mapping claim.id -> list of EvidenceSnippet.
    """
    results: Dict[str, List[EvidenceSnippet]] = {}

    for claim in claims:
        snippets = retrieve_passages_for_claim(claim, chunk_index, top_k)
        results[claim.id] = snippets

    return results
