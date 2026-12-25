"""
Prompt templates for LLM reasoning tasks.
"""

from typing import List
from src.claims.claim_schema import Claim, EvidenceSnippet
from src.nlp.rule_scoring import ClaimEvidenceScore


def build_per_claim_prompt(
    claim: Claim,
    snippets: List[EvidenceSnippet],
    scores: List[ClaimEvidenceScore]
) -> str:
    """
    Build a prompt for evaluating a single claim against evidence.
    
    TODO: Refine prompt based on:
    - Better formatting
    - Few-shot examples
    - Chain-of-thought reasoning
    - Domain-specific instructions
    
    Args:
        claim: The claim to evaluate
        snippets: Retrieved evidence passages
        scores: Heuristic scores for each (claim, snippet) pair
        
    Returns:
        Formatted prompt string
    """
    # Build evidence section with scores
    evidence_parts = []
    for i, (snippet, score) in enumerate(zip(snippets, scores)):
        snippet_text_truncated = snippet.text[:300]  # Truncate long snippets
        evidence_parts.append(
            f"[Evidence {i+1} - chunk_id={snippet.chunk_id}]:\n"
            f"{snippet_text_truncated}\n"
            f"Heuristic scores: support={score.support_score:.3f}, "
            f"contradiction={score.contradiction_score:.3f}, "
            f"uncertainty={score.uncertainty_score:.3f}"
        )
    
    evidence_text = "\n\n".join(evidence_parts)
    
    prompt = f"""You are evaluating whether a claim from a character's backstory is consistent with evidence from a novel.

TASK:
Decide if the backstory claim is SUPPORTED, CONTRADICTED, or UNCERTAIN given the novel evidence.

CLAIM:
{claim.text}
Polarity: {claim.polarity or 'unknown'}
Tense: {claim.tense or 'unknown'}

EVIDENCE FROM NOVEL:
{evidence_text}

INSTRUCTIONS:
- SUPPORT: The evidence clearly supports or confirms the claim.
- CONTRADICT: The evidence explicitly contradicts or refutes the claim (e.g., negative claims that conflict with positive evidence, or vice versa).
- UNCERTAIN: The evidence is ambiguous, insufficient, or neither clearly supports nor contradicts.

Respond in the following format:
label: support|contradict|uncertain
rationale: <Brief explanation in 1-2 sentences>
"""
    return prompt
