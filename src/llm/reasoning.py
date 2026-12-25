"""
LLM-based reasoning functions for claim evaluation.
"""

from dataclasses import dataclass
from typing import List
from src.claims.claim_schema import Claim, EvidenceSnippet
from src.nlp.rule_scoring import ClaimEvidenceScore
from src.llm.client import LLMClient
from src.llm.prompts import build_per_claim_prompt


@dataclass
class ClaimLLMResult:
    """
    Result of LLM reasoning about a single claim.
    """
    claim_id: str
    label: str  # "support" | "contradict" | "uncertain"
    rationale: str


def reason_about_claim(
    claim: Claim,
    snippets: List[EvidenceSnippet],
    scores: List[ClaimEvidenceScore],
    llm_client: LLMClient
) -> ClaimLLMResult:
    """
    Use LLM to reason about a single claim given evidence and heuristic scores.
    
    TODO: Enhance with:
    - More robust response parsing (handle various formats)
    - Retry logic for API failures
    - Error handling and fallback strategies
    - Confidence scores
    - Real LLM API integration
    
    Args:
        claim: The claim to evaluate
        snippets: Retrieved evidence passages
        scores: Heuristic scores for each (claim, snippet) pair
        llm_client: LLM client instance
        
    Returns:
        ClaimLLMResult with label and rationale
    """
    # Build prompt
    prompt = build_per_claim_prompt(claim, snippets, scores)
    
    # Generate LLM response
    # TODO: Add retry logic, error handling, timeout
    response = llm_client.generate(prompt)
    
    # Parse response
    label = "uncertain"  # default
    rationale = response  # fallback to entire response
    
    # Try to extract label
    response_lower = response.lower()
    if "label:" in response_lower:
        label_line = response.split("label:")[1].split("\n")[0].strip().lower()
        if "support" in label_line:
            label = "support"
        elif "contradict" in label_line:
            label = "contradict"
        elif "uncertain" in label_line:
            label = "uncertain"
    
    # Try to extract rationale
    if "rationale:" in response_lower:
        rationale_part = response.split("rationale:")[1].strip()
        # Take up to 200 chars, preserving sentences
        if len(rationale_part) <= 200:
            rationale = rationale_part
        else:
            # Try to cut at sentence boundary
            truncated = rationale_part[:200]
            last_period = truncated.rfind(".")
            if last_period > 100:  # Only cut at period if it's not too early
                rationale = truncated[:last_period + 1]
            else:
                rationale = truncated.rstrip() + "..."
    elif "\n" in response:
        # If no explicit rationale marker, take everything after first line
        lines = response.split("\n", 1)
        if len(lines) > 1:
            rationale = lines[1].strip()
            if len(rationale) > 200:
                rationale = rationale[:197] + "..."
    
    return ClaimLLMResult(
        claim_id=claim.id,
        label=label,
        rationale=rationale
    )
