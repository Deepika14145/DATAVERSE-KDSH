"""
Aggregation logic to combine per-claim results into story-level predictions.
"""

from dataclasses import dataclass
from typing import List, Literal


Label = Literal["support", "contradict", "uncertain"]


@dataclass
class ClaimSummary:
    """
    Summary of a single claim's evaluation for aggregation.
    """
    claim_id: str
    label: Label
    support_score: float
    contradiction_score: float
    rationale: str


@dataclass
class StoryDecision:
    """
    Final story-level decision about backstory consistency.
    """
    story_id: str
    prediction: int  # 1 = consistent, 0 = inconsistent
    rationale: str


def aggregate_story_decision(
    story_id: str,
    claim_summaries: List[ClaimSummary],
    min_supported_ratio: float,
) -> StoryDecision:
    """
    Aggregate per-claim results into a story-level prediction.
    
    Simple heuristic:
    - If any claim is contradicted, prediction = 0 (inconsistent)
    - Else if supported_ratio >= min_supported_ratio, prediction = 1 (consistent)
    - Else prediction = 0 (inconsistent)
    
    TODO: Enhance with:
    - Weighted aggregation based on claim importance
    - Consider uncertainty scores
    - More sophisticated rationale generation
    - Confidence scores
    
    Args:
        story_id: Identifier for the story
        claim_summaries: List of claim summaries to aggregate
        min_supported_ratio: Minimum ratio of claims that must be supported
        
    Returns:
        StoryDecision with prediction and rationale
    """
    if not claim_summaries:
        return StoryDecision(
            story_id=story_id,
            prediction=0,
            rationale="No claims to evaluate."
        )
    
    total_considered = len(claim_summaries)
    num_support = sum(1 for cs in claim_summaries if cs.label == "support")
    num_contradict = sum(1 for cs in claim_summaries if cs.label == "contradict")
    num_uncertain = sum(1 for cs in claim_summaries if cs.label == "uncertain")
    
    supported_ratio = num_support / max(1, total_considered)
    
    # Decision logic
    if num_contradict > 0:
        # Any contradiction makes the backstory inconsistent
        prediction = 0
        # Find first contradicting rationale for example
        contradicting_claim = next((cs for cs in claim_summaries if cs.label == "contradict"), None)
        example_rationale = contradicting_claim.rationale if contradicting_claim else "No rationale available"
        rationale = f"Supporting claims: {num_support}, contradicting claims: {num_contradict}, uncertain: {num_uncertain}. Example: {example_rationale}"
    elif supported_ratio >= min_supported_ratio:
        # Enough support makes it consistent
        prediction = 1
        # Find first supporting rationale for example
        supporting_claim = next((cs for cs in claim_summaries if cs.label == "support"), None)
        example_rationale = supporting_claim.rationale if supporting_claim else "No rationale available"
        rationale = f"Supporting claims: {num_support}, contradicting claims: {num_contradict}, uncertain: {num_uncertain}. Example: {example_rationale}"
    else:
        # Not enough support
        prediction = 0
        # Find first uncertain or supporting rationale for example
        example_claim = next((cs for cs in claim_summaries if cs.label in ("uncertain", "support")), None)
        example_rationale = example_claim.rationale if example_claim else "No rationale available"
        rationale = f"Supporting claims: {num_support}, contradicting claims: {num_contradict}, uncertain: {num_uncertain}. Insufficient support (ratio={supported_ratio:.2f} < {min_supported_ratio:.2f}). Example: {example_rationale}"
    
    # Clean up rationale: replace newlines with spaces and limit length
    rationale = rationale.replace('\n', ' ').replace('\r', ' ')
    if len(rationale) > 200:
        rationale = rationale[:197] + "..."
    
    return StoryDecision(
        story_id=story_id,
        prediction=prediction,
        rationale=rationale
    )
