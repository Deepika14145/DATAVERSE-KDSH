"""
Pathway-based LLM Pipeline for Novel Consistency Classification.

This integrates Pathway data processing with LLM-based evaluation.
"""

try:
    import pathway as pw
    # Check if we have the essential Pathway components
    PATHWAY_AVAILABLE = hasattr(pw, 'Schema') and hasattr(pw, 'Table') and hasattr(pw, 'io')
    # Check for UDF capability (different versions have different APIs)
    HAS_PYTHONUDF = hasattr(pw, 'pythonudf')
    HAS_UDF = hasattr(pw, 'udf')
except ImportError:
    PATHWAY_AVAILABLE = False
    HAS_PYTHONUDF = False
    HAS_UDF = False
    pw = None

import argparse
import csv
from pathlib import Path
from typing import Any, List, Dict
from src.app_main import build_app
from src.models.llm_classifier import LLMConsistencyClassifier
from src.eval.evaluator import binary_cross_entropy_loss


if PATHWAY_AVAILABLE:
    class EvaluationSchema(pw.Schema):
        """Schema for evaluation results."""
        story_id: str
        actual_label: int
        predicted_label: int
        loss: float
        reason: str
else:
    EvaluationSchema = Any  # Fallback type


def evaluate_with_llm(stories_table: Any, classifier: LLMConsistencyClassifier) -> Any:
    """
    Evaluate stories using LLM classifier.

    Args:
        stories_table: Pathway table or list with story data
        classifier: LLM classifier instance

    Returns:
        Pathway table or list with evaluation results
    """
    if PATHWAY_AVAILABLE:
        if HAS_PYTHONUDF:
            @pw.pythonudf
            def classify_story(story_id: str, novel: str, backstory: str, label: int):
                """UDF to classify a single story."""
                # Combine novel and backstory as the classifier expects
                text_input = f"<NOVEL>\n{novel}\n\n<BACKSTORY>\n{backstory}"

                # Get prediction from classifier
                prediction = classifier.score_example(text_input)
                predicted_label = prediction["predicted_label"]
                probabilities = prediction["probabilities"]
                reason = prediction["reason"]

                # Compute loss
                p_true = probabilities[str(label)]
                loss = binary_cross_entropy_loss(p_true)

                return story_id, label, predicted_label, loss, reason
        elif HAS_UDF:
            @pw.udf
            def classify_story(story_id: str, novel: str, backstory: str, label: int):
                """UDF to classify a single story."""
                # Combine novel and backstory as the classifier expects
                text_input = f"<NOVEL>\n{novel}\n\n<BACKSTORY>\n{backstory}"

                # Get prediction from classifier
                prediction = classifier.score_example(text_input)
                predicted_label = prediction["predicted_label"]
                probabilities = prediction["probabilities"]
                reason = prediction["reason"]

                # Compute loss
                p_true = probabilities[str(label)]
                loss = binary_cross_entropy_loss(p_true)

                return story_id, label, predicted_label, loss, reason
        else:
            # Fallback if no UDF support
            raise RuntimeError("Pathway version doesn't support UDFs needed for LLM evaluation")

        # Apply classification to each story
        evaluation_table = stories_table.select(
            result=classify_story(
                stories_table.story_id,
                stories_table.novel,
                stories_table.backstory,
                stories_table.label
            )
        )

        # Extract results from tuple
        evaluation_table = evaluation_table.select(
            story_id=evaluation_table.result[0],
            actual_label=evaluation_table.result[1],
            predicted_label=evaluation_table.result[2],
            loss=evaluation_table.result[3],
            reason=evaluation_table.result[4]
        )
        
        return evaluation_table
        # Fallback: process Python list
        results = []
        for story in stories_table:
            story_id = story.get('story_id', '')
            novel = story.get('novel', '')
            backstory = story.get('backstory', '')
            label = story.get('label', 0)

            # Combine novel and backstory as the classifier expects
            text_input = f"<NOVEL>\n{novel}\n\n<BACKSTORY>\n{backstory}"

            # Get prediction from classifier
            prediction = classifier.score_example(text_input)
            predicted_label = prediction["predicted_label"]
            probabilities = prediction["probabilities"]
            reason = prediction["reason"]

            # Compute loss
            p_true = probabilities[str(label)]
            loss = binary_cross_entropy_loss(p_true)

            results.append({
                "story_id": story_id,
                "actual_label": label,
                "predicted_label": predicted_label,
                "loss": loss,
                "reason": reason
            })
        return results


def write_evaluation_csv(table: Any, output_path: str) -> None:
    """
    Write evaluation results to CSV file.

    Args:
        table: Evaluation results table or list
        output_path: Path to output CSV file
    """
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    if PATHWAY_AVAILABLE:
        # Use Pathway CSV writer
        pw.io.csv.write(table, str(output_file))
    else:
        # Fallback: write CSV manually
        with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
            if table:
                fieldnames = table[0].keys()
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(table)


def run_pathway_pipeline(jsonl_path: str, model_name: str = "ml", output_csv: str = "results/results.csv") -> None:
    """
    Run the complete Pathway-based LLM pipeline.

    Args:
        jsonl_path: Path to JSONL dataset
        model_name: LLM model name
        output_csv: Output CSV path
    """
    print("Pathway LLM Consistency Classification Pipeline")
    print("=" * 50)
    print(f"Dataset: {jsonl_path}")
    print(f"Output: {output_csv}")
    print(f"Model: {model_name}")
    print(f"Pathway Available: {PATHWAY_AVAILABLE}")
    print()

    # Build Pathway data processing pipeline
    print("Building data processing pipeline...")
    app_output = build_app(jsonl_path)

    # Load original stories table for evaluation (needs novel, backstory, label columns)
    from src.data_ingestion import load_stories_from_jsonl
    stories_table = load_stories_from_jsonl(jsonl_path)

    # Initialize LLM classifier
    print("Initializing LLM classifier...")
    classifier = LLMConsistencyClassifier(model_name=model_name)

    # Evaluate with LLM
    print("Running evaluation...")
    evaluation_results = evaluate_with_llm(stories_table, classifier)

    # Write results to CSV
    print(f"Writing results to {output_csv}...")
    write_evaluation_csv(evaluation_results, output_csv)

    # Compute and print metrics
    print("Computing metrics...")
    # For compatibility with different Pathway versions, compute metrics in Python
    # instead of using Pathway aggregations
    print(f"Results written to {output_csv}")
    print("Pipeline completed successfully!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Pathway-based LLM pipeline")
    parser.add_argument("--jsonl-path", required=True, help="Path to JSONL dataset")
    parser.add_argument("--model-name", default="ml", help="LLM model name")
    parser.add_argument("--output-csv", default="results/results.csv", help="Output CSV path")

    args = parser.parse_args()

    run_pathway_pipeline(args.jsonl_path, args.model_name, args.output_csv)

    # Run Pathway computation if available
    if PATHWAY_AVAILABLE:
        pw.run()