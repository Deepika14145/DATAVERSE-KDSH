"""
LLM Pipeline Runner for Novel-Backstory Consistency Classification.

This script runs the complete evaluation pipeline using an LLM classifier
to analyze novel-backstory consistency and produces results in CSV format.

Usage:
    python -m src.pipeline.run_llm_pipeline [options]

Example:
    python -m src.pipeline.run_llm_pipeline \\
        --jsonl-path data/raw/novel_backstories.jsonl \\
        --output-csv results/results.csv \\
        --model-name gpt-4
"""

import argparse
import csv
from pathlib import Path
from typing import List, Dict, Any

from src.eval.evaluator import evaluate_dataset, print_metrics
from src.models.llm_classifier import LLMConsistencyClassifier


def write_results_csv(results: List[Dict[str, Any]], output_path: str) -> None:
    """
    Write evaluation results to a CSV file.

    Args:
        results: List of result dictionaries from evaluate_dataset()
        output_path: Path where to write the CSV file

    Creates CSV with columns: story_id,actual_label,predicted_label,loss,reason
    """
    output_file = Path(output_path)

    # Ensure output directory exists
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['story_id', 'actual_label', 'predicted_label', 'loss', 'reason']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        writer.writeheader()
        for result in results:
            writer.writerow(result)

    print(f"Results written to {output_path}")


def main():
    """Main pipeline execution function."""
    parser = argparse.ArgumentParser(
        description="Run LLM-based novel-backstory consistency evaluation pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m src.pipeline.run_llm_pipeline
  python -m src.pipeline.run_llm_pipeline --model-name gpt-4 --output-csv my_results.csv
        """
    )

    parser.add_argument(
        '--jsonl-path',
        type=str,
        default='data/raw/novel_backstories.jsonl',
        help='Path to the JSONL dataset file (default: data/raw/novel_backstories.jsonl)'
    )

    parser.add_argument(
        '--output-csv',
        type=str,
        default='results/results.csv',
        help='Path for output CSV file (default: results/results.csv)'
    )

    parser.add_argument(
        '--model-name',
        type=str,
        default='mock-llm',
        help='LLM model name for classifier (default: mock-llm)'
    )

    parser.add_argument(
        '--temperature',
        type=float,
        default=0.0,
        help='LLM temperature for generation (default: 0.0)'
    )

    args = parser.parse_args()

    # Validate input file exists
    jsonl_path = Path(args.jsonl_path)
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {jsonl_path}")

    print("LLM Consistency Classification Pipeline")
    print("=" * 50)
    print(f"Dataset: {args.jsonl_path}")
    print(f"Output: {args.output_csv}")
    print(f"Model: {args.model_name}")
    print(f"Temperature: {args.temperature}")
    print()

    # Initialize classifier
    print("Initializing LLM classifier...")
    classifier = LLMConsistencyClassifier(
        model_name=args.model_name,
        temperature=args.temperature
    )

    # Run evaluation
    print("Running evaluation...")
    results = evaluate_dataset(args.jsonl_path, classifier)

    # Write results to CSV
    print("Writing results to CSV...")
    write_results_csv(results, args.output_csv)

    # Print summary metrics
    print("\nEvaluation Summary:")
    print_metrics(results)


if __name__ == "__main__":
    main()
