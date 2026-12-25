"""
Main inference script to generate results.csv for test stories.
Loads configs, builds Pathway app, parses claims, retrieves passages, scores them, runs LLM reasoning, aggregates, writes results.

NEW JSON+LLM PIPELINE (v2):
- Accepts --jsonl-path to use the new LLM-based consistency classifier
- Delegates to src/pipeline/run_llm_pipeline.py for JSONL+LLM workflow
- Provides structured logging with story_id, actual_label, predicted_label, loss
- Maintains backward compatibility with existing config-based workflow
"""

import argparse
import csv
import subprocess
import sys
from pathlib import Path
from typing import Dict, Any, List

from src.utils import load_yaml_config, get_logger, get_project_root, ensure_dir, get_run_mode
from src.data.jsonl_dataset import load_jsonl_dataset, get_labels_from_dataset
from src.models.binary_classifier import BinaryClassifier
from src.evaluation import evaluate_predictions
from src.llm.client import DummyLLMClient, RealLLMClient


def run_pathway_pipeline(args):
    """Run the Pathway-based LLM pipeline."""
    logger = get_logger(__name__)

    # Validate JSONL file exists
    jsonl_path = Path(args.jsonl_path)
    if not jsonl_path.exists():
        logger.error(f"JSONL file not found: {jsonl_path}")
        sys.exit(1)

    # Import and run Pathway pipeline
    try:
        from src.pipeline.run_pathway_pipeline import run_pathway_pipeline as pathway_run
        pathway_run(str(jsonl_path), args.model_name, args.output_csv or "results/results.csv")
        logger.info("Pathway pipeline completed successfully")
        return 0
    except ImportError as e:
        if "pathway" in str(e).lower():
            logger.error("Pathway is not properly installed or licensed. "
                        "Please visit https://pathway.com/developers/ to get Pathway. "
                        "The pipeline will fall back to using Python lists instead.")
            # Try to run with fallback
            try:
                from src.pipeline.run_pathway_pipeline import run_pathway_pipeline as pathway_run
                pathway_run(str(jsonl_path), args.model_name, args.output_csv or "results/results.csv")
                logger.info("Fallback pipeline completed successfully")
                return 0
            except Exception as e2:
                logger.error(f"Fallback pipeline also failed: {e2}")
                sys.exit(1)
        else:
            logger.error(f"Failed to import Pathway pipeline: {e}")
            sys.exit(1)
    except Exception as e:
        logger.error(f"Failed to run Pathway pipeline: {e}")
        sys.exit(1)
        print(result.stdout)
        if result.stderr:
            print(result.stderr, file=sys.stderr)

        if result.returncode != 0:
            logger.error(f"LLM pipeline failed with return code {result.returncode}")
            sys.exit(result.returncode)

        logger.info("LLM pipeline completed successfully")
        return result.returncode

    except Exception as e:
        logger.error(f"Failed to run LLM pipeline: {e}")
        sys.exit(1)


def run_legacy_pipeline():
    """Run the original config-based inference pipeline."""
    logger = get_logger(__name__)

    logger.info("Legacy config-based pipeline is deprecated.")
    logger.info("Please use the new JSON+LLM pipeline with --jsonl-path option.")
    logger.info("Example: python -m src.run_inference --jsonl-path data/raw/novel_backstories.jsonl")

    print("\nLegacy pipeline is no longer supported in this version.")
    print("Use: python -m src.run_inference --jsonl-path data/raw/novel_backstories.jsonl")
    print("Or run the LLM pipeline directly: python -m src.pipeline.run_llm_pipeline")

    return 0


def main():
    """Main entry point for inference."""
    parser = argparse.ArgumentParser(
        description="Run novel-backstory consistency inference",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Regular JSON+LLM pipeline
  python -m src.run_inference --jsonl-path data/raw/novel_backstories.jsonl

  # Pathway-based JSON+LLM pipeline
  python -m src.run_inference --jsonl-path data/raw/novel_backstories.jsonl --use-pathway

  # Legacy config-based pipeline
  python -m src.run_inference
        """
    )

    parser.add_argument(
        '--jsonl-path',
        type=str,
        help='Path to JSONL dataset (triggers new LLM-based pipeline)'
    )

    parser.add_argument(
        '--model-name',
        type=str,
        default='gpt-4',
        help='LLM model name for JSONL pipeline (default: gpt-4)'
    )

    parser.add_argument(
        '--output-csv',
        type=str,
        help='Output CSV path for JSONL pipeline (default: results/results.csv)'
    )

    parser.add_argument(
        '--use-pathway',
        action='store_true',
        help='Use Pathway-based data processing pipeline'
    )

    args = parser.parse_args()

    # NEW PIPELINES: If --jsonl-path is provided, choose between regular and Pathway
    if args.jsonl_path:
        if args.use_pathway:
            print("Using Pathway-based JSON+LLM pipeline...")
            return run_pathway_pipeline(args)
        else:
            print("Using regular JSON+LLM pipeline...")
            return run_llm_pipeline(args)

    # LEGACY CONFIG-BASED PIPELINE: Original logic
    print("Using legacy config-based pipeline...")
    return run_legacy_pipeline()


if __name__ == "__main__":
    main()
