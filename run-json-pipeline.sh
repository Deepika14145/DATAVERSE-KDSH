#!/bin/bash
# Convenience script to run the JSON+LLM pipeline
# Usage: ./run-json-pipeline.sh [model-name] [output-csv]

set -e  # Exit on any error

# Default values
MODEL_NAME="${1:-deepseek-chat}"
OUTPUT_CSV="${2:-results/results.csv}"
JSONL_PATH="data/raw/novel_backstories.jsonl"

echo "Running JSON+LLM Pipeline"
echo "========================="
echo "JSONL Dataset: $JSONL_PATH"
echo "Model: $MODEL_NAME"
echo "Output CSV: $OUTPUT_CSV"
echo

# Check if JSONL file exists
if [ ! -f "$JSONL_PATH" ]; then
    echo "Error: JSONL file not found: $JSONL_PATH"
    echo "Make sure the dataset exists or run data preparation scripts first."
    exit 1
fi

# Run the pipeline
echo "Starting pipeline execution..."
python -m src.pipeline.run_llm_pipeline \
    --jsonl-path "$JSONL_PATH" \
    --model-name "$MODEL_NAME" \
    --output-csv "$OUTPUT_CSV"

echo
echo "Pipeline completed successfully!"
echo "Results saved to: $OUTPUT_CSV"