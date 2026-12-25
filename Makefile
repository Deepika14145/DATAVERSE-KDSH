# Makefile for NovelNLP project

.PHONY: help run-json-pipeline test clean

# Default target
help:
	@echo "Available targets:"
	@echo "  run-json-pipeline  Run the JSON+LLM pipeline with default settings"
	@echo "  test               Run all tests"
	@echo "  clean              Clean up generated files"
	@echo "  help               Show this help message"

# Run the JSON+LLM pipeline
run-json-pipeline:
	@echo "Running JSON+LLM Pipeline..."
	python -m src.pipeline.run_llm_pipeline \
		--jsonl-path data/raw/novel_backstories.jsonl \
		--output-csv results/results.csv \
		--model-name gpt-4

# Run tests
test:
	@echo "Running tests..."
	python -m tests.test_json_pipeline

# Clean up generated files
clean:
	@echo "Cleaning up..."
	rm -f results/*.csv
	rm -f experiments/logs/*.log
	find . -name "*.pyc" -delete
	find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true