# Novel Consistency Classification System

**Track A - Kharagpur Data Science Hackathon 2026**

A hybrid NLP + LLM pipeline for classifying whether character backstories are consistent with their novels.

## Quickstart

1. Create a virtual environment:
```bash
python -m venv venv
```

2. Activate the virtual environment:
   - On Windows: `venv\Scripts\activate`
   - On Linux/Mac: `source venv/bin/activate`

3. Install dependencies:
```bash
pip install -r requirements.txt
```

### Install Pathway

The pipeline uses the real Pathway library for data processing. To install Pathway:

```bash
pip install pathway
```

**Important notes:**
- Pathway requires specific OS/Python combinations (Linux/Python 3.8-3.11 recommended).
- If you encounter installation issues on Windows or unsupported Python versions, follow the [official Pathway installation guide](https://pathway.com/developers/getting-started/).
- Once installed correctly, the pipeline will no longer show "This is not the real Pathway package" warnings.

4. Run the dummy pipeline to verify setup:
```bash
python -m src.run_inference
```

This will load configurations, initialize a Pathway app, read sample data from `data/raw`, and create an empty `results/results.csv` file.

## Overview

This system combines:
- **Pathway Framework**: For data ingestion, chunking, vector indexing, and retrieval
- **Classical NLP**: NER, coreference resolution, event extraction, rule-based scoring
- **LLM Reasoning**: Per-claim and global consistency evaluation
- **Hybrid Aggregation**: Combines NLP scores and LLM outputs for final predictions

## Project Structure

```
novelnlp/
├── configs/              # Configuration files (YAML)
├── src/                  # Source code
│   ├── app_main.py      # Pathway app entrypoint
│   ├── data_ingestion.py # Data loading with Pathway
│   ├── chunking.py      # Text chunking
│   ├── indexing.py      # Vector indexing
│   ├── retrieval.py     # Passage retrieval
│   ├── aggregation.py   # Score aggregation
│   ├── run_inference.py # Main inference script
│   ├── nlp/             # Classical NLP modules
│   ├── llm/             # LLM integration
│   └── claims/          # Claim parsing and schema
├── data/                # Data directories
├── results/             # Output results.csv
└── experiments/         # Logs and notebooks
```

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Download NLP models (if using spaCy):
```bash
python -m spacy download en_core_web_sm
```

3. Configure models and paths in `configs/*.yaml`

## Running with Docker

To run the pipeline with the real Pathway engine on Linux (recommended for Windows users):

### Prerequisites
- Docker Desktop installed on Windows

### Build the Docker Image
```bash
docker build -t novelnlp .
```

### Run Development Inference
```bash
docker run --rm -v %cd%:/app -w /app novelnlp python -m src.run_inference
```

### Create Submission ZIP
```bash
docker run --rm -v %cd%:/app -w /app novelnlp python -m tools.create_submission
```

**Notes:**
- The `-v %cd%:/app` flag mounts your current project directory into the container, so code edits on the host are immediately visible inside the container.
- Pathway will run inside the Linux container, so the "This is not the real Pathway package" warning should disappear.
- The container uses Python 3.11 with the real Pathway library installed.

### Using Docker Compose (Alternative)
You can also use the provided `docker-compose.yaml`:

```bash
# Run dev pipeline
docker compose run --rm novelnlp python -m src.run_inference

# Create submission ZIP
docker compose run --rm novelnlp python -m tools.create_submission
```

## Usage

### Running Inference

To generate `results.csv` for test stories:

```bash
python src/run_inference.py
```

The script will:
1. Load configuration from `configs/`
2. Read novels and backstories from `data/raw/`
3. Process each story through the pipeline
4. Write results to `results/results.csv`

### Run Modes

The pipeline supports two run modes controlled by the `mode` key in `configs/pathway.yaml`:

- **"dev"** (default):
  - Respects `max_stories` and `max_claims_per_story` limits from `configs/paths.yaml` for faster iteration.
  - Logs detailed information for each claim, snippet, score, and LLM reasoning.
  - Runs optional evaluation against `data/metadata/labels.csv` if present.

- **"submission"**:
  - Processes all available stories under `data/raw/*` (ignores `max_stories`).
  - Processes all claims per story (ignores `max_claims_per_story` unless explicitly set > 0).
  - Logs only high-level information (story counts, timing, output path).
  - Skips evaluation entirely for clean submission output.

To switch modes, edit `configs/pathway.yaml`:
```yaml
mode: "submission"  # or "dev"
```

### Configuration

Edit configuration files in `configs/`:

- **paths.yaml**: Data directories and output paths
- **pathway.yaml**: Pathway framework settings (batch/streaming, chunking, indexing)
- **models.yaml**: LLM and NLP model configuration
- **eval.yaml**: Aggregation thresholds and retrieval parameters

### Expected Input Format

The system expects data in the following directory structure:

```
data/raw/
├── novels/
│   ├── <story_id>.txt          # Full novel text (e.g., 001.txt, 002.txt)
└── backstories/
    ├── <story_id>_backstory.txt # Backstory text (e.g., 001_backstory.txt, 002_backstory.txt)
```

- **Novels**: Plain text files containing the full novel content
- **Backstories**: Plain text files containing character backstory text
- **Naming Convention**: Files are matched by `<story_id>` (e.g., story "001" has `001.txt` and `001_backstory.txt`)

### Configuration for Development

For faster debugging during development, set limits in `configs/paths.yaml`:
- `max_stories: 2` - Process only first N stories
- `max_claims_per_story: 3` - Process only first M claims per story

### Output Format

`results/results.csv` contains:
- `story_id`: Story identifier
- `prediction`: 1 (consistent) or 0 (inconsistent)
- `rationale`: Brief explanation (optional, max 200 chars)

### Creating a Submission ZIP

To create a submission package for the hackathon:

```bash
python -m tools.create_submission
```

This script will:
- Switch the pipeline to submission mode (process all stories, minimal logging).
- Run inference on all available data.
- Verify that `results/results.csv` was generated successfully.
- Create `TEAMNAMEKDSH2026.zip` containing:
  - `src/` (source code)
  - `configs/` (configuration files)
  - `requirements.txt`
  - `README.md`
  - `report/` (if present)
  - `results/results.csv` (submission results)
- Restore the original mode for continued development.

The ZIP file is ready for upload to the hackathon platform.

### Evaluation (optional)

If a ground-truth labels file exists at `data/metadata/labels.csv`, the pipeline will automatically compute and log evaluation metrics after generating predictions.

**Expected labels.csv format:**
```
story_id,label
001,1
002,0
```

- `story_id`: Matches the story IDs from your data files
- `label`: 0 (inconsistent) or 1 (consistent)

When running `python -m src.run_inference`, if labels.csv is present, you'll see additional log output like:
```
Evaluated on 2 stories: accuracy=0.500
TP=1, TN=0, FP=0, FN=1
```

Evaluation only considers stories present in both predictions and ground truth. If labels.csv is missing, evaluation is skipped and the pipeline runs normally.

## Architecture

### Pipeline Flow

1. **Ingestion**: Load novels and backstories using Pathway connectors
2. **Chunking**: Split novels into passages for indexing
3. **Indexing**: Build vector/hybrid index of novel passages
4. **Claim Parsing**: Extract atomic claims from backstories
5. **Retrieval**: Find relevant passages for each claim
6. **NLP Scoring**: Compute rule-based support/contradiction scores
7. **LLM Reasoning**: Evaluate claims and global consistency
8. **Aggregation**: Combine scores into final prediction

### Pathway Integration

Pathway is used for:
- Data ingestion from files
- Chunking and indexing operations
- Vector similarity search for retrieval
- Orchestration of the pipeline

The system supports both batch and streaming modes (configured in `pathway.yaml`).

## Development

### TODO Items

The codebase contains TODO comments marking areas for implementation:
- Actual embedding model integration
- Real NER and coreference models
- Pathway vector search implementation
- LLM API integration
- Event extraction models
- Improved claim parsing

### Testing

Run evaluation on labeled data:
```python
from src.evaluation import evaluate_predictions
metrics = evaluate_predictions("results/results.csv", "data/metadata/ground_truth.csv")
```

## Requirements

- Python 3.8+
- Pathway framework
- NLP libraries (spaCy, transformers)
- LLM client (OpenAI, Ollama, etc.)
- See `requirements.txt` for full list

## License

[Add license information]

## Team

[Add team information]
