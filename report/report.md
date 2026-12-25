# Novel Consistency Classification System: Track A Submission

**Team Name:** TEAMNAME  
**Track:** A - Novel Character Backstory Consistency Classification  
**Date:** January 11, 2026  
**Institution/Organization:** [Placeholder]  

---

## 1. Introduction & Problem Definition

### 1.1 Problem Statement
The Kharagpur Data Science Hackathon 2026 Track A challenges participants to develop a system that classifies whether character backstories are consistent with their corresponding novels. Given a character's backstory and the full novel text, the system must determine if the backstory aligns with the novel's events and character portrayal.

### 1.2 Challenge Characteristics
- **Long Context Handling:** Novels can be lengthy (thousands of words), requiring efficient retrieval over extended text.
- **Reasoning Complexity:** Consistency requires understanding narrative coherence, temporal relationships, and character development.
- **Hybrid Approach:** Combines classical NLP heuristics with modern LLM reasoning for robust classification.

### 1.2 Our Approach Overview
We implement a hybrid pipeline using Pathway for data processing, rule-based NLP scoring, and configurable LLM reasoning, culminating in story-level predictions.

---

## 2. System Overview

### 2.1 Pipeline Architecture
The system follows a modular pipeline:

1. **Data Ingestion:** Load novels and backstories using Pathway connectors.
2. **Text Chunking:** Split novels into manageable passages for retrieval.
3. **Claim Extraction:** Parse backstories into structured claims with polarity and tense.
4. **Retrieval:** Find relevant novel snippets for each claim.
5. **Scoring:** Apply heuristic rules for support/contradiction detection.
6. **LLM Reasoning:** Use language models for nuanced claim-evidence evaluation.
7. **Aggregation:** Combine claim-level decisions into story-level predictions.
8. **Evaluation:** Optional metrics against ground truth.

### 2.2 Key Components
- **Pathway Framework:** Handles dataflow for ingestion, chunking, and indexing.
- **NLP Layer:** spaCy-based preprocessing with fallbacks.
- **LLM Integration:** Configurable clients (dummy for dev, real APIs for production).
- **Scoring Engine:** Rule-based heuristics for initial consistency signals.
- **Aggregation Logic:** Majority voting with configurable thresholds.

### 2.3 Run Modes
- **Dev Mode:** Subset processing, detailed logging, evaluation.
- **Submission Mode:** Full dataset, minimal output, clean packaging.

---

## 3. Handling Long Context & Retrieval

### 3.1 Text Chunking Strategy
Novels are split into fixed-size character windows (default 1000 chars) using Pathway operations. This balances context preservation with retrieval efficiency.

- **Implementation:** `src/chunking.py` handles splitting and table creation.
- **Rationale:** Allows retrieval of relevant passages without loading entire novels into memory.

### 3.2 Retrieval Mechanism
For each claim, retrieve top-k relevant chunks using TF-IDF similarity (placeholder; TODO: integrate embeddings).

- **Implementation:** `src/retrieval.py` performs passage selection.
- **Efficiency:** Pathway enables scalable indexing and querying.

### 3.3 Challenges Addressed
- **Scalability:** Pathway's lazy evaluation handles large datasets.
- **Relevance:** Chunking ensures retrieved text contains pertinent context.

TODO: Include retrieval precision/recall metrics from evaluation runs.

---

## 4. Reasoning & Classification

### 4.1 Claim Extraction
Backstories are parsed into claims with structured attributes:
- **Polarity:** Positive/negative sentiment detection.
- **Tense:** Past/present aspect inference.
- **Text:** Core claim content.

- **Implementation:** `src/claims/backstory_parser.py` uses regex and heuristics.

### 4.2 Heuristic Scoring
Rule-based evaluation of claim-evidence pairs:
- **Support Score:** Token overlap fraction.
- **Contradiction Score:** Polarity mismatch + negation detection.
- **Uncertainty Score:** Complement of max support/contradiction.

- **Implementation:** `src/nlp/rule_scoring.py` applies lightweight NLP rules.

### 4.3 LLM Reasoning
Configurable LLM provides nuanced evaluation:
- **Prompt Engineering:** Structured prompts including claim details and heuristic scores.
- **Label Generation:** Support/contradict/uncertain classifications.
- **Implementation:** `src/llm/` with client abstraction.

### 4.4 Aggregation
Claim-level decisions aggregated to story level:
- **Threshold:** Minimum supported claims ratio.
- **Logic:** Majority voting with configurable weights.

- **Implementation:** `src/aggregation.py`.

TODO: Detail aggregation performance and threshold tuning.

---

## 5. Implementation Details

### 5.1 Pathway Integration
- **Dataflow:** `src/app_main.py` builds the processing graph.
- **Tables:** Real Pathway tables for ingestion, chunking, indexing.
- **Materialization:** Temporary helpers for dev-mode iteration (TODO: pure streaming).

### 5.2 Configuration Management
- **YAML Files:** `configs/` for paths, models, evaluation.
- **Run Modes:** Controlled via `configs/pathway.yaml` mode key.

### 5.3 Code Structure
- **Modular Design:** Separate concerns in `src/` submodules.
- **Error Handling:** Graceful fallbacks (e.g., spaCy optional).
- **Packaging:** `tools/create_submission.py` automates ZIP creation.

### 5.4 Dependencies
- **Core:** Pathway, PyYAML, pandas.
- **NLP:** spaCy (optional), transformers.
- **LLM:** OpenAI/Anthropic APIs.

TODO: Hardware requirements and runtime benchmarks.

---

## 6. Evaluation & Error Analysis

### 6.1 Metrics
- **Accuracy:** Fraction of correct story-level predictions.
- **Precision/Recall:** For consistent/inconsistent classes.
- **F1-Score:** Balanced measure.

- **Implementation:** `src/evaluation.py` computes metrics against `data/metadata/labels.csv`.

### 6.2 Results
TODO: Insert evaluation results table (accuracy, TP/TN/FP/FN).

### 6.3 Error Analysis
- **Common Failures:** TODO: Analyze misclassifications (e.g., subtle contradictions missed by heuristics).
- **LLM Variability:** TODO: Compare dummy vs. real LLM performance.

TODO: Include confusion matrix and error examples.

---

## 7. Limitations & Future Work

### 7.1 Current Limitations
- **Heuristic Reliance:** Rule-based scoring may miss complex inferences.
- **Chunking Granularity:** Fixed-size windows could split semantic units.
- **LLM Dependency:** Requires API access for production reasoning.
- **Evaluation Scope:** Limited to provided ground truth.

### 7.2 Future Improvements
- **Advanced Retrieval:** Embeddings-based similarity (e.g., Sentence Transformers).
- **Enhanced NLP:** Coreference resolution, event extraction.
- **Streaming Optimization:** Pure Pathway dataflows without materialization.
- **Multi-Modal:** Incorporate images or structured data if available.

---

## 8. Reproducibility Notes

### 8.1 Setup Instructions
1. Install dependencies: `pip install -r requirements.txt`
2. Install Pathway: `pip install pathway`
3. Run in dev mode: `python -m src.run_inference`
4. Create submission: `python -m tools.create_submission`

### 8.2 Hardware Requirements
- **CPU:** Multi-core recommended for Pathway processing.
- **RAM:** 8GB+ for large novels.
- **GPU:** Optional for embedding models.

### 8.3 Runtime Estimates
- **Dev Mode (2 stories):** ~10-30 seconds.
- **Submission Mode (full dataset):** TODO: Estimate based on dataset size.

### 8.4 Data Format
- Novels: `data/raw/novels/<story_id>.txt`
- Backstories: `data/raw/backstories/<story_id>_backstory.txt`
- Output: `results/results.csv`

All code is open-source and available in the submission ZIP.

---

**End of Report**