# Dockerfile for Novel NLP System
# Uses Python 3.11 on Linux to run real Pathway engine
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies (if needed for Pathway or other libs)
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better Docker layer caching
COPY requirements.txt .

# Install Python dependencies including real Pathway
RUN pip install --no-cache-dir -r requirements.txt

# Download spaCy model (required for NLP processing)
RUN python -m spacy download en_core_web_sm

# Copy the rest of the project into the container
COPY . .

# Create necessary directories for data and outputs
RUN mkdir -p data/raw data/processed data/metadata results experiments/logs

# Set environment variables for Python
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

# Default command: run inference pipeline
# Can be overridden at docker run time with other commands
CMD ["python", "-m", "src.run_inference"]
