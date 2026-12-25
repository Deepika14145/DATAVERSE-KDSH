@echo off
REM Convenience script to run the JSON+LLM pipeline on Windows
REM Usage: run-json-pipeline.bat [model-name] [output-csv]

setlocal enabledelayedexpansion

REM Default values
set "MODEL_NAME=%~1"
if "%MODEL_NAME%"=="" set "MODEL_NAME=deepseek-chat"

set "OUTPUT_CSV=%~2"
if "%OUTPUT_CSV%"=="" set "OUTPUT_CSV=results\results.csv"

set "JSONL_PATH=data\raw\novel_backstories.jsonl"

echo Running JSON+LLM Pipeline
echo =========================
echo JSONL Dataset: %JSONL_PATH%
echo Model: %MODEL_NAME%
echo Output CSV: %OUTPUT_CSV%
echo.

REM Check if JSONL file exists
if not exist "%JSONL_PATH%" (
    echo Error: JSONL file not found: %JSONL_PATH%
    echo Make sure the dataset exists or run data preparation scripts first.
    exit /b 1
)

REM Run the pipeline
echo Starting pipeline execution...
python -m src.pipeline.run_llm_pipeline --jsonl-path "%JSONL_PATH%" --model-name "%MODEL_NAME%" --output-csv "%OUTPUT_CSV%"

echo.
echo Pipeline completed successfully!
echo Results saved to: %OUTPUT_CSV%