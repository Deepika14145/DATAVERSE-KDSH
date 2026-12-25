"""
Main Pathway application entry point.
Builds the data processing pipeline using real Pathway tables.
"""

try:
    import pathway as pw
    # Check if we have the essential Pathway components
    PATHWAY_AVAILABLE = hasattr(pw, 'Schema') and hasattr(pw, 'Table') and hasattr(pw, 'io')
except ImportError:
    PATHWAY_AVAILABLE = False
    pw = None

from typing import Dict, Any, NamedTuple, Union, List
from src.data_ingestion import build_novels_table, build_backstories_table
from src.chunking import chunk_novels_table
from src.indexing import build_chunk_index


class AppOutput(NamedTuple):
    """Container for app output tables."""
    novels_table: Any
    backstories_table: Any
    chunks_table: Any
    chunk_index_table: Any


def build_app(jsonl_path: str, max_chars: int = 1000) -> AppOutput:
    """
    Build the Pathway application pipeline.

    Args:
        jsonl_path: Path to the JSONL dataset file
        max_chars: Maximum characters per chunk

    Returns:
        AppOutput containing references to output tables or lists
    """
    # Build input tables from JSONL file
    novels_table = build_novels_table(jsonl_path)
    backstories_table = build_backstories_table(jsonl_path)

    # Chunk novels
    chunks_table = chunk_novels_table(novels_table, max_chars=max_chars)

    # Build chunk index
    chunk_index_table = build_chunk_index(chunks_table)

    return AppOutput(
        novels_table=novels_table,
        backstories_table=backstories_table,
        chunks_table=chunks_table,
        chunk_index_table=chunk_index_table
    )


def main():
    """
    Main entry point for the Pathway app.
    Loads configs, builds app, and runs in batch mode.
    """
    from src.utils import load_yaml_config, get_logger, get_project_root
    
    logger = get_logger(__name__)
    project_root = get_project_root()
    
    logger.info("Starting Pathway app...")
    
    # Load configurations
    paths_config = load_yaml_config(str(project_root / "configs" / "paths.yaml"))
    pathway_config = load_yaml_config(str(project_root / "configs" / "pathway.yaml"))
    
    # Get JSONL path from config
    jsonl_path = paths_config.get("data", {}).get("jsonl_path", "data/raw/novel_backstories_corrected.jsonl")
    
    # Build app
    app_output = build_app(jsonl_path, pathway_config.get("max_chars", 1000))
    
    # Run in batch mode
    mode = pathway_config.get("mode", "batch")
    if mode == "batch":
        if PATHWAY_AVAILABLE:
            # For batch mode, we can use pw.run() or just build the graph
            # TODO: Determine correct Pathway API for batch execution
            logger.info("App built successfully (batch mode with Pathway)")
        else:
            logger.info("App built successfully (batch mode with fallback)")
        logger.info("Pathway app finished")
    else:
        # Streaming mode would use pw.run() here
        if PATHWAY_AVAILABLE:
            logger.info("App built successfully (streaming mode)")
            # pw.run() would be called here for streaming
        else:
            logger.info("App built successfully (streaming mode with fallback)")
        logger.info("Pathway app finished")


if __name__ == "__main__":
    main()
