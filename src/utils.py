"""
Utility functions for configuration loading, logging, and path management.
"""

import logging
import os
from pathlib import Path
from typing import Any, Dict, Literal
import yaml


def load_yaml_config(path: str) -> Dict[str, Any]:
    """
    Load a YAML configuration file.
    
    Args:
        path: Path to the YAML file
        
    Returns:
        Dictionary containing the configuration
    """
    with open(path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger with basic configuration.
    
    Args:
        name: Logger name (typically __name__)
        
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def setup_logging(log_dir: str = "experiments/logs", level: int = logging.INFO) -> None:
    """
    Set up logging configuration.
    
    Args:
        log_dir: Directory to store log files
        level: Logging level
    """
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "app.log")
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )


def ensure_dir(path: str) -> Path:
    """
    Ensure a directory exists, creating it if necessary.
    
    Args:
        path: Directory path
        
    Returns:
        Path object for the directory
    """
    dir_path = Path(path)
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


def get_project_root() -> Path:
    """
    Get the project root directory.
    Assumes this file sits inside src/ and goes one directory up.
    
    Returns:
        Path to project root
    """
    return Path(__file__).parent.parent


RunMode = Literal["dev", "submission"]

def get_run_mode(pathway_config: dict) -> RunMode:
    mode = pathway_config.get("mode", "dev")
    return "submission" if mode == "submission" else "dev"
