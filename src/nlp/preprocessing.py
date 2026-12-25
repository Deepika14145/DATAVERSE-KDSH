"""
Text preprocessing utilities: cleaning, sentence splitting, etc.
"""

import re
from typing import List, Optional

# Try to import spaCy
try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    spacy = None
    SPACY_AVAILABLE = False


def get_nlp() -> Optional["spacy.Language"]:
    """
    Return a cached spaCy nlp object if available and enabled, else None.
    
    TODO: Use config to check nlp_enabled and load the specified model.
    """
    if not SPACY_AVAILABLE:
        return None
    
    # TODO: Load model based on config (e.g., "en_core_web_sm")
    # For now, try to load a default model
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        # Model not downloaded
        return None


def split_into_sentences(text: str) -> List[str]:
    """
    Split text into sentences using spaCy if available; else fallback to simple splitting.
    
    Args:
        text: Input text
        
    Returns:
        List of sentences
    """
    nlp = get_nlp()
    if nlp is not None:
        doc = nlp(text)
        sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
        return sentences
    else:
        # Fallback to simple splitting
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        return sentences


def clean_text(text: str) -> str:
    """
    Clean and normalize text.
    
    Args:
        text: Raw text
        
    Returns:
        Cleaned text
    """
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    # Remove special characters that might interfere (keep basic punctuation)
    # TODO: Add more sophisticated cleaning if needed
    return text.strip()


def split_sentences(text: str) -> List[str]:
    """
    Split text into sentences.
    
    TODO: Replace with spaCy or NLTK sentence tokenizer for better accuracy.
    
    Args:
        text: Input text
        
    Returns:
        List of sentences
    """
    # Simple sentence splitting
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    return sentences


def split_paragraphs(text: str) -> List[str]:
    """
    Split text into paragraphs.
    
    Args:
        text: Input text
        
    Returns:
        List of paragraphs
    """
    paragraphs = text.split('\n\n')
    paragraphs = [p.strip() for p in paragraphs if p.strip()]
    return paragraphs


def normalize_whitespace(text: str) -> str:
    """
    Normalize whitespace in text.
    
    Args:
        text: Input text
        
    Returns:
        Text with normalized whitespace
    """
    return ' '.join(text.split())


def split_paragraphs(text: str) -> List[str]:
    """
    Split text into paragraphs.
    
    Args:
        text: Input text
        
    Returns:
        List of paragraphs
    """
    paragraphs = text.split('\n\n')
    paragraphs = [p.strip() for p in paragraphs if p.strip()]
    return paragraphs


def normalize_whitespace(text: str) -> str:
    """
    Normalize whitespace in text.
    
    Args:
        text: Input text
        
    Returns:
        Text with normalized whitespace
    """
    return ' '.join(text.split())
