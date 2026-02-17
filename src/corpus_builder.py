"""Corpus builder for creating word frequency dictionaries and bigram models."""

import re
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


def tokenize(text: str) -> List[str]:
    """
    Extract words from text using regex and convert to lowercase.

    Args:
        text: Input text to tokenize

    Returns:
        List of lowercase words
    """
    words = re.findall(r'[a-z]+', text.lower())
    return words


def build_frequency_dict(path: str) -> Dict[str, int]:
    """
    Build a word frequency dictionary from a text file.

    Args:
        path: Path to the text file

    Returns:
        Dictionary mapping words to their occurrence counts
    """
    file_path = Path(path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
    except UnicodeDecodeError:
        with open(file_path, 'r', encoding='latin-1') as f:
            text = f.read()

    words = tokenize(text)
    freq_dict = Counter(words)

    return dict(freq_dict)


def build_bigrams(path: str) -> Dict[str, Dict[str, int]]:
    """
    Build a bigram frequency dictionary from a text file.

    Args:
        path: Path to the text file

    Returns:
        Nested dictionary {word1: {word2: count}} for bigram P(word2|word1)
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
    except UnicodeDecodeError:
        with open(file_path, 'r', encoding='latin-1') as f:
            text = f.read()

    words = tokenize(text)
    bigrams: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for i in range(len(words) - 1):
        bigrams[words[i]][words[i + 1]] += 1

    # Convert to regular dicts for JSON serialization
    return {w1: dict(w2s) for w1, w2s in bigrams.items()}


def save_frequency_dict(freq_dict: Dict[str, int], path: str) -> None:
    """
    Save frequency dictionary to a JSON file.

    Args:
        freq_dict: Dictionary mapping words to counts
        path: Path where to save the JSON file
    """
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(freq_dict, f, indent=2)


def load_frequency_dict(path: str) -> Dict[str, int]:
    """
    Load frequency dictionary from a JSON file.

    Args:
        path: Path to the JSON file

    Returns:
        Dictionary mapping words to counts
    """
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_bigrams(bigrams: Dict[str, Dict[str, int]], path: str) -> None:
    """Save bigram dictionary to a JSON file."""
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(bigrams, f)


def load_bigrams(path: str) -> Dict[str, Dict[str, int]]:
    """Load bigram dictionary from a JSON file."""
    file_path = Path(path)
    if not file_path.exists():
        return {}
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)
