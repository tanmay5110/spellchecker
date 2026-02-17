"""Unit tests for corpus_builder module."""

import pytest
import tempfile
import json
from pathlib import Path
from src.corpus_builder import (
    tokenize,
    build_frequency_dict,
    save_frequency_dict,
    load_frequency_dict,
    build_bigrams,
    save_bigrams,
    load_bigrams,
)


def test_tokenize():
    """Test tokenize function with various inputs."""
    # Basic test case from requirements
    result = tokenize("Hello, World!")
    assert result == ['hello', 'world']

    # Test with numbers and special characters
    result = tokenize("Testing 123, with numbers! And symbols@#$%")
    assert result == ['testing', 'with', 'numbers', 'and', 'symbols']

    # Test with multiple spaces and punctuation
    result = tokenize("One   two...   three!!!   four???")
    assert result == ['one', 'two', 'three', 'four']

    # Test with mixed case
    result = tokenize("UPPER lower MiXeD")
    assert result == ['upper', 'lower', 'mixed']

    # Test with empty string
    result = tokenize("")
    assert result == []

    # Test with only punctuation
    result = tokenize("!@#$%^&*()")
    assert result == []


def test_build_dict():
    """Test build_frequency_dict with a temporary file."""
    # Create a temporary file with known content
    test_content = "the cat sat on the mat the cat"

    with tempfile.NamedTemporaryFile(mode='w', delete=False, encoding='utf-8') as f:
        f.write(test_content)
        temp_path = f.name

    try:
        # Build frequency dictionary
        freq_dict = build_frequency_dict(temp_path)

        # Verify counts
        assert freq_dict['the'] == 3
        assert freq_dict['cat'] == 2
        assert freq_dict['sat'] == 1
        assert freq_dict['on'] == 1
        assert freq_dict['mat'] == 1

        # Verify total number of unique words
        assert len(freq_dict) == 5

    finally:
        # Clean up
        Path(temp_path).unlink()


def test_build_dict_with_punctuation():
    """Test build_frequency_dict ignores punctuation."""
    test_content = "Hello, hello! HELLO? hello."

    with tempfile.NamedTemporaryFile(mode='w', delete=False, encoding='utf-8') as f:
        f.write(test_content)
        temp_path = f.name

    try:
        freq_dict = build_frequency_dict(temp_path)

        # All variations should be counted as 'hello'
        assert freq_dict['hello'] == 4
        assert len(freq_dict) == 1

    finally:
        Path(temp_path).unlink()


def test_build_dict_file_not_found():
    """Test build_frequency_dict raises error for missing file."""
    with pytest.raises(FileNotFoundError):
        build_frequency_dict("nonexistent_file.txt")


def test_save_load():
    """Test save and load frequency dictionary round-trip."""
    # Create a test frequency dictionary
    test_dict = {
        'hello': 5,
        'world': 3,
        'python': 7,
        'test': 2
    }

    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.json') as f:
        temp_path = f.name

    try:
        # Save the dictionary
        save_frequency_dict(test_dict, temp_path)

        # Verify file exists
        assert Path(temp_path).exists()

        # Load it back
        loaded_dict = load_frequency_dict(temp_path)

        # Verify it matches the original
        assert loaded_dict == test_dict
        assert loaded_dict['hello'] == 5
        assert loaded_dict['world'] == 3
        assert loaded_dict['python'] == 7
        assert loaded_dict['test'] == 2

    finally:
        # Clean up
        Path(temp_path).unlink()


def test_save_load_empty_dict():
    """Test save and load with empty dictionary."""
    test_dict = {}

    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.json') as f:
        temp_path = f.name

    try:
        save_frequency_dict(test_dict, temp_path)
        loaded_dict = load_frequency_dict(temp_path)

        assert loaded_dict == {}

    finally:
        Path(temp_path).unlink()


def test_save_creates_valid_json():
    """Test that saved file is valid JSON with proper formatting."""
    test_dict = {'word': 10}

    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.json') as f:
        temp_path = f.name

    try:
        save_frequency_dict(test_dict, temp_path)

        # Read raw file and verify it's valid JSON
        with open(temp_path, 'r', encoding='utf-8') as f:
            content = f.read()
            parsed = json.loads(content)

        assert parsed == test_dict

    finally:
        Path(temp_path).unlink()


def test_build_bigrams():
    """Test bigram building from text."""
    test_content = "the cat sat on the mat the cat"

    with tempfile.NamedTemporaryFile(mode='w', delete=False, encoding='utf-8') as f:
        f.write(test_content)
        temp_path = f.name

    try:
        bigrams = build_bigrams(temp_path)

        assert 'the' in bigrams
        assert 'cat' in bigrams['the']
        assert bigrams['the']['cat'] == 2
        assert bigrams['the']['mat'] == 1
        assert bigrams['cat']['sat'] == 1

    finally:
        Path(temp_path).unlink()


def test_save_load_bigrams():
    """Test bigram save/load round-trip."""
    test_bigrams = {'the': {'cat': 5, 'dog': 3}, 'a': {'bird': 2}}

    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.json') as f:
        temp_path = f.name

    try:
        save_bigrams(test_bigrams, temp_path)
        loaded = load_bigrams(temp_path)
        assert loaded == test_bigrams
    finally:
        Path(temp_path).unlink()


def test_load_bigrams_missing_file():
    """Test that loading missing bigrams returns empty dict."""
    result = load_bigrams("nonexistent_bigrams.json")
    assert result == {}
