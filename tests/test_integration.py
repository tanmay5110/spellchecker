"""Integration tests for sentence-level spell correction."""

import pytest
from src.spell_corrector import SpellCorrector
from src.corpus_builder import load_frequency_dict, build_bigrams
from pathlib import Path


@pytest.fixture
def simple_corrector():
    """Create a simple spell corrector for testing."""
    word_freq = {
        'this': 100,
        'is': 90,
        'good': 80,
        'hello': 70,
        'world': 60,
        'i': 50,
        'love': 45,
        'python': 40,
        'the': 35,
        'cat': 30,
        'sat': 25,
        'on': 20,
        'mat': 15,
        'a': 10,
    }
    return SpellCorrector(word_freq)


def test_sentence_basic(simple_corrector):
    """Test basic sentence correction."""
    result = simple_corrector.correct_sentence("Ths is god.")
    assert result == "This is good."


def test_punctuation_preserved(simple_corrector):
    """Test that punctuation is preserved."""
    result = simple_corrector.correct_sentence("Hello, world!")
    assert result == "Hello, world!"

    result = simple_corrector.correct_sentence("Helo, wrld!")
    assert result == "Hello, world!"


def test_case_preservation(simple_corrector):
    """Test that case is preserved."""
    result = simple_corrector.correct_sentence("I Love Pythn")
    assert result == "I Love Python"


def test_uppercase_preservation(simple_corrector):
    """Test that all-uppercase words are preserved."""
    result = simple_corrector.correct_sentence("I LOVE PYTHN")
    assert result == "I LOVE PYTHON"


def test_lowercase_sentence(simple_corrector):
    """Test lowercase sentence correction."""
    result = simple_corrector.correct_sentence("helo wrld")
    assert result == "hello world"


def test_multiple_punctuation(simple_corrector):
    """Test with multiple punctuation marks."""
    result = simple_corrector.correct_sentence("Helo!!! Wrld???")
    assert result == "Hello!!! World???"


def test_numbers_preserved(simple_corrector):
    """Test that numbers are preserved as-is."""
    result = simple_corrector.correct_sentence("I have 123 apples")
    assert "123" in result


def test_whitespace_preserved(simple_corrector):
    """Test that various whitespace is preserved."""
    result = simple_corrector.correct_sentence("Helo    wrld")
    assert result == "Hello    world"

    result = simple_corrector.correct_sentence("Helo\tWrld")
    assert result == "Hello\tWorld"


def test_match_case_function(simple_corrector):
    """Test the match_case helper function."""
    assert simple_corrector.match_case("hello", "world") == "world"
    assert simple_corrector.match_case("Hello", "world") == "World"
    assert simple_corrector.match_case("HELLO", "world") == "WORLD"
    assert simple_corrector.match_case("HeLLo", "world") == "World"


def test_tokenize_sentence_function(simple_corrector):
    """Test the tokenize_sentence helper function."""
    tokens = simple_corrector.tokenize_sentence("Hello, world!")

    assert ('Hello', True) in tokens
    assert ('world', True) in tokens
    assert (', ', False) in tokens
    assert ('!', False) in tokens


def test_empty_string(simple_corrector):
    """Test correction of empty string."""
    result = simple_corrector.correct_sentence("")
    assert result == ""


def test_only_punctuation(simple_corrector):
    """Test correction of string with only punctuation."""
    result = simple_corrector.correct_sentence("!@#$%")
    assert result == "!@#$%"


def test_complex_sentence(simple_corrector):
    """Test a complex sentence with multiple errors."""
    result = simple_corrector.correct_sentence("Ths is a goo sentense!")
    assert "This" in result
    assert "good" in result


def test_detailed_correction(simple_corrector):
    """Test detailed correction output."""
    details = simple_corrector.correct_sentence_detailed("Helo wrld")
    word_details = [d for d in details if d['is_word']]
    assert len(word_details) == 2

    # First word should be changed
    assert word_details[0]['changed'] is True
    assert word_details[0]['corrected'] == 'Hello'
    assert 0.0 <= word_details[0]['confidence'] <= 1.0


def test_real_corpus():
    """Test with real corpus if available."""
    freq_path = Path("data/word_frequency.json")

    if not freq_path.exists():
        pytest.skip("word_frequency.json not found")

    word_freq = load_frequency_dict(str(freq_path))

    # Load bigrams if available
    bigram_path = Path("data/bigrams.json")
    bigrams = {}
    if bigram_path.exists():
        from src.corpus_builder import load_bigrams
        bigrams = load_bigrams(str(bigram_path))

    corrector = SpellCorrector(word_freq, bigrams=bigrams)

    result = corrector.correct_sentence("Speling is dificult.")
    assert "spelling" in result.lower() or "speling" not in result.lower()

    result = corrector.correct_sentence("The qick brown fox.")
    assert "quick" in result.lower()
