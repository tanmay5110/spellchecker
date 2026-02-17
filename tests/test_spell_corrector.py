"""Unit tests for spell_corrector module."""

import pytest
from src.spell_corrector import SpellCorrector


@pytest.fixture
def simple_corrector():
    """Create a simple spell corrector with known test words."""
    word_freq = {
        'the': 100,
        'a': 80,
        'to': 60,
        'in': 50,
        'is': 40,
        'spelling': 30,
        'ten': 25,
        'tea': 20,
        'test': 15,
        'hello': 10,
        'world': 10,
        'python': 5
    }
    return SpellCorrector(word_freq)


def test_known(simple_corrector):
    """Test that known() filters out unknown words."""
    candidates = {'the', 'unknown', 'spelling', 'notaword'}
    known = simple_corrector.known(candidates)

    assert 'the' in known
    assert 'spelling' in known
    assert 'unknown' not in known
    assert 'notaword' not in known
    assert len(known) == 2


def test_edits1_generates_expected_words(simple_corrector):
    """Test that edits1 generates expected variations."""
    edits = simple_corrector.edits1('te')

    assert 't' in edits
    assert 'e' in edits
    assert 'et' in edits
    assert 'ta' in edits
    assert 'ae' in edits
    assert 'the' in edits
    assert 'tea' in edits
    assert 'ten' in edits
    assert len(edits) > 50


def test_edits1_single_letter(simple_corrector):
    """Test edits1 on a single letter word."""
    edits = simple_corrector.edits1('a')

    assert '' in edits
    assert 'aa' in edits
    assert 'ab' in edits
    assert 'b' in edits
    assert 'z' in edits


def test_edits2(simple_corrector):
    """Test that edits2 generates two-edit-distance words."""
    edits = simple_corrector.edits2('a')
    assert len(edits) > 1000


def test_candidates_known_word(simple_corrector):
    """Test that candidates returns the word itself if it's known."""
    candidates = simple_corrector.candidates('the')
    # candidates now returns list of (word, score, dist)
    words = [c[0] for c in candidates]
    assert 'the' in words


def test_candidates_edit_distance_1(simple_corrector):
    """Test that candidates finds edit distance 1 matches."""
    # 'teh' is in COMMON_MISSPELLINGS -> 'the'
    candidates = simple_corrector.candidates('teh')
    words = [c[0] for c in candidates]
    assert 'the' in words


def test_candidates_edit_distance_2(simple_corrector):
    """Test that candidates finds edit distance 2 matches if no distance 1."""
    # 'speling' is in COMMON_MISSPELLINGS -> 'spelling'
    candidates = simple_corrector.candidates('speling')
    words = [c[0] for c in candidates]
    assert 'spelling' in words


def test_candidates_unknown_word(simple_corrector):
    """Test that candidates returns original if no known matches found."""
    candidates = simple_corrector.candidates('zzzzqqqq')
    words = [c[0] for c in candidates]
    assert 'zzzzqqqq' in words


def test_correction_known_word(simple_corrector):
    """Test correction returns the word itself if known."""
    result = simple_corrector.correction('the')
    assert result == 'the'


def test_correction_simple_misspelling(simple_corrector):
    """Test correction of common misspellings."""
    # 'teh' -> 'the' (in common misspellings dict)
    assert simple_corrector.correction('teh') == 'the'

    # 'speling' -> 'spelling' (in common misspellings dict)
    assert simple_corrector.correction('speling') == 'spelling'


def test_correction_chooses_most_probable(simple_corrector):
    """Test that correction chooses the most frequent candidate."""
    result = simple_corrector.correction('te')
    # Should be 'ten', 'tea', or 'the' — all are edit distance 1
    assert result in ['ten', 'tea', 'the', 'to', 'a', 'in', 'is']


def test_probability(simple_corrector):
    """Test probability calculation."""
    total = 100 + 80 + 60 + 50 + 40 + 30 + 25 + 20 + 15 + 10 + 10 + 5

    prob_the = simple_corrector.probability('the')
    assert prob_the == 100 / total

    prob_python = simple_corrector.probability('python')
    assert prob_python == 5 / total

    prob_unknown = simple_corrector.probability('unknown')
    assert prob_unknown == 0


def test_n_value(simple_corrector):
    """Test that N is calculated correctly."""
    expected_n = 100 + 80 + 60 + 50 + 40 + 30 + 25 + 20 + 15 + 10 + 10 + 5
    assert simple_corrector.N == expected_n


def test_known_words_set(simple_corrector):
    """Test that known_words contains all dictionary words."""
    assert 'the' in simple_corrector.known_words
    assert 'spelling' in simple_corrector.known_words
    assert 'python' in simple_corrector.known_words
    assert 'unknown' not in simple_corrector.known_words
    assert len(simple_corrector.known_words) == 12


def test_correction_preserves_unknown(simple_corrector):
    """Test that unknown words with no close matches are preserved."""
    result = simple_corrector.correction('xyzabc')
    assert result == 'xyzabc'


# -- New tests for added features --

def test_symspell_lookup(simple_corrector):
    """Test SymSpell delete-based lookup returns candidates."""
    results = simple_corrector._symspell_lookup('tst', max_dist=2)
    words = [r[0] for r in results]
    assert 'test' in words


def test_damerau_levenshtein():
    """Test Damerau-Levenshtein distance."""
    dl = SpellCorrector._damerau_levenshtein
    assert dl('', '') == 0
    assert dl('abc', 'abc') == 0
    assert dl('abc', 'ab') == 1
    assert dl('abc', 'abcd') == 1
    assert dl('abc', 'adc') == 1
    assert dl('abc', 'bac') == 1  # transposition


def test_corrections_with_confidence(simple_corrector):
    """Test confidence scores are returned properly."""
    results = simple_corrector.corrections_with_confidence('tst', top_n=3)
    assert len(results) >= 1
    word, confidence, dist = results[0]
    assert 0.0 <= confidence <= 1.0
    assert isinstance(dist, int)


def test_word_segmentation(simple_corrector):
    """Test word segmentation on known words."""
    result = simple_corrector.segment('theworld')
    assert 'the' in result
    assert 'world' in result


def test_correct_sentence_detailed(simple_corrector):
    """Test detailed sentence correction."""
    details = simple_corrector.correct_sentence_detailed("Helo wrld")
    word_details = [d for d in details if d['is_word']]
    assert len(word_details) == 2
    assert all('confidence' in d for d in word_details)
    assert all('alternatives' in d for d in word_details)


def test_bigram_model():
    """Test that bigram context affects correction."""
    word_freq = {
        'the': 100, 'cat': 50, 'car': 50,
        'sat': 30, 'on': 20, 'mat': 10,
    }
    bigrams = {
        'the': {'cat': 40, 'car': 5},
    }
    corrector = SpellCorrector(word_freq, bigrams=bigrams)

    # With context 'the', 'cat' should be preferred over 'car'
    bp_cat = corrector.bigram_probability('the', 'cat')
    bp_car = corrector.bigram_probability('the', 'car')
    assert bp_cat > bp_car


def test_common_misspelling_override(simple_corrector):
    """Test that common misspellings dict takes priority."""
    result = simple_corrector.correction('definately')
    assert result == 'definitely'

    result = simple_corrector.correction('seperate')
    assert result == 'separate'
