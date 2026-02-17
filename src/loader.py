"""Shared spell corrector loader — single source of truth for CLI, UI, and API."""

import sys
from pathlib import Path
from typing import Optional

from src.corpus_builder import (
    build_frequency_dict,
    save_frequency_dict,
    load_frequency_dict,
    build_bigrams,
    save_bigrams,
    load_bigrams,
)
from src.spell_corrector import SpellCorrector


# Singleton corrector instance
_corrector: Optional[SpellCorrector] = None


def get_data_dir() -> Path:
    """Resolve the data directory relative to the project root."""
    # Try common locations
    for candidate in [Path("data"), Path(__file__).resolve().parent.parent / "data"]:
        if candidate.exists():
            return candidate
    return Path("data")


def load_corrector(verbose: bool = False, force_rebuild: bool = False) -> SpellCorrector:
    """
    Load (or build) the SpellCorrector, caching the singleton.

    Args:
        verbose: Print progress messages
        force_rebuild: Rebuild dictionary even if cached

    Returns:
        SpellCorrector instance ready to use
    """
    global _corrector
    if _corrector is not None and not force_rebuild:
        return _corrector

    data_dir = get_data_dir()
    freq_path = data_dir / "word_frequency.json"
    bigram_path = data_dir / "bigrams.json"
    corpus_path = data_dir / "big.txt"
    google_path = data_dir / "google-10000-english.txt"

    # --- Word frequencies ---
    if freq_path.exists() and not force_rebuild:
        if verbose:
            print(f"Loading word frequencies from {freq_path}...")
        word_freq = load_frequency_dict(str(freq_path))
        if verbose:
            print(f"  Loaded {len(word_freq):,} unique words.")
    else:
        if not corpus_path.exists():
            print(f"Error: Corpus file not found at {corpus_path}")
            print("Please download big.txt to the data/ directory.")
            sys.exit(1)

        if verbose:
            print(f"Building frequency dictionary from {corpus_path}...")
        word_freq = build_frequency_dict(str(corpus_path))

        # Merge Google 10K words with realistic baseline frequency
        if google_path.exists():
            if verbose:
                print("Merging Google 10K common words...")
            median_freq = sorted(word_freq.values())[len(word_freq) // 2]
            baseline = max(median_freq // 5, 10)
            added = 0
            with open(google_path, 'r', encoding='utf-8') as f:
                for line in f:
                    w = line.strip().lower()
                    if w and w.isalpha():
                        if w not in word_freq:
                            word_freq[w] = baseline
                            added += 1
                        elif word_freq[w] < baseline:
                            word_freq[w] = baseline
            if verbose:
                print(f"  Added/boosted {added:,} words (baseline freq={baseline}).")

        if verbose:
            print(f"Saving to {freq_path}...")
        save_frequency_dict(word_freq, str(freq_path))

    # --- Bigrams ---
    bigrams = {}
    if bigram_path.exists() and not force_rebuild:
        if verbose:
            print(f"Loading bigrams from {bigram_path}...")
        bigrams = load_bigrams(str(bigram_path))
        if verbose:
            print(f"  Loaded {len(bigrams):,} bigram contexts.")
    elif corpus_path.exists():
        if verbose:
            print("Building bigram model...")
        bigrams = build_bigrams(str(corpus_path))
        if verbose:
            print(f"  Built {len(bigrams):,} bigram contexts.")
        save_bigrams(bigrams, str(bigram_path))

    if verbose:
        print("Building corrector indexes (SymSpell + phonetics)...")
    _corrector = SpellCorrector(word_freq, bigrams=bigrams)
    if verbose:
        print("Ready!")

    return _corrector
