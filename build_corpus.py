"""Build frequency dictionary + bigram model from big.txt + Google 10000 word list."""

from src.corpus_builder import (
    build_frequency_dict,
    save_frequency_dict,
    build_bigrams,
    save_bigrams,
)
from pathlib import Path


def load_google_words(path):
    """Load words from the Google 10000 word list."""
    words = {}
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            word = line.strip().lower()
            if word and word.isalpha():
                words[word] = words.get(word, 0) + 1
    return words


def main():
    """Build and save merged frequency dictionary and bigrams."""
    corpus_path = 'data/big.txt'

    print("Building frequency dictionary from big.txt...")
    freq_dict = build_frequency_dict(corpus_path)

    # Merge Google 10K words with a realistic baseline frequency
    google_path = Path('data/google-10000-english.txt')
    if google_path.exists():
        print("Merging Google 10000 English word list...")
        google_words = load_google_words(str(google_path))
        median_freq = sorted(freq_dict.values())[len(freq_dict) // 2]
        baseline = max(median_freq // 5, 10)
        added = boosted = 0
        for word in google_words:
            if word not in freq_dict:
                freq_dict[word] = baseline
                added += 1
            elif freq_dict[word] < baseline:
                freq_dict[word] = baseline
                boosted += 1
        print(f"  Added {added:,} new words, boosted {boosted:,} (baseline freq={baseline}).")

    total_words = sum(freq_dict.values())
    unique_words = len(freq_dict)

    print(f"\nStatistics:")
    print(f"  Total words: {total_words:,}")
    print(f"  Unique words: {unique_words:,}")

    # Show top 20
    print(f"\nTop 20 most common words:")
    sorted_words = sorted(freq_dict.items(), key=lambda x: x[1], reverse=True)
    for i, (word, count) in enumerate(sorted_words[:20], 1):
        print(f"  {i:2d}. {word:15s} - {count:,}")

    output_path = 'data/word_frequency.json'
    print(f"\nSaving frequencies to {output_path}...")
    save_frequency_dict(freq_dict, output_path)

    # Build and save bigrams
    print("\nBuilding bigram model from big.txt...")
    bigrams = build_bigrams(corpus_path)
    bigram_path = 'data/bigrams.json'
    print(f"  Built {len(bigrams):,} bigram contexts.")
    print(f"Saving bigrams to {bigram_path}...")
    save_bigrams(bigrams, bigram_path)

    print("Done!")
    print("Done!")


if __name__ == '__main__':
    main()
