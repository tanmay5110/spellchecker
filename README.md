# Spelling Corrector

A Norvig-style spelling correction system with multiple interfaces (CLI and Web UI).

## Features

- Statistical spelling correction using word frequencies
- Edit distance algorithm (1 and 2 edits)
- Sentence-level correction with punctuation preservation
- Case matching (lowercase, Title Case, UPPERCASE)
- Command-line interface
- Web interface powered by Gradio

## Project Structure

```
nlp1/
├── data/
│   ├── big.txt                    # Training corpus (6.2 MB)
│   └── word_frequency.json        # Generated word frequencies (513 KB)
├── src/
│   ├── __init__.py
│   ├── corpus_builder.py          # Tokenization and frequency dictionary
│   ├── spell_corrector.py         # Core correction algorithm
│   ├── cli.py                     # Command-line interface
│   └── ui_gradio.py               # Web interface
├── tests/
│   ├── __init__.py
│   ├── test_corpus_builder.py     # Unit tests for corpus builder
│   ├── test_spell_corrector.py    # Unit tests for corrector
│   └── test_integration.py        # Integration tests
├── build_corpus.py                # Script to build word frequencies
└── requirements.txt               # Python dependencies
```

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Build the word frequency dictionary (if not already done):
```bash
python build_corpus.py
```

This will:
- Process `data/big.txt` (1.1M words, 29K unique)
- Generate `data/word_frequency.json`

## Usage

### Command-Line Interface

Run the interactive CLI:

```bash
python -m src.cli
```

Example session:
```
>>> Ths is a smple sentense with som speling errors.
✓ This is a simple sentence with some spelling errors.

>>> I love Pythn programing!
✓ I love Python programming!

>>> quit
Goodbye!
```

### Web Interface

Launch the Gradio web app:

```bash
python -m src.ui_gradio
```

Then open your browser to the URL shown (typically `http://127.0.0.1:7860`).

Features:
- Input/output text areas
- One-click correction
- Example sentences
- Clean, modern UI

### Python API

Use the corrector in your own code:

```python
from src.corpus_builder import load_frequency_dict
from src.spell_corrector import SpellCorrector

# Load the word frequency dictionary
word_freq = load_frequency_dict('data/word_frequency.json')

# Create corrector
corrector = SpellCorrector(word_freq)

# Correct a single word
word = corrector.correction('speling')
print(word)  # Output: spelling

# Correct a sentence
sentence = corrector.correct_sentence('Ths is a tst.')
print(sentence)  # Output: This is a test.
```

## Algorithm

Based on Peter Norvig's [spelling corrector](https://norvig.com/spell-correct.html):

1. **Candidate Generation**:
   - Known words (edit distance 0)
   - Words 1 edit away (deletes, transposes, replaces, inserts)
   - Words 2 edits away

2. **Selection**:
   - Choose candidate with highest frequency
   - P(word) = count(word) / total_words

3. **Sentence Processing**:
   - Tokenize preserving punctuation
   - Correct each word independently
   - Match original case pattern
   - Reconstruct sentence

## Testing

Run all tests:

```bash
pytest tests/ -v
```

Test coverage:
- 36 total tests
- Corpus builder (7 tests)
- Spell corrector core (15 tests)
- Integration/sentence correction (14 tests)

## Statistics

From `data/big.txt`:
- Total words: 1,105,834
- Unique words: 29,136
- Top word: "the" (80,030 occurrences)

## Examples

Input → Output:
- `Speling is dificult` → `Spelling is difficult`
- `The qick brown fox` → `The quick brown fox`
- `I Love Pythn` → `I Love Python`
- `HELLO WRLD` → `HELLO WORLD`

## Requirements

- Python 3.10+
- gradio >= 4.0.0
- pytest >= 7.0.0

## License

Educational project based on Peter Norvig's work.
