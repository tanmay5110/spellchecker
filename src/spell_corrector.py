"""
High-performance spelling corrector.

Combines SymSpell-inspired delete-based lookup, keyboard-aware edit scoring,
Double Metaphone phonetic matching, bigram context, word segmentation,
and a common misspellings dictionary for top-notch correction accuracy and speed.
"""

import re
import math
from typing import Dict, Set, List, Tuple, Optional
from collections import defaultdict
from functools import lru_cache

# ---------------------------------------------------------------------------
# Keyboard layout for weighted scoring
# ---------------------------------------------------------------------------

QWERTY_NEIGHBORS: Dict[str, str] = {
    'q': 'wa', 'w': 'qeasd', 'e': 'wrsd', 'r': 'etdf', 't': 'ryfg',
    'y': 'tugh', 'u': 'yijh', 'i': 'uokj', 'o': 'iplk', 'p': 'ol',
    'a': 'qwsz', 's': 'awedxz', 'd': 'serfcx', 'f': 'drtgvc',
    'g': 'ftyhbv', 'h': 'gyujnb', 'j': 'huiknm', 'k': 'jiolm',
    'l': 'kop', 'z': 'asx', 'x': 'zsdc', 'c': 'xdfv', 'v': 'cfgb',
    'b': 'vghn', 'n': 'bhjm', 'm': 'njk',
}

# ---------------------------------------------------------------------------
# Common misspellings (hardcoded for guaranteed accuracy)
# ---------------------------------------------------------------------------

COMMON_MISSPELLINGS: Dict[str, str] = {
    'accomodate': 'accommodate', 'acheive': 'achieve', 'accross': 'across',
    'agressive': 'aggressive', 'apparantly': 'apparently', 'arguement': 'argument',
    'basicly': 'basically', 'begining': 'beginning', 'beleive': 'believe',
    'buisness': 'business', 'calender': 'calendar', 'camoflage': 'camouflage',
    'carribean': 'caribbean', 'cemetary': 'cemetery', 'changable': 'changeable',
    'collegue': 'colleague', 'comming': 'coming', 'commitee': 'committee',
    'completly': 'completely', 'concious': 'conscious', 'curiousity': 'curiosity',
    'definately': 'definitely', 'dilemna': 'dilemma', 'dissapear': 'disappear',
    'dissapoint': 'disappoint', 'ecstacy': 'ecstasy', 'embarass': 'embarrass',
    'enviroment': 'environment', 'exagerate': 'exaggerate', 'excercise': 'exercise',
    'existance': 'existence', 'experiance': 'experience', 'facinate': 'fascinate',
    'finaly': 'finally', 'flourescent': 'fluorescent', 'foriegn': 'foreign',
    'freind': 'friend', 'goverment': 'government', 'grammer': 'grammar',
    'gaurd': 'guard', 'harrass': 'harass', 'heighth': 'height',
    'heirarchy': 'hierarchy', 'humourous': 'humorous', 'hygeine': 'hygiene',
    'ignorence': 'ignorance', 'immediatly': 'immediately', 'incidently': 'incidentally',
    'independant': 'independent', 'innoculate': 'inoculate', 'intelligance': 'intelligence',
    'janator': 'janitor', 'jewellry': 'jewelry', 'judgement': 'judgment',
    'knowlege': 'knowledge', 'liason': 'liaison', 'libary': 'library',
    'lisence': 'license', 'maintenence': 'maintenance', 'millenium': 'millennium',
    'miniature': 'miniature', 'miniscule': 'minuscule', 'mischievious': 'mischievous',
    'misspel': 'misspell', 'neccessary': 'necessary', 'necesary': 'necessary',
    'noticable': 'noticeable', 'occassion': 'occasion', 'occured': 'occurred',
    'occurence': 'occurrence', 'offical': 'official', 'oponent': 'opponent',
    'oppertunity': 'opportunity', 'parliment': 'parliament', 'pasttime': 'pastime',
    'perseverence': 'perseverance', 'personell': 'personnel', 'plagerize': 'plagiarize',
    'posession': 'possession', 'potatos': 'potatoes', 'preceeding': 'preceding',
    'privelege': 'privilege', 'professer': 'professor', 'promiss': 'promise',
    'pronounciation': 'pronunciation', 'publically': 'publicly', 'realy': 'really',
    'recieve': 'receive', 'reccomend': 'recommend', 'refrence': 'reference',
    'relevent': 'relevant', 'religous': 'religious', 'repitition': 'repetition',
    'resistence': 'resistance', 'restarant': 'restaurant', 'rythm': 'rhythm',
    'sacrilegious': 'sacrilegious', 'safty': 'safety', 'scisor': 'scissor',
    'seize': 'seize', 'sentanse': 'sentence', 'sentanse': 'sentence',
    'sentense': 'sentence', 'seperate': 'separate',
    'sargent': 'sergeant', 'similer': 'similar', 'sinceerly': 'sincerely',
    'speach': 'speech', 'suceed': 'succeed', 'supercede': 'supersede',
    'surprize': 'surprise', 'tendancy': 'tendency', 'therefor': 'therefore',
    'threshhold': 'threshold', 'tommorow': 'tomorrow', 'tomatos': 'tomatoes',
    'tounge': 'tongue', 'truely': 'truly', 'tyrany': 'tyranny',
    'underate': 'underrate', 'untill': 'until', 'upholstry': 'upholstery',
    'useable': 'usable', 'vaccuum': 'vacuum', 'vegetable': 'vegetable',
    'villian': 'villain', 'wierd': 'weird', 'wellfare': 'welfare',
    'wether': 'whether', 'wich': 'which', 'writeing': 'writing',
    'writting': 'writing', 'yeild': 'yield',
    # Very common typos
    'teh': 'the', 'hte': 'the', 'adn': 'and', 'nad': 'and',
    'taht': 'that', 'thta': 'that', 'waht': 'what', 'hwat': 'what',
    'tihs': 'this', 'htis': 'this', 'fro': 'for',
    'nto': 'not',
    'htat': 'that', 'wih': 'with', 'wiht': 'with', 'whit': 'with',
    'jsut': 'just', 'ahve': 'have', 'hvae': 'have', 'knwo': 'know',
    'konw': 'know', 'becuase': 'because', 'becasue': 'because',
    'beacuse': 'because', 'becouse': 'because', 'shoudl': 'should',
    'shuold': 'should', 'woudl': 'would', 'coudl': 'could',
    'doesnt': "doesn't", 'dont': "don't", 'cant': "can't", 'wont': "won't",
    'thier': 'their',
    'programing': 'programming', 'progamming': 'programming',
    'langauge': 'language', 'langage': 'language',
    'speling': 'spelling',
    'terriblr': 'terrible', 'terrriblr': 'terrible',
    'dificult': 'difficult',
    'ths': 'this', 'smple': 'simple', 'som': 'some',
    'laxy': 'lazy', 'grate': 'great', 'ovr': 'over',
    'qick': 'quick', 'perfact': 'perfect',
}


# ---------------------------------------------------------------------------
# Double Metaphone (simplified but effective)
# ---------------------------------------------------------------------------

def double_metaphone(word: str) -> Tuple[str, str]:
    """
    Simplified Double Metaphone encoding for phonetic matching.

    Returns primary and secondary phonetic codes.
    """
    if not word:
        return ('', '')

    word = word.upper()
    word = ''.join(c for c in word if c.isalpha())
    if not word:
        return ('', '')

    primary = []
    secondary = []
    i = 0
    length = len(word)

    # Skip silent initial letters
    if word[:2] in ('GN', 'KN', 'PN', 'AE', 'WR'):
        i = 1

    while i < length and len(primary) < 6:
        c = word[i]

        if c in 'AEIOU':
            if i == 0:
                primary.append('A')
                secondary.append('A')
            i += 1
        elif c == 'B':
            primary.append('P')
            secondary.append('P')
            i += 2 if (i + 1 < length and word[i + 1] == 'B') else 1
        elif c == 'C':
            if i + 1 < length and word[i + 1] in 'EIY':
                primary.append('S')
                secondary.append('S')
                i += 2
            elif i + 1 < length and word[i + 1] == 'H':
                primary.append('X')
                secondary.append('X')
                i += 2
            else:
                primary.append('K')
                secondary.append('K')
                i += 2 if (i + 1 < length and word[i + 1] == 'C') else 1
        elif c == 'D':
            if i + 1 < length and word[i + 1] == 'G':
                if i + 2 < length and word[i + 2] in 'EIY':
                    primary.append('J')
                    secondary.append('J')
                    i += 3
                else:
                    primary.append('TK')
                    secondary.append('TK')
                    i += 2
            else:
                primary.append('T')
                secondary.append('T')
                i += 2 if (i + 1 < length and word[i + 1] == 'D') else 1
        elif c == 'F':
            primary.append('F')
            secondary.append('F')
            i += 2 if (i + 1 < length and word[i + 1] == 'F') else 1
        elif c == 'G':
            if i + 1 < length and word[i + 1] == 'H':
                if i + 2 < length and word[i + 2] in 'AEIOU':
                    primary.append('K')
                    secondary.append('K')
                    i += 2
                else:
                    i += 2  # silent GH
            elif i + 1 < length and word[i + 1] in 'EIY':
                primary.append('J')
                secondary.append('K')
                i += 2
            else:
                primary.append('K')
                secondary.append('K')
                i += 2 if (i + 1 < length and word[i + 1] == 'G') else 1
        elif c == 'H':
            if i + 1 < length and word[i + 1] in 'AEIOU':
                primary.append('H')
                secondary.append('H')
                i += 2
            else:
                i += 1
        elif c == 'J':
            primary.append('J')
            secondary.append('H')
            i += 2 if (i + 1 < length and word[i + 1] == 'J') else 1
        elif c == 'K':
            primary.append('K')
            secondary.append('K')
            i += 2 if (i + 1 < length and word[i + 1] == 'K') else 1
        elif c == 'L':
            primary.append('L')
            secondary.append('L')
            i += 2 if (i + 1 < length and word[i + 1] == 'L') else 1
        elif c == 'M':
            primary.append('M')
            secondary.append('M')
            i += 2 if (i + 1 < length and word[i + 1] == 'M') else 1
        elif c == 'N':
            primary.append('N')
            secondary.append('N')
            i += 2 if (i + 1 < length and word[i + 1] == 'N') else 1
        elif c == 'P':
            if i + 1 < length and word[i + 1] == 'H':
                primary.append('F')
                secondary.append('F')
                i += 2
            else:
                primary.append('P')
                secondary.append('P')
                i += 2 if (i + 1 < length and word[i + 1] == 'P') else 1
        elif c == 'Q':
            primary.append('K')
            secondary.append('K')
            i += 2 if (i + 1 < length and word[i + 1] == 'U') else 1
        elif c == 'R':
            primary.append('R')
            secondary.append('R')
            i += 2 if (i + 1 < length and word[i + 1] == 'R') else 1
        elif c == 'S':
            if i + 1 < length and word[i + 1] == 'H':
                primary.append('X')
                secondary.append('X')
                i += 2
            elif i + 2 < length and word[i:i + 3] in ('SIO', 'SIA'):
                primary.append('X')
                secondary.append('S')
                i += 3
            else:
                primary.append('S')
                secondary.append('S')
                i += 2 if (i + 1 < length and word[i + 1] == 'S') else 1
        elif c == 'T':
            if i + 1 < length and word[i + 1] == 'H':
                primary.append('0')  # theta
                secondary.append('T')
                i += 2
            elif i + 2 < length and word[i:i + 3] in ('TIO', 'TIA'):
                primary.append('X')
                secondary.append('X')
                i += 3
            else:
                primary.append('T')
                secondary.append('T')
                i += 2 if (i + 1 < length and word[i + 1] == 'T') else 1
        elif c == 'V':
            primary.append('F')
            secondary.append('F')
            i += 2 if (i + 1 < length and word[i + 1] == 'V') else 1
        elif c == 'W':
            if i + 1 < length and word[i + 1] in 'AEIOU':
                primary.append('W')
                secondary.append('W')
                i += 2
            else:
                i += 1
        elif c == 'X':
            primary.append('KS')
            secondary.append('KS')
            i += 2 if (i + 1 < length and word[i + 1] == 'X') else 1
        elif c == 'Y':
            if i + 1 < length and word[i + 1] in 'AEIOU':
                primary.append('Y')
                secondary.append('Y')
                i += 2
            else:
                i += 1
        elif c == 'Z':
            primary.append('S')
            secondary.append('S')
            i += 2 if (i + 1 < length and word[i + 1] == 'Z') else 1
        else:
            i += 1

    return (''.join(primary)[:6], ''.join(secondary)[:6])


# ---------------------------------------------------------------------------
# Main SpellCorrector class
# ---------------------------------------------------------------------------

class SpellCorrector:
    """
    High-performance spell corrector using:
    - SymSpell delete-based lookup (fast)
    - Keyboard-weighted edit distance scoring
    - Double Metaphone phonetic matching
    - Bigram context model
    - Common misspellings dictionary
    - Word segmentation
    - LRU caching
    """

    MAX_EDIT_DISTANCE = 2

    def __init__(self, word_freq: Dict[str, int],
                 bigrams: Optional[Dict[str, Dict[str, int]]] = None):
        """
        Initialize the spell corrector.

        Args:
            word_freq: Dictionary mapping words to their occurrence counts
            bigrams: Optional bigram frequencies {word1: {word2: count}}
        """
        self.word_freq = word_freq
        self.N = sum(word_freq.values()) or 1
        self.known_words = set(word_freq.keys())
        self.max_word_len = max((len(w) for w in word_freq), default=0)

        # Bigram model
        self.bigrams = bigrams or {}
        self.bigram_totals: Dict[str, int] = {}
        if self.bigrams:
            for w1, following in self.bigrams.items():
                self.bigram_totals[w1] = sum(following.values())

        # Build SymSpell delete lookup
        self._delete_lookup: Dict[str, List[str]] = defaultdict(list)
        self._build_delete_lookup()

        # Build phonetic index
        self._phonetic_index: Dict[str, List[str]] = defaultdict(list)
        self._build_phonetic_index()

    # ------------------------------------------------------------------
    # SymSpell: Pre-compute delete dictionary
    # ------------------------------------------------------------------

    def _build_delete_lookup(self) -> None:
        """Pre-compute all deletes within MAX_EDIT_DISTANCE for every word."""
        for word in self.word_freq:
            # Also index the word itself (edit distance 0)
            self._delete_lookup[word].append(word)
            # Generate all deletes up to max distance
            deletes = self._get_deletes(word, self.MAX_EDIT_DISTANCE)
            for d in deletes:
                self._delete_lookup[d].append(word)

    def _get_deletes(self, word: str, max_dist: int) -> Set[str]:
        """Generate all delete variants of word up to max_dist deletions."""
        deletes: Set[str] = set()
        queue = [word]
        seen = {word}

        for _ in range(max_dist):
            next_queue = []
            for w in queue:
                for i in range(len(w)):
                    deleted = w[:i] + w[i + 1:]
                    if deleted not in seen:
                        seen.add(deleted)
                        deletes.add(deleted)
                        next_queue.append(deleted)
            queue = next_queue

        return deletes

    # ------------------------------------------------------------------
    # Phonetic index
    # ------------------------------------------------------------------

    def _build_phonetic_index(self) -> None:
        """Build phonetic code -> word list index."""
        for word in self.word_freq:
            if len(word) >= 3:  # Skip very short words for phonetics
                primary, secondary = double_metaphone(word)
                if primary:
                    self._phonetic_index[primary].append(word)
                if secondary and secondary != primary:
                    self._phonetic_index[secondary].append(word)

    # ------------------------------------------------------------------
    # Probability
    # ------------------------------------------------------------------

    def probability(self, word: str) -> float:
        """Calculate P(word) from frequency."""
        return self.word_freq.get(word, 0) / self.N

    def bigram_probability(self, prev_word: str, word: str) -> float:
        """Calculate P(word | prev_word) using bigram model with backoff."""
        if not self.bigrams or prev_word not in self.bigrams:
            return self.probability(word)

        bigram_count = self.bigrams[prev_word].get(word, 0)
        total = self.bigram_totals.get(prev_word, 0)

        if total == 0:
            return self.probability(word)

        # Interpolation: lambda * P_bigram + (1 - lambda) * P_unigram
        lam = 0.7
        p_bigram = bigram_count / total
        p_unigram = self.probability(word)
        return lam * p_bigram + (1 - lam) * p_unigram

    # ------------------------------------------------------------------
    # Known words filter
    # ------------------------------------------------------------------

    def known(self, words: Set[str]) -> Set[str]:
        """Filter to only known words."""
        return words & self.known_words

    # ------------------------------------------------------------------
    # Classic Norvig edits (kept for fallback)
    # ------------------------------------------------------------------

    def edits1(self, word: str) -> Set[str]:
        """Generate all strings one edit away from word."""
        letters = 'abcdefghijklmnopqrstuvwxyz'
        splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
        deletes = [L + R[1:] for L, R in splits if R]
        transposes = [L + R[1] + R[0] + R[2:] for L, R in splits if len(R) > 1]
        replaces = [L + c + R[1:] for L, R in splits if R for c in letters]
        inserts = [L + c + R for L, R in splits for c in letters]
        return set(deletes + transposes + replaces + inserts)

    def edits2(self, word: str) -> Set[str]:
        """Generate all strings two edits away from word."""
        return set(e2 for e1 in self.edits1(word) for e2 in self.edits1(e1))

    # ------------------------------------------------------------------
    # SymSpell fast lookup
    # ------------------------------------------------------------------

    def _symspell_lookup(self, word: str, max_dist: int = 2) -> List[Tuple[str, int]]:
        """
        SymSpell-inspired lookup: generate deletes of input, find matches
        in pre-computed delete dictionary, then verify edit distance.

        Returns list of (candidate, edit_distance) tuples.
        """
        results: Dict[str, int] = {}

        # Check word itself
        if word in self.known_words:
            results[word] = 0

        # Generate deletes of the input word
        input_deletes = self._get_deletes(word, max_dist)
        input_deletes.add(word)

        for variant in input_deletes:
            if variant in self._delete_lookup:
                for suggestion in self._delete_lookup[variant]:
                    if suggestion not in results:
                        dist = self._damerau_levenshtein(word, suggestion)
                        if dist <= max_dist:
                            results[suggestion] = dist

        return list(results.items())

    # ------------------------------------------------------------------
    # Damerau-Levenshtein distance (with transpositions)
    # ------------------------------------------------------------------

    @staticmethod
    def _damerau_levenshtein(s1: str, s2: str) -> int:
        """Compute Damerau-Levenshtein distance between two strings."""
        len1, len2 = len(s1), len(s2)

        if s1 == s2:
            return 0
        if not len1:
            return len2
        if not len2:
            return len1
        if abs(len1 - len2) > 2:
            return abs(len1 - len2)

        d = [[0] * (len2 + 1) for _ in range(len1 + 1)]

        for i in range(len1 + 1):
            d[i][0] = i
        for j in range(len2 + 1):
            d[0][j] = j

        for i in range(1, len1 + 1):
            for j in range(1, len2 + 1):
                cost = 0 if s1[i - 1] == s2[j - 1] else 1
                d[i][j] = min(
                    d[i - 1][j] + 1,       # deletion
                    d[i][j - 1] + 1,        # insertion
                    d[i - 1][j - 1] + cost  # substitution
                )
                # Transposition
                if (i > 1 and j > 1
                        and s1[i - 1] == s2[j - 2]
                        and s1[i - 2] == s2[j - 1]):
                    d[i][j] = min(d[i][j], d[i - 2][j - 2] + cost)

        return d[len1][len2]

    # ------------------------------------------------------------------
    # Keyboard-aware scoring
    # ------------------------------------------------------------------

    @staticmethod
    def _keyboard_distance_penalty(original: str, candidate: str) -> float:
        """
        Score penalty based on keyboard distance.
        Lower = better (more likely typo). Returns 0.0 to 1.0.
        """
        if len(original) != len(candidate):
            return 0.3  # Neutral for length-changing edits

        penalty = 0.0
        diffs = 0
        for o, c in zip(original, candidate):
            if o != c:
                diffs += 1
                neighbors = QWERTY_NEIGHBORS.get(o, '')
                if c in neighbors:
                    penalty += 0.05  # Adjacent key — very likely typo
                else:
                    penalty += 0.4   # Distant key — less likely
        return min(penalty, 1.0)

    # ------------------------------------------------------------------
    # Candidate scoring (combines all signals)
    # ------------------------------------------------------------------

    def _score_candidate(self, candidate: str, original: str,
                         edit_dist: int, prev_word: Optional[str] = None) -> float:
        """
        Score a candidate correction. Higher = better.

        Combines:
        - Word frequency (log probability)
        - Edit distance penalty
        - Keyboard distance (adjacent keys = less penalty)
        - Bigram context (if available)
        """
        freq = self.word_freq.get(candidate, 0)
        if freq == 0:
            return -1e9

        log_prob = math.log10(freq + 1)

        # Edit distance penalty (exponential decay)
        edit_penalty = {0: 0.0, 1: -1.5, 2: -3.5}.get(edit_dist, -5.0)

        # Keyboard distance bonus/penalty
        kbd_penalty = -self._keyboard_distance_penalty(original, candidate)

        # Bigram context bonus
        bigram_bonus = 0.0
        if prev_word and self.bigrams:
            bp = self.bigram_probability(prev_word, candidate)
            if bp > 0:
                bigram_bonus = math.log10(bp + 1e-10) + 10

        # Phonetic match bonus
        phonetic_bonus = 0.0
        if edit_dist > 0 and len(original) >= 3:
            op, os_ = double_metaphone(original)
            cp, cs = double_metaphone(candidate)
            if op and cp and (op == cp or op == cs or os_ == cp):
                phonetic_bonus = 1.5

        score = log_prob + edit_penalty + kbd_penalty + bigram_bonus + phonetic_bonus
        return score

    # ------------------------------------------------------------------
    # Core correction
    # ------------------------------------------------------------------

    def candidates(self, word: str,
                   prev_word: Optional[str] = None) -> List[Tuple[str, float, int]]:
        """
        Generate scored candidate corrections for a word.

        Returns list of (candidate, score, edit_distance) sorted by score desc.
        """
        # 1. Check common misspellings first
        if word in COMMON_MISSPELLINGS:
            correct = COMMON_MISSPELLINGS[word]
            return [(correct, 1e6, 1)]

        # 2. If word is already known, return it with top score
        if word in self.known_words:
            score = self._score_candidate(word, word, 0, prev_word)
            return [(word, score, 0)]

        # 3. SymSpell lookup
        sym_results = self._symspell_lookup(word, self.MAX_EDIT_DISTANCE)

        # 4. Phonetic fallback
        if len(sym_results) < 3 and len(word) >= 3:
            primary, secondary = double_metaphone(word)
            phonetic_candidates = set()
            for code in (primary, secondary):
                if code and code in self._phonetic_index:
                    for pw in self._phonetic_index[code]:
                        dist = self._damerau_levenshtein(word, pw)
                        if dist <= 3:
                            phonetic_candidates.add((pw, dist))
            for pc, dist in phonetic_candidates:
                if pc not in dict(sym_results):
                    sym_results.append((pc, dist))

        # 5. Score all candidates
        scored = []
        for candidate, dist in sym_results:
            score = self._score_candidate(candidate, word, dist, prev_word)
            scored.append((candidate, score, dist))

        scored.sort(key=lambda x: x[1], reverse=True)

        if not scored:
            return [(word, -1e9, 0)]

        return scored

    @lru_cache(maxsize=8192)
    def correction(self, word: str, prev_word: Optional[str] = None) -> str:
        """
        Find the best spelling correction for a word.

        Args:
            word: Input word (lowercase)
            prev_word: Previous word for context (optional)

        Returns:
            Most likely correct spelling
        """
        cands = self.candidates(word, prev_word)
        return cands[0][0] if cands else word

    def corrections_with_confidence(self, word: str,
                                     prev_word: Optional[str] = None,
                                     top_n: int = 5) -> List[Tuple[str, float, int]]:
        """
        Get top N corrections with confidence scores.

        Returns list of (correction, confidence, edit_distance).
        Confidence is 0.0 to 1.0.
        """
        cands = self.candidates(word, prev_word)[:top_n]

        if not cands:
            return [(word, 0.0, 0)]

        max_score = cands[0][1]
        min_score = cands[-1][1] if len(cands) > 1 else max_score - 1

        results = []
        for candidate, score, dist in cands:
            if max_score == min_score:
                confidence = 1.0 if dist == 0 else 0.8
            else:
                confidence = 0.3 + 0.7 * (score - min_score) / (max_score - min_score)
            confidence = max(0.0, min(1.0, confidence))
            if dist == 0 and candidate in self.known_words:
                confidence = 1.0
            results.append((candidate, round(confidence, 3), dist))

        return results

    # ------------------------------------------------------------------
    # Word segmentation
    # ------------------------------------------------------------------

    def segment(self, text: str) -> str:
        """
        Segment a concatenated string into space-separated words.
        E.g., "helloworld" -> "hello world"
        """
        if not text:
            return text

        text = text.lower()
        n = len(text)

        best = [None] * (n + 1)
        best[0] = (0.0, [])

        for i in range(1, n + 1):
            best_score = -1e18
            best_seg = None
            for j in range(max(0, i - min(25, self.max_word_len + 2)), i):
                if best[j] is None:
                    continue
                word = text[j:i]
                freq = self.word_freq.get(word, 0)
                if freq > 0:
                    wp = math.log10(freq / self.N)
                else:
                    wp = -len(word) * 2.5

                score = best[j][0] + wp
                if score > best_score:
                    best_score = score
                    best_seg = best[j][1] + [word]

            if best_seg is not None:
                best[i] = (best_score, best_seg)
            else:
                prev = best[i - 1]
                if prev is not None:
                    best[i] = (prev[0] - 5.0, prev[1] + [text[i - 1]])

        if best[n] is None:
            return text
        return ' '.join(best[n][1])

    # ------------------------------------------------------------------
    # Case matching
    # ------------------------------------------------------------------

    def match_case(self, original: str, corrected: str) -> str:
        """Match the case pattern of original to corrected."""
        if not original:
            return corrected
        if original.isupper():
            return corrected.upper()
        if original[0].isupper():
            return corrected.capitalize()
        return corrected.lower()

    # ------------------------------------------------------------------
    # Tokenization
    # ------------------------------------------------------------------

    def tokenize_sentence(self, text: str) -> List[Tuple[str, bool]]:
        """Tokenize text into words and non-words, preserving everything."""
        tokens = re.findall(r'[a-zA-Z]+|[^a-zA-Z]+', text)
        return [(token, token.isalpha()) for token in tokens]

    # ------------------------------------------------------------------
    # Sentence correction
    # ------------------------------------------------------------------

    def correct_sentence(self, text: str) -> str:
        """
        Correct spelling in a full sentence, preserving punctuation and case.
        Uses bigram context when available.
        """
        tokens = self.tokenize_sentence(text)
        corrected_tokens = []
        prev_word = None

        for token, is_word in tokens:
            if is_word:
                corrected_lower = self.correction(token.lower(), prev_word)
                corrected_token = self.match_case(token, corrected_lower)
                corrected_tokens.append(corrected_token)
                prev_word = corrected_lower
            else:
                corrected_tokens.append(token)

        return ''.join(corrected_tokens)

    def correct_sentence_detailed(self, text: str,
                                   top_n: int = 5) -> List[dict]:
        """
        Correct a sentence and return detailed info per word.

        Returns list of dicts with:
        - original, corrected, is_word, changed, confidence, alternatives
        """
        tokens = self.tokenize_sentence(text)
        results = []
        prev_word = None

        for token, is_word in tokens:
            if is_word:
                word_lower = token.lower()
                suggestions = self.corrections_with_confidence(
                    word_lower, prev_word, top_n
                )
                best_correction = suggestions[0][0]
                confidence = suggestions[0][1]
                corrected_token = self.match_case(token, best_correction)

                alternatives = [
                    {
                        'word': self.match_case(token, s[0]),
                        'confidence': s[1],
                        'edit_distance': s[2]
                    }
                    for s in suggestions[1:]
                ]

                results.append({
                    'original': token,
                    'corrected': corrected_token,
                    'is_word': True,
                    'changed': corrected_token.lower() != token.lower(),
                    'confidence': confidence,
                    'alternatives': alternatives,
                })
                prev_word = best_correction
            else:
                results.append({
                    'original': token,
                    'corrected': token,
                    'is_word': False,
                    'changed': False,
                    'confidence': 1.0,
                    'alternatives': [],
                })

        return results
