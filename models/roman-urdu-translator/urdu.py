"""Turning Arabic-script Urdu into Roman Urdu.

Why this file exists: there is no good public English -> Roman Urdu parallel corpus.
The ERUPD paper (arXiv 2412.17562) describes 75k such pairs but never released them,
and the Roman Urdu datasets on the Hub are either sentiment corpora or Urdu <-> Roman
Urdu transliteration sets with no English side at all.

So we build the corpus instead. `Helsinki-NLP/opus-100` gives 753,913 clean
English -> Urdu pairs; this module rewrites the Urdu side in Latin letters, which
turns it into an English -> Roman Urdu corpus of the same size.

Transliteration works in two stages:

1. A **word map** mined from `Mavkif/Roman-Urdu-Parl-split` (6.3M Urdu / Roman Urdu
   sentence pairs). Transliteration preserves word order and word count, so on the
   ~97% of pairs whose two sides have equal word counts the alignment is positional
   and free: the i-th Urdu word maps to the i-th Roman word. Counting those
   observations and keeping the most frequent spelling per word gives a large,
   empirically grounded dictionary of how Urdu speakers actually romanise words.
2. A **character fallback** for anything the map has never seen (rare words, names,
   typos). This is necessarily approximate: Urdu does not write short vowels, so
   "کتاب" would fall back to "ktab" rather than "kitaab". The map covers the common
   vocabulary; `RomanUrduTransliterator.coverage` reports how often the fallback
   actually fires, so the number is measured rather than assumed.
"""

import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

# Every Unicode block Urdu draws on. Written as explicit escapes rather than literal
# characters: several of the codepoints involved are invisible or right-to-left, which
# makes them impossible to review reliably in source.
_URDU_RANGE = (
    '؀-ۿ'  # Arabic (contains almost all Urdu letters)
    'ݐ-ݿ'  # Arabic Supplement
    'ࢠ-ࣿ'  # Arabic Extended-A
    'ﭐ-﷿'  # Arabic Presentation Forms-A
    'ﹰ-﻿'  # Arabic Presentation Forms-B
)
_URDU_RUN = re.compile(f'[{_URDU_RANGE}]+')

# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

# Urdu is written in an extended Arabic script, and the same sound is often encoded
# with either the Arabic or the Urdu codepoint depending on the keyboard used. Left
# alone, the two spellings of a word would be different tokens to the tokenizer.
_CHAR_REPLACEMENTS = {
    'ي': 'ی',  # ARABIC YEH          -> FARSI YEH (Urdu ye)
    'ى': 'ی',  # ALEF MAKSURA        -> FARSI YEH
    'ك': 'ک',  # ARABIC KAF          -> KEHEH (Urdu kaf)
    'ه': 'ہ',  # ARABIC HEH          -> HEH GOAL (Urdu he)
    'ة': 'ۃ',  # TEH MARBUTA         -> TEH MARBUTA GOAL
    'أ': 'ا',  # ALEF WITH HAMZA     -> plain ALEF
    'إ': 'ا',  # ALEF WITH HAMZA BELOW
    # ALEF WITH MADDA (آ) and DOACHASHMEE HEH (ھ) are left alone: both are distinct
    # Urdu letters, not variants to be folded away.
}

# Harakat (short-vowel diacritics), tatweel and invisible formatting characters.
# Urdu text carries these inconsistently and they add nothing for translation.
_STRIP_PATTERN = re.compile(
    '['
    'ً-ٕ'  # fathatan .. hamza below (short vowels, maddah)
    'ٰ'         # superscript alef
    'ـ'         # tatweel / kashida (a pure typographic stretch)
    '​-‏'  # zero-width space, ZWNJ, ZWJ, bidi marks
    '﻿'         # byte order mark
    ']'
)

# Arabic-Indic (٠..٩) and extended Arabic-Indic (۰..۹) digits -> ASCII
_DIGIT_MAP = {chr(0x0660 + i): str(i) for i in range(10)}
_DIGIT_MAP.update({chr(0x06F0 + i): str(i) for i in range(10)})

# Urdu punctuation, mapped to the ASCII equivalent since the target is Latin script.
# Doing this here also keeps these codepoints out of the Urdu runs matched below.
_PUNCTUATION_MAP = {
    '۔': '.',  # ARABIC FULL STOP (۔)
    '،': ',',  # ARABIC COMMA (،)
    '؟': '?',  # ARABIC QUESTION MARK (؟)
    '؛': ';',  # ARABIC SEMICOLON (؛)
}

_TRANSLATION_TABLE = str.maketrans({**_CHAR_REPLACEMENTS, **_DIGIT_MAP, **_PUNCTUATION_MAP})
_WHITESPACE = re.compile(r'\s+')

def normalize_urdu(text: str) -> str:
    """Canonicalise Urdu text so equivalent spellings become identical strings.

    Applied to the corpus *and* to the transliteration map's keys, so lookups match.
    """
    # NFC first, so decomposed sequences collapse before the codepoint swaps below
    text = unicodedata.normalize('NFC', text)
    text = _STRIP_PATTERN.sub('', text)
    text = text.translate(_TRANSLATION_TABLE)
    return _WHITESPACE.sub(' ', text).strip()

# ---------------------------------------------------------------------------
# Character-level fallback
# ---------------------------------------------------------------------------

# Deliberately lossy: Urdu omits short vowels, so this cannot recover them. It only
# has to produce something readable for words the mined map has never seen.
_FALLBACK_CHARS = {
    'آ': 'aa',  # آ
    'ا': 'a',   # ا
    'ب': 'b',   # ب
    'پ': 'p',   # پ
    'ت': 't',   # ت
    'ٹ': 't',   # ٹ
    'ث': 's',   # ث
    'ج': 'j',   # ج
    'چ': 'ch',  # چ
    'ح': 'h',   # ح
    'خ': 'kh',  # خ
    'د': 'd',   # د
    'ڈ': 'd',   # ڈ
    'ذ': 'z',   # ذ
    'ر': 'r',   # ر
    'ڑ': 'r',   # ڑ
    'ز': 'z',   # ز
    'ژ': 'zh',  # ژ
    'س': 's',   # س
    'ش': 'sh',  # ش
    'ص': 's',   # ص
    'ض': 'z',   # ض
    'ط': 't',   # ط
    'ظ': 'z',   # ظ
    'ع': 'a',   # ع
    'غ': 'gh',  # غ
    'ف': 'f',   # ف
    'ق': 'q',   # ق
    'ک': 'k',   # ک
    'گ': 'g',   # گ
    'ل': 'l',   # ل
    'م': 'm',   # م
    'ن': 'n',   # ن
    'ں': 'n',   # ں (noon ghunna)
    'و': 'o',   # و
    'ہ': 'h',   # ہ
    'ھ': 'h',   # ھ
    'ۃ': 'h',   # ۃ
    'ی': 'i',   # ی
    'ے': 'e',   # ے
    'ئ': 'i',   # ئ
    'ؤ': 'o',   # ؤ
    'ء': '',    # ء (hamza carries no sound of its own)
}
_FALLBACK_TABLE = str.maketrans(_FALLBACK_CHARS)

def fallback_transliterate(word: str) -> str:
    """Character-by-character romanisation for out-of-vocabulary words."""
    return word.translate(_FALLBACK_TABLE)

# ---------------------------------------------------------------------------
# The mined word map
# ---------------------------------------------------------------------------

_NON_LATIN = re.compile(r'[^a-z]+')

def _urdu_core(word: str) -> str:
    """The Urdu letters in `word`, with any attached punctuation removed."""
    return ''.join(_URDU_RUN.findall(word))

def _roman_core(word: str) -> str:
    """The Latin letters in `word`, lowercased. Drops attached punctuation."""
    return _NON_LATIN.sub('', word.lower())

# Transliteration preserves the opening sound of a word, so the first Latin letter of
# a candidate spelling has to be plausible for the Urdu word's first letter. This is
# what rejects a mined pair like یہ -> "ki": ی can open y/i/e, never k.
# Digraphs are covered by their first letter (kh -> k, sh -> s, ch -> c, gh -> g).
_VOWELS = frozenset('aeiou')
_INITIAL_SOUNDS = {
    'ا': _VOWELS, 'آ': frozenset('a'), 'ع': _VOWELS, 'ء': _VOWELS,
    'ئ': _VOWELS, 'ؤ': _VOWELS,
    'ب': frozenset('b'), 'پ': frozenset('p'),
    'ت': frozenset('t'), 'ٹ': frozenset('t'), 'ط': frozenset('t'),
    'ث': frozenset('s'), 'س': frozenset('s'), 'ص': frozenset('s'),
    'ش': frozenset('s'),                      # sh
    'ج': frozenset('j'), 'چ': frozenset('c'),  # ch
    'ح': frozenset('h'), 'ہ': frozenset('h'), 'ھ': frozenset('h'), 'ۃ': frozenset('h'),
    'خ': frozenset('k'),                      # kh
    'د': frozenset('d'), 'ڈ': frozenset('d'),
    'ذ': frozenset('z'), 'ز': frozenset('z'), 'ض': frozenset('z'),
    'ظ': frozenset('z'), 'ژ': frozenset('z'),
    'ر': frozenset('r'), 'ڑ': frozenset('r'),
    'غ': frozenset('g'),                      # gh
    'ف': frozenset('f'), 'ق': frozenset('qk'),
    'ک': frozenset('k'), 'گ': frozenset('g'),
    'ل': frozenset('l'), 'م': frozenset('m'),
    'ن': frozenset('n'), 'ں': frozenset('n'),
    'و': frozenset('ouwv'), 'ی': frozenset('yie'), 'ے': frozenset('e'),
}

def _initial_sound_matches(urdu_word: str, roman_word: str) -> bool:
    """True if `roman_word` could plausibly be a transliteration of `urdu_word`.

    Unknown opening letters are accepted rather than rejected: the filter exists to
    catch clear misalignments, not to enforce a complete phonology.
    """
    allowed = _INITIAL_SOUNDS.get(urdu_word[0])
    return allowed is None or roman_word[0] in allowed

class RomanUrduTransliterator:
    """Word-level Urdu -> Roman Urdu transliteration with a character fallback."""

    def __init__(self, word_map: dict):
        self.word_map = word_map
        # Counters so the caller can report how much of the corpus the map covered
        self.hits = 0
        self.misses = 0

    def transliterate_word(self, word: str) -> str:
        """Romanise a single run of Urdu letters (no punctuation, by construction)."""
        mapped = self.word_map.get(word)
        if mapped is not None:
            self.hits += 1
            return mapped
        self.misses += 1
        return fallback_transliterate(word)

    def transliterate(self, text: str) -> str:
        """Romanise a sentence, leaving digits, Latin words and punctuation intact.

        Substituting run-by-run rather than splitting on whitespace is what makes
        attached punctuation work: in "ہیں?" the trailing '?' is not part of the run,
        so the Urdu is still recognised and the '?' survives untouched.
        """
        return _URDU_RUN.sub(lambda match: self.transliterate_word(match.group(0)), text)

    @property
    def coverage(self) -> float:
        """Fraction of Urdu words resolved by the map rather than the fallback."""
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

def build_word_map(config, verbose: bool = True) -> dict:
    """Mine an Urdu -> Roman Urdu word map from the transliteration corpus.

    Only sentence pairs whose two sides have the same word count are used, because
    those align positionally without any alignment model. For each Urdu word we keep
    the most frequently observed Roman spelling.

    Two filters do the heavy lifting for quality:

    * **Deduplication.** The corpus repeats sentences thousands of times over. Without
      this, a handful of corrupt rows can outvote thousands of correct ones -- the
      observed failure was یہ -> "ki" winning 21,089 to 2,372 on the strength of just
      four distinct (and visibly mis-transcribed) sentences. Each distinct pair votes once.
    * **Initial-sound agreement.** A spelling whose first letter cannot open the Urdu
      word is a misalignment, not a spelling variant, so it is discarded.
    """
    from datasets import load_dataset

    limit = config['translit_map_pairs']
    if verbose:
        print(f"Mining an Urdu -> Roman Urdu word map from {config['translit_dataset_id']}"
              f"{f' (first {limit:,} pairs)' if limit else ''}...")

    ds = load_dataset(config['translit_dataset_id'], split='train')
    if limit:
        ds = ds.select(range(min(limit, len(ds))))

    variants = defaultdict(Counter)
    used = skipped = duplicates = 0
    # Hashes rather than the strings themselves, to keep the set small on 2M+ rows
    seen = set()
    # Reading whole columns is far faster than a dict lookup per row
    urdu_column = ds['Urdu text']
    roman_column = ds['Roman-Urdu text']

    for index, (urdu_text, roman_text) in enumerate(zip(urdu_column, roman_column)):
        if not urdu_text or not roman_text:
            continue
        fingerprint = hash((urdu_text, roman_text))
        if fingerprint in seen:
            duplicates += 1
            continue
        seen.add(fingerprint)

        urdu_words = normalize_urdu(urdu_text).split()
        roman_words = roman_text.split()
        # Unequal counts mean a word was split or merged; no reliable alignment
        if len(urdu_words) != len(roman_words):
            skipped += 1
            continue
        used += 1
        for urdu_word, roman_word in zip(urdu_words, roman_words):
            # Strip punctuation off both sides so "ہیں?" / "hain?" still teaches us
            # the ہیں -> hain pair
            urdu_key = _urdu_core(urdu_word)
            roman_value = _roman_core(roman_word)
            if urdu_key and roman_value:
                variants[urdu_key][roman_value] += 1
        if verbose and (index + 1) % 500_000 == 0:
            print(f"  {index + 1:,} pairs scanned, {len(variants):,} distinct Urdu words")

    # Pick the most frequent spelling that is phonetically plausible. A word whose
    # every candidate fails is left out entirely, so the character fallback handles it.
    word_map = {}
    rejected = 0
    for word, spellings in variants.items():
        if sum(spellings.values()) < config['min_token_freq']:
            continue
        for spelling, _count in spellings.most_common():
            if _initial_sound_matches(word, spelling):
                word_map[word] = spelling
                break
        else:
            rejected += 1

    if verbose:
        print(f"Word map: {len(word_map):,} entries from {used:,} distinct aligned pairs")
        print(f"  dropped {duplicates:,} duplicate rows, {skipped:,} on unequal word counts, "
              f"{rejected:,} words with no plausible spelling")
    return word_map

def get_transliterator(config, verbose: bool = True) -> RomanUrduTransliterator:
    """Load the cached word map, mining and saving it on first use."""
    map_path = Path(config['translit_map_file'])
    if map_path.exists():
        with map_path.open(encoding='utf-8') as handle:
            word_map = json.load(handle)
        if verbose:
            print(f"Loaded {len(word_map):,}-entry transliteration map from {map_path}")
    else:
        word_map = build_word_map(config, verbose)
        with map_path.open('w', encoding='utf-8') as handle:
            json.dump(word_map, handle, ensure_ascii=False)
        if verbose:
            print(f"Saved transliteration map to {map_path}")
    return RomanUrduTransliterator(word_map)

# ---------------------------------------------------------------------------
# Corpus transform
# ---------------------------------------------------------------------------

class RomanizeTarget:
    """Rewrites the Urdu side of a `translation` record in Roman Urdu.

    A class rather than a closure so `datasets.map(..., num_proc=N)` can pickle it.
    """

    def __init__(self, config, transliterator: RomanUrduTransliterator):
        self.lang_src = config['lang_src']
        self.lang_tgt = config['lang_tgt']
        self.normalize = config['normalize_urdu']
        self.transliterator = transliterator

    def __call__(self, record):
        translation = record['translation']
        target = translation[self.lang_tgt]
        if self.normalize:
            target = normalize_urdu(target)
        return {'translation': {
            self.lang_src: translation[self.lang_src].strip(),
            self.lang_tgt: self.transliterator.transliterate(target),
        }}

if __name__ == '__main__':
    # Quick manual check:  python urdu.py "آپ کیسے ہیں؟"
    from config import get_config

    config = get_config()
    transliterator = get_transliterator(config)
    samples = sys.argv[1:] or [
        'آپ کیسے ہیں؟',
        'کتاب میز پر ہے۔',
        'مجھے پاکستان بہت پسند ہے',
        'میرا نام احمد ہے اور میں لاہور میں رہتا ہوں۔',
        'یہ 25 سال پرانی بات ہے، کیا آپ کو یاد ہے؟',
    ]
    for sample in samples:
        normalized = normalize_urdu(sample)
        print(f"\n  urdu:  {sample}")
        print(f"  roman: {transliterator.transliterate(normalized)}")
    print(f"\nmap coverage on these samples: {transliterator.coverage:.1%}")
