"""Building a well-aligned English <-> Roman Urdu corpus out of a noisy one.

The first model trained here reached 18.2 BLEU on opus-100's own validation split yet
produced "The balance (of the Records of the Truth)." for "kitaab maiz par hai"
("the book is on the table"). Diagnosis: opus-100 en-ur is 40.6% scripture register
(measured over 107,702 rows: Allah / thy / unto / Hereafter markers, against 1.1%
conversational). The model learned its training distribution faithfully; the
distribution was the problem.

There is no clean English <-> Urdu corpus large enough to train on instead -- the
professionally translated sets are 1k-4k sentences. So this module cleans the corpus we
have, in three stages, cheapest filter first:

1. **Rule filters** -- empty sides, untranslated copies, implausible length ratios,
   wrong-script text, degenerate repetition, exact duplicates.
2. **Register rebalancing** -- scripture-register pairs are kept, but down-sampled to
   `scripture_keep_fraction`. They are *well aligned*, so deleting them wastes good
   data; they simply must stop being 40% of what the model sees.
3. **Semantic alignment scoring** -- LaBSE cosine similarity between the two sides.
   Length rules cannot detect a pair that is fluent on both sides but says different
   things, which is the dominant failure in crawled and subtitle-derived bitext.
   Scoring happens on the *original Urdu script*, before romanisation, because that is
   what LaBSE was trained on; Roman Urdu is not one of its languages.

Only then is the surviving Urdu side romanised (see urdu.py). The result is cached to
disk, keyed by the filter settings, so training runs do not repeat this work.
"""

import hashlib
import json
import re
from pathlib import Path

from urdu import RomanizeTarget, get_transliterator, normalize_urdu

# ---------------------------------------------------------------------------
# Rule filters
# ---------------------------------------------------------------------------

_URDU_CHARS = re.compile('[؀-ۿ]')
_LATIN_CHARS = re.compile('[A-Za-z]')

# Markers of the scriptural register that dominates this corpus. Matched on the English
# side, which is the more reliable signal: the Urdu side of a Quran translation is not
# lexically distinctive, but archaic English ("thy", "unto", "hath") is.
SCRIPTURE_MARKERS = re.compile(
    r"\b(allah|lord|thy|thee|thou|unto|hath|doth|ye|believers?|disbeliever|"
    r"prophet|hereafter|verily|torment|revelation|qur'?an|messenger|"
    r"almighty|scripture|righteous|apostle|pharaoh|angels?|paradise|"
    r"hellfire|resurrection|sinners?|worshipp?ed?)\b",
    re.IGNORECASE,
)

# Quran translations are littered with explanatory inserts -- "(yani)", "(of the
# Records)". The model copied this habit, so pairs full of them are dropped outright.
_PARENTHETICAL = re.compile(r'\([^)]*\)')

def rule_reject(en: str, ur: str, config) -> str | None:
    """Return a rejection reason, or None to keep the pair.

    Returning the reason rather than a bool is what lets build_corpus report exactly
    which filter removed how much, instead of a single opaque survival number.
    """
    en, ur = en.strip(), ur.strip()
    if not en or not ur:
        return 'empty'
    if en == ur:
        return 'untranslated'  # the two sides are literally the same string

    en_words, ur_words = en.split(), ur.split()
    if len(en_words) < config['min_words'] or len(ur_words) < config['min_words']:
        return 'too_short'
    if len(en_words) > config['max_words'] or len(ur_words) > config['max_words']:
        return 'too_long'

    ratio = len(en_words) / len(ur_words)
    if not (config['min_length_ratio'] <= ratio <= config['max_length_ratio']):
        return 'length_ratio'

    # Each side has to actually be in the script it claims. A "translation" that left
    # the English in place, or that is mostly digits and punctuation, teaches nothing.
    if len(_URDU_CHARS.findall(ur)) < 0.5 * len(ur.replace(' ', '')):
        return 'target_not_urdu'
    if len(_LATIN_CHARS.findall(en)) < 0.5 * len(en.replace(' ', '')):
        return 'source_not_latin'

    # Degenerate repetition ("bohat bohat bohat ...") produces the babbling failure mode
    for words in (en_words, ur_words):
        if len(words) >= 4 and len(set(words)) <= len(words) / 3:
            return 'repetitive'

    # Heavy parenthetical glossing is the Quran-translation house style
    if len(_PARENTHETICAL.findall(en)) >= config['max_parentheticals']:
        return 'parenthetical_gloss'

    return None

def is_scripture(en: str) -> bool:
    """Whether the English side reads as scriptural register."""
    return bool(SCRIPTURE_MARKERS.search(en))

# ---------------------------------------------------------------------------
# Semantic alignment scoring
# ---------------------------------------------------------------------------

def score_alignment(en_texts, ur_texts, batch_size=256, verbose=True):
    """LaBSE cosine similarity for each (English, Urdu-script) pair.

    LaBSE puts translations of the same sentence close together in a shared space, so a
    low score means the two sides say different things -- exactly the misalignment that
    length-based rules cannot see. Returns a list of floats in [-1, 1].
    """
    import torch
    from sentence_transformers import SentenceTransformer

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if verbose:
        print(f"Scoring alignment with LaBSE on {device} ({len(en_texts):,} pairs)...")
    model = SentenceTransformer('sentence-transformers/LaBSE', device=device)

    encode = dict(batch_size=batch_size, convert_to_tensor=True,
                  normalize_embeddings=True, show_progress_bar=False)
    scores = []
    # Chunked so peak memory stays flat regardless of corpus size
    chunk = 20_000
    for start in range(0, len(en_texts), chunk):
        stop = min(start + chunk, len(en_texts))
        en_emb = model.encode(en_texts[start:stop], **encode)
        ur_emb = model.encode(ur_texts[start:stop], **encode)
        # Embeddings are unit length, so the dot product is the cosine
        scores.extend((en_emb * ur_emb).sum(dim=1).cpu().tolist())
        if verbose:
            print(f"  scored {stop:,}/{len(en_texts):,}")
    del model
    torch.cuda.empty_cache()
    return scores

def describe_scores(scores):
    """Percentile summary, so a threshold can be chosen from evidence."""
    ordered = sorted(scores)
    def pct(p):
        return ordered[min(len(ordered) - 1, int(p * len(ordered)))]
    return {f'p{int(p * 100)}': round(pct(p), 3) for p in (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.95)}

# ---------------------------------------------------------------------------
# FineTranslations: a domain-diverse source
# ---------------------------------------------------------------------------

# opus-100 en-ur turned out to be ~85% Quran translation (measured with a LaBSE
# centroid calibrated to a 5% false-positive rate on Tatoeba's everyday sentences).
# FineTranslations is web text -- geography, history, health, forums -- so it supplies
# the everyday register opus-100 simply does not contain.

# Split on terminal punctuation *and* on newlines: these documents contain headings
# with no closing punctuation, which otherwise glue onto the following paragraph and
# produce 1,500-word "sentences".
# Provenance and licence of every source, so the exported dataset can be limited to
# material that may legally be redistributed. opus-100 carries no stated licence, which
# is why it is trained on locally but never published.
LICENSES = {
    'finetranslations_arab': ('HuggingFaceFW/finetranslations', 'ODC-BY', True),
    'finetranslations_latn': ('HuggingFaceFW/finetranslations', 'ODC-BY', True),
    'opus100': ('Helsinki-NLP/opus-100', 'unknown', False),
}

_SENTENCE_BREAK = re.compile(r'(?<=[.!?۔؟])\s+|\n+')

# Roman Urdu web forums include adult material; row 0 of urd_Latn is incest fiction.
_BLOCKLIST = re.compile(
    r'\b(incest|porn|xxx|sex stories|nude|fuck|escort|viagra|casino|penis|vagina)\b',
    re.IGNORECASE,
)

def _split_sentences(text: str) -> list[str]:
    """Split a paragraph into sentences on terminal punctuation."""
    return [part.strip() for part in _SENTENCE_BREAK.split(text.strip()) if part.strip()]

def load_finetranslations(config, language: str, max_docs: int, verbose=True):
    """Stream FineTranslations and explode documents into aligned sentence pairs.

    `og_full_text` is the original (Urdu, either script) and `translated_text` is its
    English translation, so alignment is tight by construction -- the two are the same
    text, not two independently mined sentences.

    Documents are paragraph-sized, which makes for very long targets, so both sides are
    sentence-split and kept only when the two sides produce the same number of
    sentences. That is the same positional-alignment argument used for the
    transliteration map: equal counts mean the i-th sentences correspond.

    Returns a list of (english, urdu) tuples.
    """
    from datasets import load_dataset

    if verbose:
        print(f"Streaming {config['finetranslations_id']} [{language}], up to {max_docs:,} docs...")
    stream = load_dataset(config['finetranslations_id'], language, split='train', streaming=True)

    pairs = []
    docs = kept_docs = blocked = mismatched = 0
    for row in stream:
        docs += 1
        if docs > max_docs:
            break
        urdu_doc, english_doc = row.get('og_full_text') or '', row.get('translated_text') or ''
        if not urdu_doc or not english_doc:
            continue
        if _BLOCKLIST.search(english_doc) or _BLOCKLIST.search(urdu_doc):
            blocked += 1
            continue
        urdu_sentences = _split_sentences(urdu_doc)
        english_sentences = _split_sentences(english_doc)
        if len(urdu_sentences) != len(english_sentences):
            mismatched += 1
            continue
        kept_docs += 1
        pairs.extend(zip(english_sentences, urdu_sentences))
        if verbose and docs % 50_000 == 0:
            print(f"  {docs:,} docs -> {len(pairs):,} sentence pairs")

    if verbose:
        print(f"  {language}: {docs - 1:,} docs -> {len(pairs):,} sentence pairs "
              f"({kept_docs:,} usable, {mismatched:,} sentence-count mismatch, {blocked:,} blocked)")
    return pairs

def load_opus100_pairs(config, split, verbose=True):
    """opus-100 pairs as (english, urdu) tuples. Kept as a supplementary source."""
    from datasets import load_dataset

    raw = load_dataset(config['dataset_id'], f"{config['lang_src']}-{config['lang_tgt']}", split=split)
    pairs = [(t[config['lang_src']], t[config['lang_tgt']]) for t in raw['translation']]
    if verbose:
        print(f"opus-100 {split}: {len(pairs):,} pairs")
    return pairs

# ---------------------------------------------------------------------------
# Corpus assembly
# ---------------------------------------------------------------------------

def _cache_key(config) -> str:
    """Short hash of every setting that changes the corpus contents."""
    relevant = {key: config[key] for key in (
        'dataset_id', 'lang_src', 'lang_tgt', 'min_words', 'max_words',
        'min_length_ratio', 'max_length_ratio', 'max_parentheticals',
        'scripture_keep_fraction', 'labse_filter', 'labse_threshold',
        'normalize_urdu', 'translit_map_pairs', 'seed',
    )}
    digest = hashlib.sha1(json.dumps(relevant, sort_keys=True).encode()).hexdigest()
    return digest[:10]

def load_published_corpus(config, verbose=True):
    """Load the already-built corpus from `corpus_dir`, if it is present.

    This is the cheap path, and the one that matters for reproducibility: the exported
    dataset is the durable artifact, so training should be able to read it directly
    rather than re-deriving the corpus from three upstream sources every time. Rebuilding
    needs ~40 minutes, several GB of downloads and a GPU for the LaBSE pass; this needs
    a few seconds and nothing else.

    Note it contains only the redistributable sources, so it is ~213k pairs smaller than
    the corpus the shipped checkpoint was trained on. That is the intended trade: the
    published dataset and any model trained from it are then fully reproducible.
    """
    from datasets import load_dataset

    root = Path(config['corpus_dir'])
    files = {split: sorted(str(p) for p in (root / 'data').glob(f'{split}-*.parquet'))
             for split in ('train', 'validation')}
    if not all(files.values()):
        return None

    corpus = load_dataset('parquet', data_files=files)
    if verbose:
        print(f"Loaded the published corpus from {root}: "
              + ", ".join(f"{name} {len(split):,}" for name, split in corpus.items()))
    return corpus

def build_corpus(config, verbose=True):
    """Return a filtered, romanised DatasetDict with 'train' and 'validation' splits.

    Sources are combined, filtered as one pool, then split. Holding validation out of
    the *filtered* pool means val loss measures the distribution actually being learned;
    opus-100's own validation split is ~85% scripture and half misaligned, so it cannot
    serve that purpose. The honest quality signal is `load_benchmark` (Tatoeba) instead.

    Cached on disk under `corpus_cache/<hash>`; delete that directory (or change any
    filter setting) to force a rebuild.
    """
    import random

    import datasets
    from datasets import Dataset, DatasetDict, load_from_disk

    # Cheapest source first: the published dataset, then the local build cache, then a
    # full rebuild from upstream.
    published = load_published_corpus(config, verbose)
    if published is not None:
        return published

    cache_dir = Path(config['corpus_cache']) / _cache_key(config)
    if cache_dir.exists():
        if verbose:
            print(f"Loading filtered corpus from {cache_dir}")
        return load_from_disk(str(cache_dir))

    datasets.disable_progress_bars()
    transliterator = get_transliterator(config, verbose=verbose)
    romanize = RomanizeTarget(config, transliterator)

    # Urdu-script pairs need romanising and can be LaBSE-scored. Pairs that are already
    # Roman Urdu cannot: LaBSE has never seen Roman Urdu, so its scores there would be
    # noise. Their alignment is sound by construction anyway -- the English side is a
    # translation of that exact text, not an independently mined sentence.
    # Each pair carries the name of the source it came from. That is what lets the
    # exported dataset include only permissively licensed material (see LICENSES) while
    # the local training run still uses everything available.
    arabic_pairs, roman_pairs = [], []
    sources = config['sources']
    if 'finetranslations_arab' in sources:
        arabic_pairs += [(en, ur, 'finetranslations_arab') for en, ur
                         in load_finetranslations(config, 'urd_Arab', config['ft_arab_max_docs'], verbose)]
    if 'opus100' in sources:
        arabic_pairs += [(en, ur, 'opus100') for en, ur
                         in load_opus100_pairs(config, 'train', verbose)]
    if 'finetranslations_latn' in sources:
        roman_pairs += [(en, ur, 'finetranslations_latn') for en, ur
                        in load_finetranslations(config, 'urd_Latn', config['ft_latn_max_docs'], verbose)]

    records = _filter_pairs(arabic_pairs, roman_pairs, config, romanize, verbose)

    # Shuffle before splitting, so validation is not one source's tail
    rng = random.Random(config['seed'])
    rng.shuffle(records)
    val_size = min(config['val_pairs'], len(records) // 10)
    corpus = DatasetDict({
        'train': Dataset.from_list(records[val_size:]),
        'validation': Dataset.from_list(records[:val_size]),
    })
    if verbose:
        print(f"\nFinal corpus: {len(corpus['train']):,} train / {len(corpus['validation']):,} validation")

    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    corpus.save_to_disk(str(cache_dir))
    if verbose:
        print(f"Cached filtered corpus to {cache_dir}")
    return corpus

def _filter_pairs(arabic_pairs, roman_pairs, config, romanize, verbose):
    """Run the filter stages and return a list of records ready for Dataset.from_list."""
    import random

    lang_src, lang_tgt = config['lang_src'], config['lang_tgt']
    total = len(arabic_pairs) + len(roman_pairs)
    rejections = {}

    def note(reason):
        rejections[reason] = rejections.get(reason, 0) + 1

    # --- stage 1: rules + exact dedup, across all sources together ---
    seen = set()
    kept_arabic, kept_roman = [], []
    # Roman Urdu is Latin script, so the "target must be Urdu script" rule cannot apply
    # to it; those pairs get their own near-identical rule set instead.
    for pairs, bucket, check in ((arabic_pairs, kept_arabic, rule_reject),
                                 (roman_pairs, kept_roman, _rule_reject_roman)):
        for en, ur, source in pairs:
            reason = check(en, ur, config)
            if reason is None:
                fingerprint = hash((en.strip().lower(), ur.strip().lower()))
                if fingerprint in seen:
                    reason = 'duplicate'
                else:
                    seen.add(fingerprint)
            if reason:
                note(reason)
            else:
                bucket.append((en.strip(), ur.strip(), source))

    # --- stage 2: down-sample the scriptural register ---
    rng = random.Random(config['seed'])
    fraction = config['scripture_keep_fraction']
    scripture_total = 0

    def rebalance(bucket):
        nonlocal scripture_total
        out = []
        for en, ur, source in bucket:
            if is_scripture(en):
                scripture_total += 1
                if rng.random() > fraction:
                    note('scripture_downsampled')
                    continue
            out.append((en, ur, source))
        return out

    kept_arabic, kept_roman = rebalance(kept_arabic), rebalance(kept_roman)

    # --- stage 3: LaBSE semantic alignment (Urdu-script pairs only) ---
    scored = []
    if config['labse_filter'] and kept_arabic:
        scores = score_alignment(
            [en for en, _, _ in kept_arabic],
            [normalize_urdu(ur) for _, ur, _ in kept_arabic],
            verbose=verbose,
        )
        if verbose:
            print(f"  LaBSE cosine percentiles: {describe_scores(scores)}")
        threshold = config['labse_threshold']
        for (en, ur, source), score in zip(kept_arabic, scores):
            if score >= threshold:
                scored.append((en, ur, source, score))
            else:
                note('labse_misaligned')
    else:
        scored = [(en, ur, source, None) for en, ur, source in kept_arabic]

    # --- romanise the Urdu-script survivors; Roman pairs pass straight through ---
    # alignment is -1 where LaBSE could not be applied (already-Roman pairs), so the
    # column is never silently confused with a genuine low score.
    records = []
    for en, ur, source, score in scored:
        pair = romanize({'translation': {lang_src: en, lang_tgt: ur}})['translation']
        records.append({'translation': pair, 'alignment': score if score is not None else -1.0,
                        'source': source})
    for en, ur, source in kept_roman:
        records.append({'translation': {lang_src: en, lang_tgt: ur}, 'alignment': -1.0,
                        'source': source})

    if verbose:
        print(f"\nfiltering: {total:,} -> {len(records):,} pairs "
              f"({100 * len(records) / max(1, total):.1f}% kept)")
        for reason, count in sorted(rejections.items(), key=lambda kv: -kv[1]):
            print(f"    -{count:>8,}  {reason}")
        if scripture_total:
            print(f"    (scripture register was {100 * scripture_total / max(1, total):.1f}% of the "
                  f"{total:,} incoming pairs; {fraction:.0%} of those were kept)")
    return records

def _rule_reject_roman(en: str, ur: str, config) -> str | None:
    """Rule filters for pairs whose Urdu side is already Roman (Latin) script."""
    en, ur = en.strip(), ur.strip()
    if not en or not ur:
        return 'empty'
    if en.lower() == ur.lower():
        return 'untranslated'
    en_words, ur_words = en.split(), ur.split()
    if len(en_words) < config['min_words'] or len(ur_words) < config['min_words']:
        return 'too_short'
    if len(en_words) > config['max_words'] or len(ur_words) > config['max_words']:
        return 'too_long'
    ratio = len(en_words) / len(ur_words)
    if not (config['min_length_ratio'] <= ratio <= config['max_length_ratio']):
        return 'length_ratio'
    # Both sides are Latin here, so the only script check worth making is that the
    # Urdu side is not simply English text repeated in a different sentence.
    if len(_LATIN_CHARS.findall(ur)) < 0.5 * len(ur.replace(' ', '')):
        return 'target_not_latin'
    for words in (en_words, ur_words):
        if len(words) >= 4 and len(set(words)) <= len(words) / 3:
            return 'repetitive'
    return None

# ---------------------------------------------------------------------------
# Clean held-out benchmark
# ---------------------------------------------------------------------------

def load_benchmark(config, verbose=True):
    """Tatoeba urd-eng: 1,000 human-written everyday sentence pairs, romanised.

    Held out entirely from training and used as an honest quality signal. opus-100's own
    validation split shares its domain skew and noise, so a good score there says little
    about the conversational sentences this model is actually meant to handle.
    """
    from datasets import Dataset, load_dataset

    try:
        raw = load_dataset(config['benchmark_id'], config['benchmark_config'], split='test')
    except Exception as error:  # offline, renamed, or gated -- not worth failing a run over
        if verbose:
            print(f"Benchmark unavailable ({type(error).__name__}), skipping: {str(error)[:90]}")
        return None

    transliterator = get_transliterator(config, verbose=False)
    romanize = RomanizeTarget(config, transliterator)
    records = []
    for row in raw:
        # sentence1 is Urdu, sentence2 is English, both with trailing newlines
        urdu, english = row['sentence1'].strip(), row['sentence2'].strip()
        if not urdu or not english:
            continue
        record = romanize({'translation': {config['lang_src']: english, config['lang_tgt']: urdu}})
        records.append(record['translation'])
    if verbose:
        print(f"Benchmark: {len(records):,} clean pairs from {config['benchmark_id']}")
    return Dataset.from_dict({'translation': records})

if __name__ == '__main__':
    # Build and report the corpus without training:  python corpus.py
    from config import get_config

    config = get_config()
    corpus = build_corpus(config)
    print()
    print(corpus)
    for split in corpus:
        print(f"\n--- {split} samples ---")
        for record in corpus[split].select(range(min(5, len(corpus[split])))):
            pair = record['translation']
            print(f"  EN: {pair[config['lang_src']]}")
            print(f"  RU: {pair[config['lang_tgt']]}")
    load_benchmark(config)
