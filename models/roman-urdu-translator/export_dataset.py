"""Package the filtered corpus as a redistributable Hugging Face dataset.

Publishing this is the point: there is no public English <-> Roman Urdu parallel corpus.
The ERUPD paper (arXiv 2412.17562) describes 75k such pairs but never released them, and
every Roman Urdu dataset on the Hub is either a sentiment corpus or an Urdu <-> Roman
Urdu transliteration set with no English side.

Only permissively licensed sources are exported. `Helsinki-NLP/opus-100` carries no
stated licence, so its pairs are used for local training but excluded here -- which
costs little, since that source measured ~85% Quran translation anyway.

    python export_dataset.py                 # write ./roman-urdu-parallel/
    python export_dataset.py --include-all   # include unlicensed sources (do NOT upload)

Uploading is deliberately a separate, manual step -- see the printed instructions.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from config import get_config
from corpus import LICENSES, build_corpus

CARD_TEMPLATE = """---
license: odc-by
task_categories:
  - translation
language:
  - en
  - ur
tags:
  - roman-urdu
  - urdu
  - machine-translation
  - parallel-corpus
pretty_name: English - Roman Urdu Parallel Corpus
size_categories:
  - {size_category}
configs:
  - config_name: default
    data_files:
      - split: train
        path: data/train-*.parquet
      - split: validation
        path: data/validation-*.parquet
---

# English &harr; Roman Urdu Parallel Corpus

{total:,} sentence pairs of English and **Roman Urdu** (Urdu written in Latin letters, as
it is typically typed in messaging), suitable for training translation models in either
direction.

```
english:    that girl is pretty
roman_urdu: wo larki pyari hai
```

## Why this exists

There was no public English &rarr; Roman Urdu parallel corpus. The
[ERUPD paper](https://huggingface.co/papers/2412.17562) describes 75,146 such pairs but
never released the data, and the Roman Urdu datasets on the Hub are sentiment corpora or
Urdu&harr;Roman-Urdu transliteration sets with no English side.

## How it was built

1. **Source.** English&harr;Urdu text from
   [HuggingFaceFW/finetranslations](https://huggingface.co/datasets/HuggingFaceFW/finetranslations)
   (`urd_Arab` and `urd_Latn`). Documents are sentence-split on both sides and kept only
   where the two sides yield the same number of sentences, so alignment is positional.
2. **Romanisation.** The Urdu-script side is transliterated to Roman Urdu with a
   {map_entries:,}-entry word map mined from
   [Mavkif/Roman-Urdu-Parl-split](https://huggingface.co/datasets/Mavkif/Roman-Urdu-Parl-split)
   (Apache-2.0), which records how Urdu speakers actually romanise words. Words the map
   does not cover fall back to a character table. `urd_Latn` pairs are already Roman
   Urdu and pass through untouched.
3. **Filtering.** Empty and untranslated pairs, implausible length ratios, wrong-script
   text, degenerate repetition and exact duplicates are removed. Scripture-register
   pairs are down-sampled to {scripture_pct:.0f}% so they cannot dominate the corpus.
4. **Alignment scoring.** Urdu-script pairs are scored with
   [LaBSE](https://huggingface.co/sentence-transformers/LaBSE) cosine similarity and
   dropped below {threshold}. Length rules cannot detect a pair that is fluent on both
   sides but says different things; this can.

## Fields

| Field | Description |
|---|---|
| `translation.en` | English sentence |
| `translation.ur` | Roman Urdu sentence (Latin script) |
| `alignment` | LaBSE cosine similarity, or `-1.0` where not applicable (pairs that were already Roman Urdu, which LaBSE cannot score) |
| `source` | Which source the pair came from |

## Composition

| Source | Pairs | Licence |
|---|---|---|
{source_table}

## Limitations

- **Romanisation is normalised.** The word map commits to one spelling per Urdu word, so
  the Roman Urdu here is more self-consistent than real human Roman Urdu, which varies
  freely (*hai* / *hy* / *hae*). Models trained on it will produce one canonical spelling.
- **The character fallback loses short vowels.** Urdu does not write them, so an
  unmapped word romanises approximately.
- **`urd_Latn` English is machine-translated** in the upstream dataset, not human-written.
- **Web-derived text.** An adult-content blocklist is applied, but the source is a web
  crawl and filtering is not exhaustive.
- Sentence alignment relies on equal sentence counts per document, which is a heuristic.

## Licence

ODC-BY, inherited from FineTranslations. The transliteration map is derived from
Roman-Urdu-Parl (Apache-2.0). Please attribute both upstream datasets alongside this one.
"""

def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='roman-urdu-parallel', help='output directory')
    parser.add_argument('--include-all', action='store_true',
                        help='include sources with no redistribution licence (local use only)')
    args = parser.parse_args(argv)

    config = get_config()
    corpus = build_corpus(config)

    publishable = {name for name, (_, _, ok) in LICENSES.items() if ok}
    if args.include_all:
        print("WARNING: including sources with no redistribution licence. Do not upload this.")
    else:
        before = {split: len(corpus[split]) for split in corpus}
        corpus = corpus.filter(lambda row: row['source'] in publishable)
        for split in corpus:
            dropped = before[split] - len(corpus[split])
            print(f"{split}: dropped {dropped:,} pair(s) from non-redistributable sources "
                  f"-> {len(corpus[split]):,}")

    out = Path(args.out)
    (out / 'data').mkdir(parents=True, exist_ok=True)
    for split in corpus:
        corpus[split].to_parquet(out / 'data' / f'{split}-00000-of-00001.parquet')

    total = sum(len(corpus[split]) for split in corpus)
    counts = Counter()
    for split in corpus:
        counts.update(corpus[split]['source'])

    rows = []
    for name, count in counts.most_common():
        repo, license_name, _ = LICENSES.get(name, ('?', '?', False))
        rows.append(f"| `{name}` ({repo}) | {count:,} | {license_name} |")

    map_path = Path(config['translit_map_file'])
    map_entries = len(json.loads(map_path.read_text(encoding='utf-8'))) if map_path.exists() else 0

    card = CARD_TEMPLATE.format(
        total=total,
        size_category='100K<n<1M' if total < 1_000_000 else '1M<n<10M',
        map_entries=map_entries,
        scripture_pct=100 * config['scripture_keep_fraction'],
        threshold=config['labse_threshold'],
        source_table="\n".join(rows),
    )
    (out / 'README.md').write_text(card, encoding='utf-8')

    print(f"\nWrote {total:,} pairs to {out}/")
    for path in sorted(out.rglob('*')):
        if path.is_file():
            print(f"  {path.relative_to(out)}  ({path.stat().st_size / 1e6:.1f} MB)")

    print("\nTo publish (this uploads publicly -- run it yourself when ready):")
    print(f"  huggingface-cli login")
    print(f"  huggingface-cli upload-large-folder <your-username>/roman-urdu-parallel \\")
    print(f"      {out} --repo-type=dataset")

if __name__ == '__main__':
    main(sys.argv[1:])
