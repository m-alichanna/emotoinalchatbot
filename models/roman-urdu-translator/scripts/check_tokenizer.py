#!/usr/bin/env python3
"""Generate tokenizer test cases from the Rust implementation.

    python scripts/check_tokenizer.py
    node scripts/check_tokenizer.mjs

Writes scripts/.tokenizer-cases.json: for each string, the ids the real
tokenizer produces and the text it decodes back to. The Node script then
encodes the same strings with the JS port and fails on any disagreement.

The corpus is deliberately awkward. A byte-level BPE port is easy to get
right on "hello world" and easy to get wrong on the things that actually
break it: leading and repeated whitespace, contractions, digits abutting
letters, punctuation runs, Arabic-script Urdu, emoji outside the basic
plane, and the special tokens.
"""

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / ".tokenizer-cases.json"

HAND_PICKED = [
    "",
    " ",
    "   ",
    "hello",
    " hello",
    "hello ",
    "Hello, world!",
    "wo larki bohat pyari hai",
    "mujhe kal subah jaldi uthna hai",
    "The weather in Edmonton is cold today",
    "I'm sure it's fine, don't you think? I'd say so.",
    "can't won't shouldn't they're we've I'll",
    "1234567890",
    "abc123def456",
    "Room 101 costs $45.99 (30% off!)",
    "a  b   c    d",
    "\ttabbed\tand\nnewlined\n",
    "punctuation!!!???...---___",
    "MiXeD CaSe WoRdS",
    "کیا تم میرے ساتھ چلو گے",
    "یہ لڑکی بہت پیاری ہے",
    "emoji 🙂 and 🇵🇰 flags and 👨‍👩‍👧‍👦 families",
    "accented café naïve résumé Zoë",
    "[UNK] [PAD] [SOS] [EOS] [2EN] [2UR]",
    "trailing spaces      ",
    "      leading spaces",
    "a" * 200,
    "the quick brown fox jumps over the lazy dog " * 4,
    "ChatGPT-4o, GPT‑4, and o1‑preview",
    "https://haseeb-arshad.me/projects?id=1&x=2",
    "e=mc^2 ∧ ∀x∈ℝ",
    "​zero​width​",
    "CRLF\r\nline\r\nends",
]

# Fragments recombined at random, so the check covers joins the hand-written
# list would not think of.
FRAGMENTS = [
    "wo", "larki", "bohat", "pyari", "hai", "mujhe", "kal", "subah", "jaldi",
    "the", "weather", "in", "Edmonton", "is", "cold", "today", "thesis",
    "!", "?", ".", ",", "'s", "-", "  ", "\n", "123", "42", "0.5",
    "کیا", "تم", "میرے", "🙂", "café", "[EOS]", "A", "z",
]


def main():
    tokenizer_path = ROOT / "web" / "model" / "tokenizer.json"
    if not tokenizer_path.exists():
        sys.exit(f"{tokenizer_path} is missing. Run scripts/export_onnx.py first.")

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    # Seeded, so a failure is reproducible rather than a different corpus
    # every run.
    rng = random.Random(20260809)
    texts = list(HAND_PICKED)
    for _ in range(2000):
        n = rng.randint(1, 12)
        joiner = rng.choice(["", " ", " ", " ", "  "])
        texts.append(joiner.join(rng.choice(FRAGMENTS) for _ in range(n)))

    cases = []
    for text in texts:
        encoding = tokenizer.encode(text)
        cases.append({
            "text": text,
            "ids": encoding.ids,
            "decoded": tokenizer.decode(encoding.ids),
        })

    OUT.write_text(json.dumps(cases), encoding="utf-8")
    print(f"wrote {len(cases)} cases to {OUT}")
    print("now run:  node scripts/check_tokenizer.mjs")


if __name__ == "__main__":
    sys.exit(main())
