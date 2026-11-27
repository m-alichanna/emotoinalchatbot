#!/usr/bin/env python3
"""Generate transliteration cases from the Python implementation.

    python scripts/check_urdu.py
    node scripts/check_urdu.mjs

Arabic-script Urdu never reaches the model directly: it is romanised first,
because the model only ever saw Roman Urdu. That step lives in urdu.py on
the Python side and web/urdu.js in the browser, and if the two disagree the
browser quietly translates a different sentence than the one that was typed.

This writes what the Python transliterator produces for a spread of inputs.
The Node script runs the same inputs through the JavaScript port and fails
on any difference.

The corpus covers the cases that actually break a port: words the mined map
has never seen (so the character fallback runs), attached punctuation,
Arabic-Indic digits, diacritics and zero-width marks that normalisation is
supposed to strip, mixed Urdu and Latin, and the variant codepoints that
encode the same sound.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent / ".urdu-cases.json"

CASES = [
    "",
    "کیا تم میرے ساتھ چلو گے",
    "یہ لڑکی بہت پیاری ہے",
    "وہ لڑکی بہت پیاری ہے",
    "مجھے کل صبح جلدی اٹھنا ہے",
    "کتاب میز پر ہے",
    "مجھے بھوک لگی ہے",
    "میں لاہور میں رہتا ہوں",
    "آپ کیسے ہیں؟",
    "ہیں?",
    "کیا؟ ہاں!",
    "یہ کتاب میری ہے۔",
    # digits, Arabic-Indic and ASCII
    "میرے پاس ٢٥ کتابیں ہیں",
    "میرے پاس 25 کتابیں ہیں",
    # diacritics and zero-width marks that normalisation should remove
    "مُجھے پانی چاہیے",
    "کِتاب",
    "یہ‌کتاب",
    # mixed scripts
    "Edmonton میں موسم سرد ہے",
    "hello دنیا world",
    "email: test@example.com اور یہ",
    # out-of-vocabulary, forcing the character fallback
    "ژرفنائےبحر",
    "قسطنطنیہ",
    "ٹھٹھہ",
    # variant codepoints for the same sound
    "کيا",
    "ہيں",
    # whitespace handling
    "   یہ    کتاب   ",
    "\tیہ\nکتاب\n",
    # no Urdu at all: must pass through untouched
    "wo larki bohat pyari hai",
    "The weather in Edmonton is cold today",
    "12345",
]


def main():
    from urdu import RomanUrduTransliterator, normalize_urdu, _URDU_RUN

    map_path = ROOT / "web" / "model" / "roman_urdu_map.json"
    if not map_path.exists():
        map_path = ROOT / "roman_urdu_map.json"
    word_map = json.loads(map_path.read_text(encoding="utf-8"))
    engine = RomanUrduTransliterator(word_map)

    out = []
    for text in CASES:
        normalized = normalize_urdu(text)
        out.append({
            "text": text,
            "hasUrdu": bool(_URDU_RUN.search(text)),
            "normalized": normalized,
            "romanised": engine.transliterate(normalized),
        })

    OUT.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(out)} cases to {OUT}")
    print(f"map coverage on these: {engine.coverage:.0%}")
    print("now run:  node scripts/check_urdu.mjs")


if __name__ == "__main__":
    sys.exit(main())
