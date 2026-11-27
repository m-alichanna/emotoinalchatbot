#!/usr/bin/env python3
"""Translate real sentences through the ONNX graphs and compare with PyTorch.

    python scripts/check_onnx.py

Parity on a single forward pass is necessary but not sufficient. Greedy
decoding compounds: one argmax that flips near the start sends the rest of
the sentence somewhere else entirely, so a 1e-5 difference on logits can
still produce a different translation forty tokens later. This runs the
whole loop and compares the strings.

It is also the reference implementation for the JavaScript port. Whatever
this file does, web/translator.js has to do identically -- so the loop is
written plainly here rather than efficiently.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from translate import detect_target_language  # noqa: E402

MODEL_DIR = ROOT / "web" / "model"
EXPORT = ROOT / "export"

SENTENCES = [
    # Arabic-script Urdu, which has to be romanised before it reaches the
    # model. This path had no coverage at all until it turned out to be
    # broken in the browser, so it goes first now.
    ("کیا تم میرے ساتھ چلو گے", "auto"),
    ("یہ لڑکی بہت پیاری ہے", "auto"),
    ("مجھے بھوک لگی ہے", "auto"),
    ("آپ کیسے ہیں؟", "auto"),
    ("wo larki bohat pyari hai", "en"),
    ("mujhe kal subah jaldi uthna hai", "en"),
    ("kya tum mere saath chaloge", "en"),
    ("The weather in Edmonton is cold today", "ur"),
    ("I am working on my thesis", "ur"),
    ("the book is on the table", "ur"),
]


def greedy(enc_sess, dec_sess, tokenizer, meta, sentence, to, urdu=None):
    """The reference decode loop. Mirrored exactly by translator.js."""
    # Arabic script is romanised first and can only be heading to English,
    # exactly as serve.py and web/translator.js do it.
    if urdu is not None and urdu[2].search(sentence):
        sentence = urdu[0].transliterate(urdu[1](sentence))
        if to == "auto":
            to = "en"
    if to == "auto":
        to = detect_target_language(sentence)
    tag = meta["direction_tokens"]["[2EN]" if to == "en" else "[2UR]"]
    ids = tokenizer.encode(sentence).ids[: meta["seq_len"] - 2]
    src = np.array([[tag] + ids + [meta["eos"]]], dtype=np.int64)
    src_mask = np.ones((1, 1, 1, src.shape[1]), dtype=np.int64)

    memory = enc_sess.run(None, {"src_ids": src, "src_mask": src_mask})[0]

    out = [meta["sos"]]
    limit = min(meta["seq_len"], src.shape[1] + meta["max_new_tokens"])
    for _ in range(limit):
        tgt = np.array([out], dtype=np.int64)
        n = tgt.shape[1]
        # Causal mask: position i may attend to 0..i.
        tgt_mask = np.tril(np.ones((1, 1, n, n), dtype=np.int64))
        logits = dec_sess.run(None, {
            "memory": memory, "src_mask": src_mask,
            "tgt_ids": tgt, "tgt_mask": tgt_mask,
        })[0]
        nxt = int(np.argmax(logits[0]))
        if nxt == meta["eos"]:
            break
        out.append(nxt)

    return tokenizer.decode(out[1:])


def main():
    from tokenizers import Tokenizer

    meta = json.loads((MODEL_DIR / "meta.json").read_text(encoding="utf-8"))
    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))

    # ── reference: the real PyTorch path ─────────────────────────────
    import torch
    from serve import Translator

    # Same transliteration the browser does, so the comparison is like for like.
    from urdu import RomanUrduTransliterator, normalize_urdu, _URDU_RUN
    word_map = json.loads((MODEL_DIR / "roman_urdu_map.json").read_text(encoding="utf-8"))
    urdu = (RomanUrduTransliterator(word_map), normalize_urdu, _URDU_RUN)

    print("loading PyTorch reference...")
    engine = Translator(EXPORT, device="cpu")
    reference = {}
    for text, to in SENTENCES:
        started = time.perf_counter()
        reference[text] = engine.translate(text, to)
        print(f"  torch {time.perf_counter()-started:5.2f}s  {reference[text]}")
    del engine, torch

    # ── each ONNX variant ────────────────────────────────────────────
    results = {}
    for label, suffix in (("fp32", ""), ("int8", ".int8")):
        enc = MODEL_DIR / f"encoder{suffix}.onnx"
        dec = MODEL_DIR / f"decoder{suffix}.onnx"
        if not enc.exists():
            print(f"\n{label}: not built, skipping")
            continue

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        enc_sess = ort.InferenceSession(str(enc), opts, providers=["CPUExecutionProvider"])
        dec_sess = ort.InferenceSession(str(dec), opts, providers=["CPUExecutionProvider"])

        print(f"\n── {label} " + "─" * 50)
        agree = 0
        total_time = 0.0
        for text, to in SENTENCES:
            started = time.perf_counter()
            got = greedy(enc_sess, dec_sess, tokenizer, meta, text, to, urdu)
            elapsed = time.perf_counter() - started
            total_time += elapsed
            same = got.strip() == reference[text].strip()
            agree += same
            print(f"  {'SAME' if same else 'DIFF'} {elapsed:5.2f}s  {got}")
            if not same:
                print(f"        torch: {reference[text]}")
        results[label] = (agree, len(SENTENCES), total_time / len(SENTENCES))

    print("\n" + "=" * 60)
    for label, (agree, total, mean) in results.items():
        print(f"{label:5}  {agree}/{total} identical to PyTorch   mean {mean:.2f}s/sentence")

    if "int8" in results and results["int8"][0] < results["int8"][1]:
        print(
            "\nint8 changed some outputs. Differences are not automatically a\n"
            "failure -- read them above and judge whether they are still good\n"
            "translations, since quantisation shifts wording more often than it\n"
            "breaks meaning."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
