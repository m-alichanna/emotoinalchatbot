---
title: English ↔ Roman Urdu
emoji: 🔤
colorFrom: gray
colorTo: red
sdk: static
app_file: index.html
pinned: false
license: mit
models:
  - hasyarshad/roman-urdu-translator
short_description: An 81M transformer running in your browser
---

# English ↔ Roman Urdu, in your browser

An 81M-parameter encoder–decoder transformer built from primitives in PyTorch
— multi-head attention, positional encoding, residual connections, layer norm,
the encoder and decoder stacks, the projection head — exported to ONNX,
quantised to int8, and run client-side with `onnxruntime-web`.

**There is no server.** The weights download once (~84 MB, then cached), and
every translation after that happens in your tab. Nothing you type is sent
anywhere.

Roman Urdu is Urdu written in English letters, which is how Urdu is actually
typed in messages. No public English–Roman Urdu parallel corpus existed, so
1.81M sentence pairs were built for this project. Both languages share one 24k
byte-level BPE vocabulary, because Roman Urdu is Latin script; a leading tag
tells the model which direction to emit, so one model does both.

| | |
|---|---|
| Parameters | 81M (`d_model` 512, 6+6 layers, 8 heads, `d_ff` 2048) |
| Corpus | 1.81M sentence pairs |
| BLEU (Tatoeba, held out) | 23.2 en→ur, 30.7 ur→en |
| Download | 32 MB encoder + 51 MB decoder, int8 |

## Is it still the same model?

Yes, and that is checked rather than assumed:

- `scripts/export_onnx.py` compares ONNX against PyTorch on a forward pass
  (max abs difference ~1e-5).
- `scripts/check_onnx.py` runs the full greedy decode and compares the output
  **strings**, because one flipped argmax early on changes the whole sentence.
  fp32 and int8 both reproduce PyTorch exactly on the test set.
- `scripts/check_tokenizer.py` + `check_tokenizer.mjs` encode 2,033 strings
  through both the Rust tokenizer and the JavaScript port — including Arabic
  script, emoji, contractions and whitespace runs — and fail on any
  disagreement.

## Links

- **Source:** <https://github.com/hasyarshad/roman-urdu-translator>
- **Weights:** <https://huggingface.co/hasyarshad/roman-urdu-translator>
- **This demo on my own site:** <https://haseeb-arshad.me/translator>
- **More work:** <https://haseeb-arshad.me>
