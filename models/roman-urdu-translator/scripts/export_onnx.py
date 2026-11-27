#!/usr/bin/env python3
"""Export the model to ONNX so it can run in a browser, then check it still works.

    python scripts/export_onnx.py
    python scripts/export_onnx.py --no-quantize     # keep fp32, for debugging

Writes to web/model/:

    encoder.onnx    src ids + mask -> encoder memory
    decoder.onnx    memory + prefix -> logits for the NEXT token only
    tokenizer.json  copied from the export, read by the JS tokenizer
    meta.json       the ids and limits the page needs at runtime

Why two graphs rather than one. ONNX has no natural way to express "loop
until [EOS]" without wrapping the whole thing in a Loop op, which the web
runtime handles poorly and which makes the graph far harder to inspect when
it goes wrong. Two plain graphs and a `for` loop in JavaScript is the same
computation, is debuggable, and lets the encoder run exactly once.

Two decisions worth knowing about:

  1. The manual attention kernel is exported, not the fused one. Torch's
     scaled_dot_product_attention exports as a single op that onnxruntime-web
     does not implement everywhere; the manual path decomposes into matmul,
     softmax and where, which every backend has.

  2. The decoder returns logits for the last position only. Greedy decoding
     never looks at the others, and the projection head is 512x24k -- by far
     the most expensive layer in the model. Slicing before it rather than
     after turns that matmul from (T x 512) @ (512 x 24k) into
     (1 x 512) @ (512 x 24k), which at T=40 is a fortyfold saving on the
     single heaviest op, every step.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from model import build_transformer  # noqa: E402

EXPORT = ROOT / "export"
OUT = ROOT / "web" / "model"

# Opset 17 covers everything here (LayerNormalization included) and is
# comfortably within what onnxruntime-web supports.
OPSET = 17


def set_manual_attention(module: nn.Module):
    """Turn off the fused kernel everywhere. See the docstring."""
    for child in module.modules():
        if hasattr(child, "use_flash"):
            child.use_flash = False


class EncoderGraph(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, src_ids, src_mask):
        return self.model.encode(src_ids, src_mask)


class DecoderGraph(nn.Module):
    """One decoding step: everything decoded so far in, next-token logits out."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, memory, src_mask, tgt_ids, tgt_mask):
        hidden = self.model.decode(memory, src_mask, tgt_ids, tgt_mask)
        # Slice to the final position BEFORE the projection - that is the
        # whole point of this graph. See the module docstring.
        last = hidden[:, -1:, :]
        return self.model.project(last).squeeze(1)


def load_model():
    bundle = torch.load(EXPORT / "model.pt", map_location="cpu", weights_only=True)
    config = bundle["config"]

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(EXPORT / "tokenizer_joint.json"))
    vocab = tokenizer.get_vocab_size()

    model = build_transformer(
        vocab, vocab,
        config["seq_len"], config["seq_len"],
        d_model=config["d_model"],
        N=config["num_layers"],
        h=config["num_heads"],
        dropout=config["dropout"],
        d_ff=config["d_ff"],
        use_flash=False,
    )
    weights = {
        k: (v.float() if v.is_floating_point() else v)
        for k, v in bundle["model_state_dict"].items()
    }
    model.load_state_dict(weights)
    model.eval()
    set_manual_attention(model)
    return model, tokenizer, config


def causal(size):
    return torch.tril(torch.ones(1, 1, size, size, dtype=torch.int64))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-quantize", action="store_true")
    args = parser.parse_args()

    if not (EXPORT / "model.pt").exists():
        sys.exit(f"{EXPORT / 'model.pt'} is missing. Run export_model.py first.")

    OUT.mkdir(parents=True, exist_ok=True)
    model, tokenizer, config = load_model()
    print(f"loaded: d_model={config['d_model']} layers={config['num_layers']} "
          f"heads={config['num_heads']} seq_len={config['seq_len']}")

    src_len, tgt_len = 12, 5
    src_ids = torch.randint(5, 500, (1, src_len), dtype=torch.int64)
    src_mask = torch.ones(1, 1, 1, src_len, dtype=torch.int64)
    tgt_ids = torch.randint(5, 500, (1, tgt_len), dtype=torch.int64)
    tgt_mask = causal(tgt_len)

    # ── encoder ───────────────────────────────────────────────────────
    enc = EncoderGraph(model).eval()
    memory = enc(src_ids, src_mask)
    print(f"encoder out: {tuple(memory.shape)}")

    torch.onnx.export(
        enc, (src_ids, src_mask), str(OUT / "encoder.onnx"),
        input_names=["src_ids", "src_mask"], output_names=["memory"],
        dynamic_axes={
            "src_ids": {0: "batch", 1: "src_len"},
            "src_mask": {0: "batch", 3: "src_len"},
            "memory": {0: "batch", 1: "src_len"},
        },
        opset_version=OPSET, do_constant_folding=True, dynamo=False,
    )
    print("wrote encoder.onnx")

    # ── decoder ───────────────────────────────────────────────────────
    dec = DecoderGraph(model).eval()
    logits = dec(memory, src_mask, tgt_ids, tgt_mask)
    print(f"decoder out: {tuple(logits.shape)}  (vocab {logits.shape[-1]})")

    torch.onnx.export(
        dec, (memory, src_mask, tgt_ids, tgt_mask), str(OUT / "decoder.onnx"),
        input_names=["memory", "src_mask", "tgt_ids", "tgt_mask"],
        output_names=["logits"],
        dynamic_axes={
            "memory": {0: "batch", 1: "src_len"},
            "src_mask": {0: "batch", 3: "src_len"},
            "tgt_ids": {0: "batch", 1: "tgt_len"},
            "tgt_mask": {0: "batch", 2: "tgt_len", 3: "tgt_len"},
            "logits": {0: "batch"},
        },
        opset_version=OPSET, do_constant_folding=True, dynamo=False,
    )
    print("wrote decoder.onnx")

    # ── parity ────────────────────────────────────────────────────────
    import numpy as np
    import onnxruntime as ort

    def run(path, feeds):
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        return sess.run(None, feeds)[0]

    onnx_memory = run(OUT / "encoder.onnx",
                      {"src_ids": src_ids.numpy(), "src_mask": src_mask.numpy()})
    enc_err = float(np.abs(onnx_memory - memory.numpy()).max())

    onnx_logits = run(OUT / "decoder.onnx", {
        "memory": onnx_memory, "src_mask": src_mask.numpy(),
        "tgt_ids": tgt_ids.numpy(), "tgt_mask": tgt_mask.numpy(),
    })
    dec_err = float(np.abs(onnx_logits - logits.numpy()).max())

    print(f"\nmax abs difference vs PyTorch:  encoder {enc_err:.2e}  decoder {dec_err:.2e}")
    if max(enc_err, dec_err) > 1e-3:
        sys.exit("FAILED: ONNX output does not match PyTorch")
    print("parity ok")

    # ── quantise ──────────────────────────────────────────────────────
    if not args.no_quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        for name in ("encoder", "decoder"):
            src = OUT / f"{name}.onnx"
            dst = OUT / f"{name}.int8.onnx"
            # Dynamic quantisation: weights to int8, activations computed in
            # float at runtime. No calibration data needed, and for a
            # translation model the quality cost is small next to halving
            # what a visitor has to download.
            quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8)
            before, after = src.stat().st_size, dst.stat().st_size
            print(f"{name}: {before/1e6:6.1f} MB -> {after/1e6:6.1f} MB int8")

    # ── the files the page needs ──────────────────────────────────────
    shutil.copy(EXPORT / "tokenizer_joint.json", OUT / "tokenizer.json")
    if (EXPORT / "roman_urdu_map.json").exists():
        shutil.copy(EXPORT / "roman_urdu_map.json", OUT / "roman_urdu_map.json")

    # Arabic-script Urdu is romanised before it reaches the model, which only
    # ever saw Roman Urdu. The browser has to do the same thing, so the tables
    # that drive it are emitted here rather than transcribed into JavaScript:
    # the one table that did get hand-copied (the direction markers) came out
    # 68 entries short.
    import urdu as urdu_mod

    (OUT / "urdu.json").write_text(json.dumps({
        "range": urdu_mod._URDU_RANGE,
        "strip": urdu_mod._STRIP_PATTERN.pattern,
        # str.maketrans keys by codepoint; JS wants the character itself.
        "translate": {chr(k): v for k, v in urdu_mod._TRANSLATION_TABLE.items()},
        "fallback": {chr(k): v for k, v in urdu_mod._FALLBACK_TABLE.items()},
    }, ensure_ascii=False), encoding="utf-8")
    print(f"wrote urdu.json ({(OUT / 'urdu.json').stat().st_size / 1024:.1f} KB)")

    # The direction-detection word list ships in meta.json rather than being
    # transcribed into JavaScript. Hand-copying it produced a list that was
    # 68 words short and had 29 invented ones, which silently sent sentences
    # the wrong way; generated, it cannot drift from translate.py.
    from translate import ROMAN_URDU_MARKERS

    meta = {
        "sos": tokenizer.token_to_id("[SOS]"),
        "eos": tokenizer.token_to_id("[EOS]"),
        "pad": tokenizer.token_to_id("[PAD]"),
        "unk": tokenizer.token_to_id("[UNK]"),
        "seq_len": config["seq_len"],
        "max_new_tokens": config.get("val_max_new_tokens", 50),
        "vocab_size": tokenizer.get_vocab_size(),
        "d_model": config["d_model"],
        "roman_urdu_markers": sorted(ROMAN_URDU_MARKERS),
    }
    for tag in ("[EN]", "[UR]", "[2EN]", "[2UR]"):
        got = tokenizer.token_to_id(tag)
        if got is not None:
            meta.setdefault("direction_tokens", {})[tag] = got

    (OUT / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nwrote meta.json: {json.dumps(meta)}")
    print(f"\nall artefacts in {OUT}")


if __name__ == "__main__":
    sys.exit(main())
