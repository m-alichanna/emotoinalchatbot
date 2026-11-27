"""Translate using the exported artifact.

Deliberately separate from translate.py. That script is a development tool: it
reads config.py and reaches into the training weights directory. This one loads
`export/`, which carries its own config and its own tokenizer and nothing else,
so it is what you run to check an export before publishing it.

    python serve.py "wo larki pyari ha"      # one sentence
    python serve.py --interactive            # a REPL

It is also the reference the ONNX check measures against: scripts/check_onnx.py
imports Translator from here and compares its output, string for string, with
what the browser build produces.

Runtime dependencies are only torch and tokenizers.
"""

import json
import sys
from pathlib import Path

import torch

from dataset import DIRECTION_TOKENS
from model import build_transformer
from translate import decode_tokens, detect_target_language, encode_source, greedy_decode

DEFAULT_EXPORT = Path(__file__).parent / 'export'

class Translator:
    """A loaded model, ready to translate. Load once, call many times."""

    def __init__(self, export_dir=DEFAULT_EXPORT, device=None):
        export_dir = Path(export_dir)
        model_path = export_dir / 'model.pt'
        tokenizer_path = export_dir / 'tokenizer_joint.json'
        for path in (model_path, tokenizer_path):
            if not path.exists():
                raise FileNotFoundError(f"{path} is missing. Run `python export_model.py` first.")

        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))

        from tokenizers import Tokenizer
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))

        bundle = torch.load(model_path, map_location='cpu', weights_only=True)
        self.config = bundle['config']
        vocab_size = self.tokenizer.get_vocab_size()
        self.model = build_transformer(
            vocab_size, vocab_size,
            self.config['seq_len'], self.config['seq_len'],
            d_model=self.config['d_model'],
            N=self.config['num_layers'],
            h=self.config['num_heads'],
            dropout=self.config['dropout'],
            d_ff=self.config['d_ff'],
            use_flash=self.config['use_flash_attention'],
        )
        # The export stores fp16 weights purely to halve the file size. Inference runs
        # in fp32: several ops have no fp16 CPU kernel, and at 81M parameters the memory
        # saved is irrelevant next to the risk of a dtype mismatch at serving time.
        weights = {k: (v.float() if v.is_floating_point() else v)
                   for k, v in bundle['model_state_dict'].items()}
        self.model.load_state_dict(weights)
        self.model.to(self.device).eval()

        # Arabic-script input is romanised before translating; the map is optional
        self.transliterator = None
        if (export_dir / 'roman_urdu_map.json').exists():
            from urdu import RomanUrduTransliterator
            with (export_dir / 'roman_urdu_map.json').open(encoding='utf-8') as handle:
                self.transliterator = RomanUrduTransliterator(json.load(handle))

    @torch.no_grad()
    def translate(self, sentence: str, to: str = 'auto') -> str:
        """Translate one sentence. `to` is 'en', 'ur', or 'auto' to detect."""
        sentence = str(sentence).strip()
        if not sentence:
            return ''

        # Accept Arabic-script Urdu by romanising it first: the model only ever saw
        # Roman Urdu, so raw Urdu script would be out of distribution.
        from urdu import _URDU_RUN, normalize_urdu
        if self.transliterator is not None and _URDU_RUN.search(sentence):
            sentence = self.transliterator.transliterate(normalize_urdu(sentence))
            to = 'en' if to == 'auto' else to
        if to == 'auto':
            to = detect_target_language(sentence)

        source, source_mask = encode_source(
            sentence, self.tokenizer, to, self.config['seq_len'], self.device)
        max_len = min(self.config['seq_len'],
                      source.size(1) + self.config['val_max_new_tokens'])
        ids = greedy_decode(self.model, source, source_mask, self.tokenizer, max_len, self.device)
        return decode_tokens(self.tokenizer, ids[0])

_INSTANCE = None

def translator(export_dir=DEFAULT_EXPORT):
    """Process-wide singleton: loading 81M parameters twice is pure waste."""
    global _INSTANCE
    if _INSTANCE is None:
        _INSTANCE = Translator(export_dir)
    return _INSTANCE

def main(argv):
    export_dir = DEFAULT_EXPORT
    if '--export-dir' in argv:
        index = argv.index('--export-dir')
        export_dir = Path(argv[index + 1])
        del argv[index:index + 2]

    to = 'auto'
    if '--to' in argv:
        index = argv.index('--to')
        to = argv[index + 1]
        del argv[index:index + 2]
        if to not in ('en', 'ur', 'auto'):
            raise ValueError("--to must be 'en', 'ur' or 'auto'")


    engine = translator(export_dir)

    if '--interactive' in argv:
        print(f"Ready on {engine.device}. Type English or Roman Urdu; Ctrl-D to exit.", flush=True)
        while True:
            try:
                line = input("\n> ").strip()
            except EOFError:
                break
            if line in ('quit', 'exit'):
                break
            if line:
                print(engine.translate(line, to))
        return

    sentence = ' '.join(argv)
    if not sentence:
        return print(__doc__)
    print(engine.translate(sentence, to))

if __name__ == '__main__':
    try:
        main(sys.argv[1:])
    except (FileNotFoundError, ValueError) as error:
        sys.exit(f"Error: {error}")
    except KeyboardInterrupt:
        pass
