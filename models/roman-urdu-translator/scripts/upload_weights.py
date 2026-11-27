#!/usr/bin/env python3
"""Push the exported inference artifact to the Hugging Face Hub.

    pip install huggingface_hub
    python scripts/upload_weights.py --token hf_xxx

The token comes from https://huggingface.co/settings/tokens and needs write
access. Three ways to supply it, in the order this script looks:

    --token hf_xxx           one-off, and it lands in your shell history
    HF_TOKEN=hf_xxx          the environment variable the Hub library reads
    hf auth login            the CLI, if you would rather store it on disk

The CLI is listed last on purpose. It only exists inside whichever
environment pip installed it into, so on Windows it is "not found" from any
shell where that venv is not activated -- while HF_TOKEN works everywhere
and needs nothing on PATH.

Only `export/` goes up: model.pt, the tokenizer, the transliteration map and
export_info.json. That is everything `serve.py` loads and nothing else --
around 165 MB.

The training checkpoints in *_weights/ are deliberately left behind. Each is
973 MB because it carries optimizer state for resuming a run, which is of no
use to anyone downloading this to translate a sentence. Pass --checkpoints
if you want them up there anyway for reproducibility.
"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPO = "hasyarshad/roman-urdu-translator"

CARD = """---
license: mit
language:
  - en
  - ur
pipeline_tag: translation
tags:
  - translation
  - roman-urdu
  - transformer
  - from-scratch
---

# English ↔ Roman Urdu

The trained weights for an 81M-parameter encoder–decoder transformer written
from primitives in PyTorch — no `nn.Transformer`, no `AutoModel`, no training
framework.

Roman Urdu is Urdu written in English letters, which is how Urdu is actually
typed in messages. One model translates both directions and detects which one
is wanted from the input.

| | |
|---|---|
| Parameters | 81M (`d_model` 512, 6+6 layers, 8 heads, `d_ff` 2048) |
| Vocabulary | 24k joint byte-level BPE, shared by both languages |
| Corpus | 1.81M sentence pairs, built for this project |
| Training | 30 epochs; checkpoint chosen on validation loss |
| BLEU (Tatoeba, held out) | 23.2 en→ur, 30.7 ur→en |
| Weights | fp16 on disk, fp32 at inference |

- **Code:** <https://github.com/hasyarshad/roman-urdu-translator>
- **Demo:** <https://haseeb-arshad.me/translator>
- **Space:** <https://huggingface.co/spaces/hasyarshad/roman-urdu-translator>

## Use

```bash
pip install torch tokenizers huggingface_hub
git clone https://github.com/hasyarshad/roman-urdu-translator.git
cd roman-urdu-translator
python -c "from huggingface_hub import snapshot_download; \\
snapshot_download('{repo}', local_dir='export')"
python serve.py "wo larki pyari ha"
```

## Files

| File | What it is |
|---|---|
| `model.pt` | fp16 weights plus the config needed to rebuild the architecture |
| `tokenizer_joint.json` | the joint byte-level BPE tokenizer |
| `roman_urdu_map.json` | transliteration map, so Arabic-script input is romanised first |
| `export_info.json` | source checkpoint, epoch, validation loss, parameter count |
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--private", action="store_true")
    parser.add_argument(
        "--token",
        default=os.environ.get("HF_TOKEN"),
        help="write token; defaults to $HF_TOKEN, then to a stored login",
    )
    parser.add_argument(
        "--checkpoints",
        action="store_true",
        help="also upload the 973 MB training checkpoints",
    )
    args = parser.parse_args()

    try:
        from huggingface_hub import HfApi
    except ImportError:
        sys.exit("huggingface_hub is not installed:  pip install huggingface_hub")

    export = ROOT / "export"
    if not (export / "model.pt").exists():
        sys.exit(
            f"{export / 'model.pt'} is missing. Run `python export_model.py` first."
        )

    # token=None falls back to a stored login, so this covers all three paths.
    api = HfApi(token=args.token)

    # Fail here with something useful rather than on the upload with a 401.
    try:
        whoami = api.whoami()
    except Exception:
        sys.exit(
            "Not authenticated. Get a write token from\n"
            "  https://huggingface.co/settings/tokens\n"
            "then either pass it:\n"
            "  python scripts/upload_weights.py --token hf_xxx\n"
            "or set it for the session:\n"
            "  PowerShell:  $env:HF_TOKEN = 'hf_xxx'\n"
            "  bash:        export HF_TOKEN=hf_xxx"
        )
    print(f"authenticated as {whoami.get('name', '?')}")
    api.create_repo(args.repo, repo_type="model", private=args.private, exist_ok=True)

    # Written next to the weights so the model page explains itself. Not kept
    # in git: it is generated from the numbers in the source README.
    card = export / "README.md"
    card.write_text(CARD.replace("{repo}", args.repo), encoding="utf-8")

    size = sum(f.stat().st_size for f in export.iterdir() if f.is_file())
    print(f"uploading {export} ({size / 1e6:.0f} MB) to {args.repo}")
    api.upload_folder(
        folder_path=str(export),
        repo_id=args.repo,
        repo_type="model",
        commit_message="Exported inference artifact",
    )

    if args.checkpoints:
        for directory in ROOT.glob("*_weights"):
            print(f"uploading {directory} — this is ~2 GB and will take a while")
            api.upload_folder(
                folder_path=str(directory),
                path_in_repo="checkpoints",
                repo_id=args.repo,
                repo_type="model",
                commit_message="Training checkpoints",
            )

    print(f"done: https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    sys.exit(main())
