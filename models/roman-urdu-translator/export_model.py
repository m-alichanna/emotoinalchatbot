"""Export an inference-only model artifact.

A training checkpoint carries the Adam state and the LR scheduler, which makes it about
three times the size of the model itself -- 788 MB for a 69M-parameter model. None of
that is needed to translate, so the container image should ship this instead.

    python export_model.py                    # -> export/model.pt + tokenizer + config
    python export_model.py --half             # store weights in fp16, halving the size

The result is a self-contained directory: weights, the joint tokenizer, and the config
needed to rebuild the architecture. translate.py can load it directly with --export_dir.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

from config import JOINT_TAG, get_checkpoint_path, get_config, get_tokenizer_path

# Only the settings needed to reconstruct the model and decode with it. Deliberately not
# the whole config: training-only keys (corpus filters, LaBSE, dataloader workers) would
# be misleading baggage in a deployment artifact.
INFERENCE_KEYS = (
    'seq_len', 'd_model', 'num_layers', 'num_heads', 'd_ff', 'dropout',
    'use_flash_attention', 'lang_src', 'lang_tgt', 'val_max_new_tokens',
    'tokenizer_file',
)

def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='export', help='output directory')
    parser.add_argument('--checkpoint', default=None,
                        help='checkpoint to export (default: the best one)')
    parser.add_argument('--half', action='store_true',
                        help='store weights as fp16 (halves size; inference stays fp32-safe)')
    args = parser.parse_args(argv)

    config = get_config()
    source = args.checkpoint or get_checkpoint_path(config, 'best') or get_checkpoint_path(config, 'latest')
    if source is None:
        raise FileNotFoundError("No checkpoint found. Run `python train.py` first.")

    state = torch.load(source, map_location='cpu', weights_only=True)
    weights = state['model_state_dict']
    original_mb = Path(source).stat().st_size / 1e6

    if args.half:
        # Only floating point tensors; any integer buffers must keep their dtype
        weights = {k: (v.half() if v.is_floating_point() else v) for k, v in weights.items()}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({
        'model_state_dict': weights,
        'config': {key: config[key] for key in INFERENCE_KEYS},
        'trained_epoch': state.get('epoch'),
        'best_val_loss': state.get('best_val_loss'),
    }, out / 'model.pt')

    tokenizer_path = get_tokenizer_path(config, JOINT_TAG)
    if tokenizer_path.exists():
        shutil.copy(tokenizer_path, out / tokenizer_path.name)
    else:
        print(f"WARNING: {tokenizer_path} is missing; the export cannot be used without it")

    # The transliteration map is only needed to accept Arabic-script input, so it is
    # optional -- but copying it keeps the export fully self-contained.
    map_path = Path(config['translit_map_file'])
    if map_path.exists():
        shutil.copy(map_path, out / map_path.name)

    metadata = {
        'source_checkpoint': str(source),
        'trained_epoch': state.get('epoch'),
        'best_val_loss': state.get('best_val_loss'),
        'parameters': sum(v.numel() for v in weights.values()),
        'dtype': 'float16' if args.half else 'float32',
    }
    (out / 'export_info.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')

    exported_mb = sum(p.stat().st_size for p in out.iterdir() if p.is_file()) / 1e6
    print(f"Exported {metadata['parameters'] / 1e6:.1f}M parameters "
          f"(epoch {metadata['trained_epoch']}, val loss {metadata['best_val_loss']})")
    print(f"  {original_mb:.0f} MB training checkpoint -> {exported_mb:.0f} MB export "
          f"({100 * exported_mb / original_mb:.0f}%)")
    for path in sorted(out.iterdir()):
        print(f"    {path.name}  ({path.stat().st_size / 1e6:.1f} MB)")

if __name__ == '__main__':
    try:
        main(sys.argv[1:])
    except (FileNotFoundError, KeyError) as error:
        sys.exit(f"Error: {error}")
