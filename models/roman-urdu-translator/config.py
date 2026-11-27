from pathlib import Path

def get_config():
    """Single source of truth for every hyper-parameter and path in the project.

    Returning a plain dict (instead of a dataclass or an argparse Namespace) keeps
    the config trivially serialisable: it is saved verbatim inside every checkpoint
    and can be overridden from the command line via `apply_overrides` below.
    """
    return {
        # ---------------------------------------------------------------- data
        # 'datasource' only names the checkpoint and run folders. It says "romanurdu"
        # rather than a single upstream corpus because the training data is assembled
        # from several (see `sources` below) -- naming it after any one of them would be
        # misleading. 'dataset_id' is the opus-100 repo, used only as a supplementary
        # source.
        "datasource": "romanurdu",
        "dataset_id": "Helsinki-NLP/opus-100",
        # 'lang_tgt' is the corpus' language key ("en-ur" is the config name on the
        # Hub). The Urdu side is transliterated to Roman Urdu before training, so the
        # model's actual output is Latin script -- see urdu.py and TARGET_TAG below.
        "lang_src": "en",
        "lang_tgt": "ur",
        "seed": 1337,               # seeds the train/val split *and* torch, so runs repeat

        # ------------------------------------------------------- corpus filtering
        # opus-100 en-ur is noisy and heavily scripture-skewed, which produced a model
        # that translated "the book is on the table" into Quranic vocabulary. See
        # corpus.py for the three filter stages and what each one removes.
        # The published dataset is the durable artifact and the preferred training input:
        # if this directory exists it is used directly, and none of the upstream sources,
        # the LaBSE model or the filtering below are needed at all. Delete or rename it to
        # force a rebuild from scratch.
        "corpus_dir": "roman-urdu-parallel",
        "corpus_cache": "corpus_cache",  # rebuild scratch space, keyed by settings hash
        # Which sources to combine. FineTranslations is the primary one: opus-100 en-ur
        # measured ~85% Quran translation, so it cannot supply everyday language on its
        # own. urd_Arab is Urdu-script web text; urd_Latn is natively written Roman Urdu.
        "sources": ["finetranslations_arab", "finetranslations_latn", "opus100"],
        "finetranslations_id": "HuggingFaceFW/finetranslations",
        "ft_arab_max_docs": 300_000,  # ~2.1 aligned sentence pairs per usable document
        "ft_latn_max_docs": 61_000,   # the whole urd_Latn split
        "val_pairs": 3000,          # held out of the *filtered* pool for checkpoint selection
        "min_words": 2,             # single-word "pairs" carry no usable alignment signal
        "max_words": 120,
        "min_length_ratio": 0.4,    # measured p5/p95 of en/ur word ratio is 0.53 / 1.33
        "max_length_ratio": 2.5,
        "max_parentheticals": 2,    # "(yani) ... (of the Records)" is Quran-translation style
        # Scripture pairs are well aligned, so they are down-sampled rather than deleted:
        # the goal is for them to stop being 40% of what the model sees.
        "scripture_keep_fraction": 0.15,
        "labse_filter": True,       # semantic alignment scoring (needs sentence-transformers)
        "labse_threshold": 0.70,    # cosine below this means the two sides disagree

        # A clean, human-written held-out benchmark. opus-100's own validation split
        # shares its noise and domain skew, so it cannot answer "is this usable?".
        "benchmark_id": "mteb/tatoeba-bitext-mining",
        "benchmark_config": "urd-eng",

        # ---------------------------------------------------------- tokenization
        # BPE rather than word-level: Urdu is morphologically rich and Roman Urdu
        # has no standard orthography ("hai" / "hy" / "hae" are the same word), so a
        # word-level vocabulary would explode and still be full of [UNK]. Byte-level
        # BPE round-trips any script exactly and never needs an unknown token.
        # 24k shared across two languages. Raised from 16k because the corpus is now web
        # text across many domains rather than a single register, so the vocabulary has
        # far more ground to cover.
        "vocab_size": 24000,
        "min_token_freq": 2,        # below this a word/merge is dropped
        "normalize_urdu": True,     # unify Arabic/Urdu codepoints, strip diacritics
        # One model, both directions: every corpus pair becomes two training samples,
        # and a leading [2EN] / [2UR] tag tells the model which language to produce.
        "bidirectional": True,

        # ------------------------------------------- Urdu -> Roman transliteration
        # Roman Urdu is built from a word map distilled from a large Urdu <-> Roman
        # Urdu corpus; there is no good public English -> Roman Urdu parallel corpus.
        "translit_dataset_id": "Mavkif/Roman-Urdu-Parl-split",
        "translit_map_file": "roman_urdu_map.json",
        "translit_map_pairs": 2_000_000,  # sentence pairs to mine; 0 means all 6.3M

        # ------------------------------------------------------------- sequence
        # seq_len is the *maximum* length the model can handle (it sizes the
        # positional encoding table). Batches are padded dynamically to the
        # longest sentence they actually contain, not to seq_len, so raising this
        # number costs almost nothing at train time.
        "seq_len": 350,
        "pad_to_multiple_of": 8,    # round padded length up to a multiple of 8 for tensor cores

        # -------------------------------------------------------------- model
        "d_model": 512,             # embedding / residual stream width
        "num_layers": 6,            # encoder blocks == decoder blocks ("N" in the paper)
        "num_heads": 8,             # attention heads ("h" in the paper); must divide d_model
        "d_ff": 2048,               # inner width of the position-wise feed-forward block
        "dropout": 0.1,
        "use_flash_attention": True,  # use torch's fused SDPA kernel (see model.py)

        # ------------------------------------------------------------ training
        "batch_size": 64,           # safe on a 16 GB+ GPU thanks to dynamic padding + AMP
        "num_epochs": 20,
        "lr": 10**-4,               # peak LR; the warmup schedule ramps up to this value
        "warmup_steps": 4000,       # 0 disables the schedule and keeps the LR constant
        "label_smoothing": 0.1,
        "grad_accum_steps": 1,      # >1 simulates a larger batch on a small GPU
        "max_grad_norm": 1.0,       # 0 disables gradient clipping
        # Stop once validation loss has not improved for this many epochs. 754k pairs
        # against 69M parameters will overfit well before num_epochs is reached, so
        # this ends a long unattended run at the right point instead of the scheduled one.
        "early_stopping_patience": 3,  # 0 disables

        # ---------------------------------------------------------- performance
        "amp": True,                # mixed precision autocast on CUDA
        "amp_dtype": "bfloat16",    # "bfloat16" (no loss scaler needed) or "float16"
        "tf32": True,               # allow TF32 matmuls on Ampere+ for a free speedup
        "compile": False,           # torch.compile: faster steady state, slow first steps
        "num_workers": 4,           # dataloader worker processes (0 = load in main process)
        "pin_memory": True,

        # ---------------------------------------------------------- validation
        "val_batch_size": 32,       # greedy decoding is batched, so this can be > 1
        "val_max_batches": 8,       # cap the (slow) generative eval to keep epochs quick
        "val_num_examples": 3,      # how many source/target/prediction triples to print
        "val_max_new_tokens": 100,  # hard stop for greedy decoding

        # --------------------------------------------------------------- paths
        "model_folder": "weights",
        "model_basename": "tmodel_",
        "preload": "latest",        # "latest", "best", an epoch like "07", or None
        # A checkpoint carries the optimiser state too, so it is ~3x the model size.
        # Only the N newest epochs are kept; tmodel_best.pt is never pruned.
        "keep_last_checkpoints": 2,
        "tokenizer_file": "tokenizer_{0}.json",
        "experiment_name": "runs",  # metrics.csv goes in runs/<pair>/
        "log_every": 50,            # console/CSV logging cadence, in optimiser steps
    }

# The model's Urdu side is Roman Urdu, not the Arabic-script Urdu the corpus ships.
# Tagging every artefact with "ur_roman" keeps that unambiguous and stops a future
# Arabic-script run from silently reusing the wrong tokenizer or checkpoint.
TARGET_TAG = "ur_roman"

# English and Roman Urdu are both Latin script, so one tokenizer and one vocabulary
# serve both languages and both directions. Hence a single tokenizer_joint.json
# instead of the usual per-language pair.
JOINT_TAG = "joint"

# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def get_pair_tag(config) -> str:
    """Short identifier for the language pair, e.g. 'en-ur_roman'."""
    return f"{config['lang_src']}-{TARGET_TAG}"

def get_run_folder(config) -> Path:
    """Where metrics.csv for this pair is written, e.g. runs/en-ur_roman/."""
    return Path(config['experiment_name']) / get_pair_tag(config)

def get_weights_folder(config) -> Path:
    """Checkpoint directory for this corpus and pair, e.g. opus100_en-ur_roman_weights/."""
    return Path(f"{config['datasource']}_{get_pair_tag(config)}_{config['model_folder']}")

def get_weights_file_path(config, epoch: str) -> str:
    """Path of the checkpoint for a specific epoch tag, e.g. .../tmodel_07.pt."""
    return str(get_weights_folder(config) / f"{config['model_basename']}{epoch}.pt")

def latest_weights_file_path(config):
    """Newest per-epoch checkpoint, or None if training has never run.

    Only numbered checkpoints are considered: tagged files such as `tmodel_best.pt`
    would otherwise sort last and be mistaken for the most recent epoch.
    """
    weights_files = [
        path for path in get_weights_folder(config).glob(f"{config['model_basename']}*.pt")
        if path.stem[len(config['model_basename']):].isdigit()
    ]
    if len(weights_files) == 0:
        return None
    weights_files.sort()
    return str(weights_files[-1])

def get_checkpoint_path(config, preload):
    """Resolve the `preload` setting to a concrete checkpoint path (or None).

    Accepts "latest" (newest epoch), "best" (lowest validation loss so far),
    an explicit epoch tag like "07", or None to always start from scratch.
    """
    if not preload:
        return None
    if preload == "latest":
        return latest_weights_file_path(config)
    path = get_weights_file_path(config, preload)
    return path if Path(path).exists() else None

def get_tokenizer_path(config, lang: str) -> Path:
    return Path(config['tokenizer_file'].format(lang))

# ---------------------------------------------------------------------------
# Command line overrides
# ---------------------------------------------------------------------------

def apply_overrides(config, args):
    """Overlay `--key value` command line pairs onto the config dict.

    The type of each existing default drives the conversion, so `--batch_size 64`
    yields an int and `--amp false` yields a bool. This gives us argparse-style
    ergonomics for every key in get_config() without listing them all twice.
    """
    args = list(args)
    while args:
        token = args.pop(0)
        if not token.startswith('--'):
            raise ValueError(f"Expected an option starting with '--', got '{token}'")
        key, _, inline_value = token[2:].replace('-', '_').partition('=')
        if key not in config:
            raise KeyError(f"Unknown config key '{key}'. Valid keys: {sorted(config)}")
        if not inline_value:
            if not args:
                raise ValueError(f"Option '--{key}' is missing a value")
            inline_value = args.pop(0)
        config[key] = _coerce(inline_value, config[key])
    return config

def _coerce(value: str, default):
    """Convert a command line string to the type of the corresponding default."""
    if value.lower() in ("none", "null"):
        return None
    if isinstance(default, bool):
        if value.lower() not in ("true", "false", "1", "0", "yes", "no"):
            raise ValueError(f"Cannot read '{value}' as a boolean")
        return value.lower() in ("true", "1", "yes")
    # `default is None` covers optional keys such as `preload`, which we leave as text.
    if default is None or isinstance(default, str):
        return value
    return type(default)(value)
