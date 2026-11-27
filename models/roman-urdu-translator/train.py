import csv
import shutil
import sys
import time
import warnings
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LambdaLR

# Huggingface datasets and tokenizers
import datasets
from tokenizers import Tokenizer, decoders, pre_tokenizers
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer

import torchmetrics

from config import (
    JOINT_TAG,
    apply_overrides,
    get_checkpoint_path,
    get_config,
    get_run_folder,
    get_tokenizer_path,
    get_weights_file_path,
    get_weights_folder,
)
from corpus import build_corpus, load_benchmark
from dataset import DIRECTION_TOKENS, BilingualCollator, BilingualDataset
from model import build_transformer
from translate import decode_tokens, greedy_decode

# Tokens the model needs on top of the learned vocabulary. Their ids are fixed by this
# order, so [UNK]=0, [PAD]=1, [SOS]=2, [EOS]=3. The direction tags must be registered
# here too, otherwise BPE would cheerfully split "[2UR]" into pieces.
SPECIAL_TOKENS = ["[UNK]", "[PAD]", "[SOS]", "[EOS]", *DIRECTION_TOKENS.values()]

# ---------------------------------------------------------------------------
# Logging: a stand-in for tqdm + TensorBoard using nothing but the stdlib
# ---------------------------------------------------------------------------

class CsvLogger:
    """Appends metrics to a long-format CSV: one row per (step, metric).

    Long format keeps the writer trivial and plots easily in pandas:
        df = pd.read_csv('runs/tmodel/metrics.csv')
        df[df.metric == 'train/loss'].plot(x='step', y='value')
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Write the header only when creating the file, so resumed runs keep appending
        write_header = not self.path.exists()
        self.file = self.path.open('a', newline='')
        self.writer = csv.writer(self.file)
        if write_header:
            self.writer.writerow(["step", "epoch", "metric", "value"])
            self.file.flush()

    def log(self, step: int, epoch: int, metrics: dict):
        for name, value in metrics.items():
            self.writer.writerow([step, epoch, name, f"{float(value):.6f}"])
        self.file.flush()

    def close(self):
        self.file.close()


class ProgressPrinter:
    """Minimal replacement for the tqdm progress bar.

    On an interactive terminal it rewrites a single line; when stdout is a file or
    a Docker log it emits one plain line per interval, so logs stay readable.
    """

    def __init__(self, total_batches: int, epoch: int, log_every: int):
        self.total = total_batches
        self.epoch = epoch
        self.log_every = max(1, log_every)
        self.interactive = sys.stdout.isatty()
        self.start = time.perf_counter()
        self.last_len = 0

    def update(self, batch_index: int, loss: float, lr: float, tokens: int, force: bool = False):
        """Print progress if this batch falls on the logging interval."""
        done = batch_index + 1
        if not force and done % self.log_every and done != self.total:
            return
        elapsed = time.perf_counter() - self.start
        # Extrapolate the remaining time from the average batch time so far
        eta = elapsed / done * (self.total - done)
        line = (
            f"Epoch {self.epoch:02d} | {done:>5}/{self.total} "
            f"({100 * done / self.total:5.1f}%) | loss {loss:6.3f} | lr {lr:.2e} | "
            f"{tokens / elapsed / 1000:6.1f}k tok/s | {self._clock(elapsed)}<{self._clock(eta)}"
        )
        if self.interactive:
            # Pad with spaces so a shorter line fully overwrites a longer one
            print(f"\r{line}{' ' * max(0, self.last_len - len(line))}", end='', flush=True)
            self.last_len = len(line)
        else:
            print(line, flush=True)

    def close(self):
        if self.interactive:
            print()

    @staticmethod
    def _clock(seconds: float) -> str:
        minutes, seconds = divmod(int(seconds), 60)
        hours, minutes = divmod(minutes, 60)
        return f"{hours:d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"

# ---------------------------------------------------------------------------
# Tokenizers and data
# ---------------------------------------------------------------------------

def get_all_sentences(ds, langs):
    """Yield every sentence in `langs`, so one tokenizer can be trained on both."""
    for item in ds:
        for lang in langs:
            yield item['translation'][lang]

def build_tokenizer(config):
    """Create an untrained byte-level BPE tokenizer plus its matching trainer.

    Every byte is in the initial alphabet, so any string round-trips exactly and no
    [UNK] is ever emitted -- which is what makes it safe for Roman Urdu, where the
    same word is spelled several different ways (hai / hy / hae).
    """
    tokenizer = Tokenizer(BPE())
    # add_prefix_space makes the first word look like any other word to the model
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = BpeTrainer(
        vocab_size=config['vocab_size'],
        min_frequency=config['min_token_freq'],
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    return tokenizer, trainer

def get_or_build_tokenizer(config, ds):
    """Load the joint English + Roman Urdu tokenizer, training it on first use.

    A single vocabulary covers both languages because both are Latin script. That
    also means the direction tags have to be registered as special tokens, otherwise
    BPE would happily split "[2UR]" into pieces.
    """
    tokenizer_path = get_tokenizer_path(config, JOINT_TAG)
    if tokenizer_path.exists():
        return Tokenizer.from_file(str(tokenizer_path))

    langs = (config['lang_src'], config['lang_tgt'])
    print(f"Training a joint byte-level BPE tokenizer over {langs}...")
    tokenizer, trainer = build_tokenizer(config)
    tokenizer.train_from_iterator(get_all_sentences(ds, langs), trainer=trainer)
    tokenizer.save(str(tokenizer_path))
    print(f"  vocabulary size: {tokenizer.get_vocab_size():,} -> {tokenizer_path}")
    return tokenizer

def get_ds(config):
    """Build the train/validation dataloaders and the joint tokenizer.

    Returns the training loader plus a dict of per-direction validation loaders, so
    English->Roman Urdu and Roman Urdu->English can be scored separately.
    """
    lang_src, lang_tgt = config['lang_src'], config['lang_tgt']

    # corpus.py does the loading, filtering and romanising, and caches the result. The
    # first model trained here learned from raw opus-100 and translated everyday
    # sentences into Quranic vocabulary; that corpus measured ~85% scripture.
    corpus = build_corpus(config)
    train_raw, val_raw = corpus['train'], corpus['validation']

    # Train the tokenizer on the training split only, so no validation text leaks in
    tokenizer = get_or_build_tokenizer(config, train_raw)

    bidirectional = config['bidirectional']
    train_ds = BilingualDataset(train_raw, tokenizer, lang_src, lang_tgt, config['seq_len'], bidirectional)
    # One validation set per direction, so each gets its own BLEU / CER / WER
    val_sets = {
        f"{lang_src}-{lang_tgt}": BilingualDataset(val_raw, tokenizer, lang_src, lang_tgt, config['seq_len'], False),
    }
    if bidirectional:
        val_sets[f"{lang_tgt}-{lang_src}"] = BilingualDataset(
            val_raw, tokenizer, lang_tgt, lang_src, config['seq_len'], False)

    # Tatoeba: 1,000 human-written everyday sentence pairs, never trained on. This is the
    # number that actually answers "would this be usable?", unlike in-corpus validation.
    bench_sets = {}
    benchmark = load_benchmark(config)
    if benchmark is not None:
        bench_sets[f"{lang_src}-{lang_tgt}"] = BilingualDataset(
            benchmark, tokenizer, lang_src, lang_tgt, config['seq_len'], False)
        if bidirectional:
            bench_sets[f"{lang_tgt}-{lang_src}"] = BilingualDataset(
                benchmark, tokenizer, lang_tgt, lang_src, config['seq_len'], False)

    # The datasets already hold token ids, so reporting the extremes is free
    max_len_src = max((len(sample[1]) for sample in train_ds.samples), default=0)
    max_len_tgt = max((len(sample[2]) for sample in train_ds.samples), default=0)
    print(f"Max length of source sentence: {max_len_src}")
    print(f"Max length of target sentence: {max_len_tgt}")
    if train_ds.num_skipped:
        print(f"Skipped {train_ds.num_skipped:,} sample(s) longer than seq_len={config['seq_len']}")
    print(f"Train samples: {len(train_ds):,}"
          + (" (each pair counted in both directions)" if bidirectional else ""))
    print("Validation samples: "
          + ", ".join(f"{name} {len(ds):,}" for name, ds in val_sets.items()))
    if bench_sets:
        print("Benchmark samples: "
              + ", ".join(f"{name} {len(ds):,}" for name, ds in bench_sets.items()))

    # One collator is shared by every loader: it pads each batch to its own width
    collator = BilingualCollator(
        tokenizer.token_to_id("[PAD]"), config['pad_to_multiple_of'], config['seq_len'])
    workers = config['num_workers']
    loader_kwargs = dict(
        collate_fn=collator,
        num_workers=workers,
        pin_memory=config['pin_memory'],
        # Keeping workers alive between epochs avoids re-forking them 20 times
        persistent_workers=workers > 0,
        prefetch_factor=2 if workers > 0 else None,
    )

    train_dataloader = DataLoader(
        train_ds,
        batch_size=config['batch_size'],
        shuffle=True,
        drop_last=True,  # uniform batch sizes keep step timings and shapes stable
        **loader_kwargs,
    )
    val_dataloaders = {
        name: DataLoader(ds, batch_size=config['val_batch_size'], shuffle=False, **loader_kwargs)
        for name, ds in val_sets.items()
    }
    bench_dataloaders = {
        name: DataLoader(ds, batch_size=config['val_batch_size'], shuffle=False, **loader_kwargs)
        for name, ds in bench_sets.items()
    }

    return train_dataloader, val_dataloaders, bench_dataloaders, tokenizer

def get_model(config, vocab_len):
    """Build the transformer. Source and target share one vocabulary."""
    return build_transformer(
        vocab_len,
        vocab_len,
        config['seq_len'],
        config['seq_len'],
        d_model=config['d_model'],
        N=config['num_layers'],
        h=config['num_heads'],
        dropout=config['dropout'],
        d_ff=config['d_ff'],
        use_flash=config['use_flash_attention'],
    )

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_loss(model, dataloader, loss_fn, device, autocast_kwargs):
    """Teacher-forced loss over the validation set.

    Cheap (one forward pass per batch, no generation) and the metric to watch for
    over-fitting, which is why the best checkpoint is selected on it.
    """
    model.eval()
    total_loss = 0.0
    num_batches = 0
    for batch in dataloader:
        encoder_input = batch['encoder_input'].to(device, non_blocking=True)
        decoder_input = batch['decoder_input'].to(device, non_blocking=True)
        encoder_mask = batch['encoder_mask'].to(device, non_blocking=True)
        decoder_mask = batch['decoder_mask'].to(device, non_blocking=True)
        label = batch['label'].to(device, non_blocking=True)

        with torch.autocast(**autocast_kwargs):
            proj_output = model(encoder_input, encoder_mask, decoder_input, decoder_mask)
            loss = loss_fn(proj_output.view(-1, proj_output.size(-1)), label.view(-1))

        total_loss += loss.item()
        num_batches += 1

    return total_loss / max(1, num_batches)

@torch.no_grad()
def run_validation(model, validation_ds, tokenizer, max_len, device, print_msg, direction='', num_examples=3, max_batches=8):
    """Greedily translate a slice of one validation set and score the output.

    Generation is autoregressive and therefore slow, so it runs on at most
    `max_batches` batches. Metrics are still computed over every decoded sentence
    in those batches, not just the handful that get printed.
    """
    model.eval()
    console_width = min(shutil.get_terminal_size(fallback=(80, 24)).columns, 120)

    expected = []
    predicted = []
    printed = 0

    for batch_index, batch in enumerate(validation_ds):
        if batch_index >= max_batches:
            break
        encoder_input = batch["encoder_input"].to(device, non_blocking=True)  # (b, src_len)
        encoder_mask = batch["encoder_mask"].to(device, non_blocking=True)    # (b, 1, 1, src_len)

        # The direction tag is already the first token of encoder_input
        model_out = greedy_decode(model, encoder_input, encoder_mask, tokenizer, max_len, device)

        for row in range(encoder_input.size(0)):
            source_text = batch["src_text"][row]
            target_text = batch["tgt_text"][row]
            model_out_text = decode_tokens(tokenizer, model_out[row])

            expected.append(target_text)
            predicted.append(model_out_text)

            # Print a few source/target/prediction triples as a sanity check
            if printed < num_examples:
                print_msg('-' * console_width)
                print_msg(f"{'SOURCE: ':>12}{source_text}")
                print_msg(f"{'TARGET: ':>12}{target_text}")
                print_msg(f"{'PREDICTED: ':>12}{model_out_text}")
                printed += 1

    if printed:
        print_msg('-' * console_width)

    if not predicted:
        return {}

    # Character and word error rate: lower is better
    cer = torchmetrics.CharErrorRate()(predicted, expected)
    wer = torchmetrics.WordErrorRate()(predicted, expected)
    # BLEUScore wants a *list of references per prediction*. Passing the bare
    # strings makes torchmetrics treat each character as its own reference and
    # report a meaningless score, so wrap every target in its own list.
    bleu = torchmetrics.BLEUScore()(predicted, [[target] for target in expected])

    prefix = f"validation/{direction}" if direction else "validation"
    return {
        f'{prefix}/cer': cer.item(),
        f'{prefix}/wer': wer.item(),
        f'{prefix}/BLEU': bleu.item(),
    }

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def get_device(config):
    """Pick the best available device and say something useful about it."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        properties = torch.cuda.get_device_properties(device)
        print(f"Using device: cuda ({properties.name}, {properties.total_memory / 1024 ** 3:.1f} GB)")
        if config['tf32']:
            # Let matmuls use TF32 tensor cores: markedly faster on Ampere and newer,
            # with an accuracy loss that is irrelevant next to bf16 autocast.
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision('high')
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using device: mps")
    else:
        device = torch.device("cpu")
        print("Using device: cpu")
        print("NOTE: training this model on CPU is impractically slow; a CUDA GPU is strongly recommended.")
    return device

def build_lr_scheduler(optimizer, config):
    """Linear warmup followed by inverse-square-root decay (as in the paper).

    Both branches equal 1.0 at `warmup_steps`, so the configured `lr` is exactly
    the peak learning rate. Warming up matters here because the pre-norm residual
    stream plus Adam is unstable in the first few hundred steps.
    """
    warmup = config['warmup_steps']
    if warmup <= 0:
        return LambdaLR(optimizer, lambda step: 1.0)
    return LambdaLR(optimizer, lambda step: min((step + 1) / warmup, (warmup / (step + 1)) ** 0.5))

def save_checkpoint(config, path, model, optimizer, scheduler, scaler, epoch, global_step, best_val_loss, stale_epochs=0):
    """Persist everything needed to resume training bit-for-bit."""
    torch.save({
        'epoch': epoch,
        'global_step': global_step,
        'best_val_loss': best_val_loss,
        # Saved so a resumed run does not forget how close it was to early stopping
        'stale_epochs': stale_epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'scaler_state_dict': scaler.state_dict(),
        'config': config,
    }, path)

def prune_checkpoints(config):
    """Delete all but the newest `keep_last_checkpoints` numbered checkpoints."""
    keep = config['keep_last_checkpoints']
    if keep <= 0:
        return
    basename = config['model_basename']
    numbered = sorted(
        path for path in get_weights_folder(config).glob(f"{basename}*.pt")
        if path.stem[len(basename):].isdigit()
    )
    for path in numbered[:-keep]:
        path.unlink()

def train_model(config):
    # datasets ships its own tqdm progress bars. Silencing them keeps ProgressPrinter
    # the only thing writing progress, which is what makes container logs readable.
    datasets.disable_progress_bars()

    device = get_device(config)
    torch.manual_seed(config['seed'])

    # Make sure the weights folder exists
    get_weights_folder(config).mkdir(parents=True, exist_ok=True)

    train_dataloader, val_dataloaders, bench_dataloaders, tokenizer = get_ds(config)
    model = get_model(config, tokenizer.get_vocab_size()).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params / 1e6:.1f}M "
          f"(shared vocabulary of {tokenizer.get_vocab_size():,})")

    logger = CsvLogger(get_run_folder(config) / 'metrics.csv')

    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'], eps=1e-9)
    scheduler = build_lr_scheduler(optimizer, config)

    # Mixed precision. bfloat16 has the dynamic range of fp32, so it needs no loss
    # scaling; float16 does, hence the GradScaler guarded on the dtype.
    amp_enabled = config['amp'] and device.type == 'cuda'
    amp_dtype = getattr(torch, config['amp_dtype'])
    autocast_kwargs = dict(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled)
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled and amp_dtype == torch.float16)
    if amp_enabled:
        print(f"Mixed precision: {config['amp_dtype']}")

    # If the user specified a model to preload before training, load it
    initial_epoch = 0
    global_step = 0
    best_val_loss = float('inf')
    stale_epochs = 0  # consecutive epochs without a validation improvement
    model_filename = get_checkpoint_path(config, config['preload'])
    if model_filename:
        print(f"Preloading model {model_filename}")
        state = torch.load(model_filename, map_location=device, weights_only=True)
        model.load_state_dict(state['model_state_dict'])
        optimizer.load_state_dict(state['optimizer_state_dict'])
        scheduler.load_state_dict(state['scheduler_state_dict'])
        scaler.load_state_dict(state['scaler_state_dict'])
        initial_epoch = state['epoch'] + 1
        global_step = state['global_step']
        best_val_loss = state.get('best_val_loss', float('inf'))
        stale_epochs = state.get('stale_epochs', 0)
        del state  # a checkpoint is ~3x the model size; do not keep a second copy around
    else:
        print("No model to preload, starting from scratch")

    # torch.compile wraps the module, which prefixes every state dict key with
    # "_orig_mod.". Keep a handle on the original so checkpoints stay loadable by
    # translate.py and the notebook, which never compile.
    raw_model = model
    if config['compile']:
        print("Compiling the model (the first few steps will be slow)...")
        # dynamic=True: batches are padded to their own width, so shapes vary
        model = torch.compile(model, dynamic=True)

    # Ignoring [PAD] keeps padding out of the loss; label smoothing spreads 10% of
    # each target's probability mass over the vocabulary to curb over-confidence.
    loss_fn = nn.CrossEntropyLoss(
        ignore_index=tokenizer.token_to_id('[PAD]'),
        label_smoothing=config['label_smoothing'],
    ).to(device)

    accum_steps = max(1, config['grad_accum_steps'])
    total_batches = len(train_dataloader)

    for epoch in range(initial_epoch, config['num_epochs']):
        model.train()
        progress = ProgressPrinter(total_batches, epoch, config['log_every'])
        running_loss = 0.0
        tokens_seen = 0

        for batch_index, batch in enumerate(train_dataloader):
            encoder_input = batch['encoder_input'].to(device, non_blocking=True)  # (b, src_len)
            decoder_input = batch['decoder_input'].to(device, non_blocking=True)  # (b, tgt_len)
            encoder_mask = batch['encoder_mask'].to(device, non_blocking=True)    # (b, 1, 1, src_len)
            decoder_mask = batch['decoder_mask'].to(device, non_blocking=True)    # (b, 1, tgt_len, tgt_len)
            label = batch['label'].to(device, non_blocking=True)                  # (b, tgt_len)

            with torch.autocast(**autocast_kwargs):
                # Encoder, decoder and projection layer in one call
                proj_output = model(encoder_input, encoder_mask, decoder_input, decoder_mask)  # (b, tgt_len, vocab_size)
                # Flatten to (b * tgt_len, vocab_size) vs (b * tgt_len) for cross entropy
                loss = loss_fn(proj_output.view(-1, proj_output.size(-1)), label.view(-1))

            # Report the true loss but back-propagate the scaled-down version, so
            # that accumulating N micro-batches matches one N-times-larger batch
            batch_loss = loss.item()
            scaler.scale(loss / accum_steps).backward()

            if (batch_index + 1) % accum_steps == 0 or (batch_index + 1) == total_batches:
                if config['max_grad_norm'] > 0:
                    # Unscale first, otherwise the norm would be measured on scaled grads
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config['max_grad_norm'])
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

            # Exponential moving average smooths the per-batch noise, like tqdm's
            running_loss = batch_loss if batch_index == 0 else 0.98 * running_loss + 0.02 * batch_loss
            tokens_seen += encoder_input.numel() + decoder_input.numel()
            progress.update(batch_index, running_loss, scheduler.get_last_lr()[0], tokens_seen)

            if (batch_index + 1) % config['log_every'] == 0:
                logger.log(global_step, epoch, {
                    'train/loss': batch_loss,
                    'train/lr': scheduler.get_last_lr()[0],
                })

        progress.close()

        # Run validation at the end of every epoch, separately per direction so a
        # model that is good one way and poor the other cannot hide behind an average
        metrics = {'train/epoch_loss': running_loss}
        direction_losses = []
        for name, val_dataloader in val_dataloaders.items():
            direction_loss = evaluate_loss(model, val_dataloader, loss_fn, device, autocast_kwargs)
            direction_losses.append(direction_loss)
            metrics[f'validation/{name}/loss'] = direction_loss
            print(f"\n--- {name} ---")
            metrics.update(run_validation(
                model, val_dataloader, tokenizer,
                config['val_max_new_tokens'], device, print, direction=name,
                num_examples=config['val_num_examples'],
                max_batches=config['val_max_batches'],
            ))

        # Then the clean held-out benchmark: BLEU only, no loss, because these sentences
        # come from a different distribution and their loss is not comparable
        for name, bench_dataloader in bench_dataloaders.items():
            print(f"\n--- benchmark {name} (Tatoeba, never trained on) ---")
            metrics.update(run_validation(
                model, bench_dataloader, tokenizer,
                config['val_max_new_tokens'], device, print, direction=f"bench/{name}",
                num_examples=config['val_num_examples'],
                max_batches=config['val_max_batches'],
            ))

        # Checkpoint selection uses the mean, so both directions have to improve
        val_loss = sum(direction_losses) / len(direction_losses)
        metrics['validation/loss'] = val_loss
        logger.log(global_step, epoch, metrics)
        print(f"Epoch {epoch:02d} done | train loss {running_loss:.3f} | val loss {val_loss:.3f} | "
              + " | ".join(f"{name.removeprefix('validation/')} {value:.3f}"
                           for name, value in sorted(metrics.items())
                           if name.endswith('/BLEU')))

        # Save the model at the end of every epoch, and keep a copy of the best one
        is_best = val_loss < best_val_loss
        best_val_loss = min(best_val_loss, val_loss)
        stale_epochs = 0 if is_best else stale_epochs + 1
        save_checkpoint(config, get_weights_file_path(config, f"{epoch:02d}"),
                        raw_model, optimizer, scheduler, scaler, epoch, global_step,
                        best_val_loss, stale_epochs)
        if is_best:
            save_checkpoint(config, get_weights_file_path(config, "best"),
                            raw_model, optimizer, scheduler, scaler, epoch, global_step,
                            best_val_loss, stale_epochs)
            print(f"New best validation loss: {best_val_loss:.3f}")
        prune_checkpoints(config)

        # Stop early once validation has stopped improving, rather than running out
        # the clock on epochs that only overfit further
        patience = config['early_stopping_patience']
        if patience > 0 and stale_epochs >= patience:
            print(f"Early stopping: no improvement for {stale_epochs} epoch(s) "
                  f"(best validation loss {best_val_loss:.3f})")
            break
        if stale_epochs:
            print(f"No improvement for {stale_epochs}/{patience} epoch(s)")

    logger.close()
    print(f"Training finished. Best validation loss: {best_val_loss:.3f}")
    print(f"Metrics written to {get_run_folder(config) / 'metrics.csv'}")

if __name__ == '__main__':
    warnings.filterwarnings("ignore")
    try:
        config = apply_overrides(get_config(), sys.argv[1:])
    except (KeyError, ValueError) as error:
        # A typo in a --flag should read as a one-line message, not a traceback
        sys.exit(f"Invalid argument: {error}")
    train_model(config)
