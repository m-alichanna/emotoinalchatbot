# English ⇄ Roman Urdu Translation with a Transformer built from scratch

A bidirectional encoder-decoder Transformer ("Attention Is All You Need") implemented
directly in PyTorch — no `nn.Transformer`, no Hugging Face `AutoModel`, no training
framework. Every component is written out: multi-head attention, sinusoidal positional
encoding, layer normalisation, the residual wiring, and the training loop itself.

**Roman Urdu** is Urdu written in English letters — how Urdu is actually typed in
messages. One model translates both ways, and detects the direction from the input:

```
$ python translate.py "wo larki pyari ha"
   DIRECTION: roman urdu -> en
   PREDICTED: that girl is lovely

$ python translate.py "the book is on the table"
   DIRECTION: en -> roman urdu
   PREDICTED: kitaab maiz par hai
```

| | |
|---|---|
| Corpus | **1.81M sentence pairs**, built for this project (no public corpus existed) |
| Parameters | 81M (`d_model` 512, 6+6 layers, 8 heads, `d_ff` 2048) |
| Vocabulary | 24k joint byte-level BPE, shared by both languages |
| BLEU (Tatoeba, held out) | **23.2** en→ur, **30.7** ur→en |
| Runtime dependencies | `torch`, `datasets`, `tokenizers`, `torchmetrics` |

## Try it

**Live demo:** <https://haseeb-arshad.me/translator>
(mirror: <https://hasyarshad-roman-urdu-translator.static.hf.space>)

There is no server behind it. The model is exported to ONNX, quantised to
int8, and decoded in the page by `onnxruntime-web`, so the weights download
once (~84 MB, then cached) and every translation after that runs in your own
browser. Nothing you type is sent anywhere, and there is nothing to wake up.

## Weights

The trained weights are **not in this repository**. The exported inference
artifact is 162 MB, over GitHub's 100 MB per-file limit, and the training
checkpoints are 973 MB each. They live in a Hub repo instead:

<https://huggingface.co/hasyarshad/roman-urdu-translator>

```bash
pip install huggingface_hub
python -c "from huggingface_hub import snapshot_download; snapshot_download('hasyarshad/roman-urdu-translator', local_dir='export')"
python serve.py "wo larki pyari ha"
```

Publishing them again, if you retrain, needs a write token from
[settings/tokens](https://huggingface.co/settings/tokens) — no CLI login
required:

```bash
python scripts/upload_weights.py --token hf_xxx
```

## Results

Scored every epoch on [Tatoeba](https://huggingface.co/datasets/mteb/tatoeba-bitext-mining)
`urd-eng` — 1,000 human-written everyday sentence pairs, never trained on.

Trained for 30 epochs. Every fifth is shown; the shipped checkpoint is the
last row, which is also the best validation loss.

| Epoch | Val loss | Tatoeba en→ur | Tatoeba ur→en | In-corpus en→ur | In-corpus ur→en |
|---|---|---|---|---|---|
| 0 | 3.151 | 14.9 | 17.4 | 26.4 | 26.0 |
| 5 | 2.598 | 20.0 | 26.3 | 33.9 | 36.2 |
| 10 | 2.493 | 21.4 | 29.1 | 35.3 | 39.1 |
| 15 | 2.441 | 22.7 | 29.7 | 36.4 | 39.8 |
| 20 | 2.410 | 22.7 | 30.4 | 36.1 | 41.2 |
| 25 | 2.384 | 22.8 | 30.1 | 36.1 | 41.7 |
| 27 | 2.376 | **24.2** | **31.3** | 36.4 | 42.0 |
| **29** | **2.368** | **23.2** | **30.7** | **36.8** | **41.6** |

Validation loss improved at *every one* of the 30 epochs and early stopping never
fired, so the model was still learning when it hit the epoch cap. BLEU, on the
other hand, flattened around epoch 20 and then moved inside its own noise: epoch
27 scores highest on the Tatoeba benchmark (24.2 / 31.3) while epoch 29 has the
lowest loss. The published checkpoint is epoch 29, selected on validation loss
rather than on benchmark BLEU, because picking the epoch that happens to peak on
the benchmark is how you end up quietly fitting the benchmark.

Word and character error rates at epoch 29, for reference: WER 0.63 en→ur and
0.58 ur→en, CER 0.44 and 0.42.

```
ROMAN URDU -> ENGLISH                 ENGLISH -> ROMAN URDU
  kitaab maiz par hai                   the book is on the table
    -> The book is on the table.          -> kitaab maiz par hai
  mujhe bhook lagi hai                  where is the railway station
    -> I am hungry.                       -> railway station kahan hai
  mein lahore mein rehta hon            the weather was very good yesterday
    -> I live in Lahore.                  -> kal mausam bohat acha tha
  yeh kitaab meri hai                   this is very good work
    -> This is my book.                   -> ye bahut achha kaam hai
```

Still imperfect, and honestly so:

```
mein kal school nahi gaya  -> "I didn't go to school tomorrow."   (kal = yesterday OR tomorrow)
i like pakistan very much  -> "mujhe Pakistan ki tarah bahut pasand hai"   ("ki tarah" is wrong)
do you remember            -> "tum yaad karo"                     (imperative, not a question)
```

## Building the corpus (the hard part)

There is **no public English → Roman Urdu parallel corpus.** The
[ERUPD paper](https://huggingface.co/papers/2412.17562) describes 75k such pairs but never
released the data, and every Roman Urdu dataset on the Hub is a sentiment corpus or an
Urdu⇄Roman-Urdu transliteration set with no English side.

So the corpus is built, from two permissively licensed sources, and **published**:
[`roman-urdu-parallel`](roman-urdu-parallel/) — 1.6M pairs, ODC-BY (`python export_dataset.py`).

1. **Source.** English⇄Urdu text from
   [FineTranslations](https://huggingface.co/datasets/HuggingFaceFW/finetranslations)
   (`urd_Arab` web text, `urd_Latn` natively written Roman Urdu). Documents are
   sentence-split on both sides and kept only where both yield the same count, so
   alignment is positional.
2. **Romanisation.** The Urdu-script side is transliterated with a **30,888-entry word
   map mined from 6.3M Urdu⇄Roman-Urdu pairs**
   ([Roman-Urdu-Parl](https://huggingface.co/datasets/Mavkif/Roman-Urdu-Parl-split),
   Apache-2.0), which records how Urdu speakers actually romanise words — **98.3% coverage**,
   with a character table for the rest.
3. **Filtering.** Rules (length ratio, wrong script, repetition, duplicates) → scripture
   down-sampling → **LaBSE cosine alignment scoring**. 2.76M → 1.81M pairs (65.9% kept).

Every removal is attributed rather than hidden in a survival rate:

| Filter | Removed |
|---|---|
| LaBSE misaligned (cosine < 0.70) | 289,312 |
| Scripture down-sampled | 286,619 |
| Duplicates | 98,496 |
| Untranslated / length ratio / short / long / wrong script | 217,715 |

## The mistake worth reading about

The first model scored a respectable **18.2 BLEU** and produced this:

```
kitaab maiz par hai  ->  "The balance (of the Records of the Truth)."
my name is ahmed     ->  "mera naam maseeh is ka naam hai"     (maseeh = Messiah)
```

It was trained on `Helsinki-NLP/opus-100` en-ur. A keyword probe said that corpus was
~40% scripture, so I documented the skew and moved on. **That number was wrong, and it
was wrong because the detector was measuring itself.** Re-measuring with a LaBSE
centroid calibrated to a 5% false-positive rate against real everyday sentences put the
true figure at **84.3%** — opus-100 en-ur is essentially a Quran translation corpus.

The 18.2 BLEU was real; it was measured against that corpus's own validation split,
which shares the same skew and noise. A good score and useless output coexisted happily.
Two lessons went into the final design: **evaluate on data from a different source than
you trained on** (hence the Tatoeba benchmark), and **verify a filter against ground
truth before trusting what it reports**.

| | v1 | v2 |
|---|---|---|
| Primary source | opus-100 | FineTranslations |
| LaBSE median cosine | 0.707 | **0.870** |
| Scripture share | ~84% | **12.2%** |
| Held-out benchmark | none | Tatoeba (1k human pairs) |
| `kitaab maiz par hai` | "The balance (of the Records of the Truth)." | "The book is on the table." |

## How one model does both directions

Each pair becomes two training samples, and the encoder input is prefixed with a tag
naming the language to produce — the trick from Johnson et al. 2017:

```
[2UR] the book is on the table  ->  kitaab maiz par hai
[2EN] kitaab maiz par hai       ->  the book is on the table
```

Because Roman Urdu is Latin script, **both languages share one tokenizer and one
vocabulary**, so the directions share all embeddings. Validation is scored per direction,
so a model good one way and poor the other cannot hide behind an average.

## Setup

```bash
conda env create -f environment.yml
conda activate langtranslator
```

PyTorch is pinned to the **CUDA 12.8** build, required for Blackwell GPUs (RTX 50xx /
`sm_120`). `requirements.txt` is what training and translating need; `requirements-dev.txt`
adds the LaBSE filter used only when rebuilding the corpus, and the ONNX
toolchain used only when rebuilding the browser demo.

## What is in here

Everything needed to retrain the model, re-export it, and republish the demo —
and nothing else. The container, the Gradio app, the notebooks and the
generated reports were removed once the demo moved into the browser; they are
in the git history if they are ever wanted back.

| | |
|---|---|
| `model.py` | the transformer, written out: attention, positional encoding, layer norm, the stacks |
| `train.py` `config.py` `dataset.py` | training loop, every knob, and the bilingual dataset |
| `corpus.py` `urdu.py` | corpus construction and the Urdu to Roman transliterator |
| `translate.py` | greedy decode and direction detection, used by training and by `serve.py` |
| `serve.py` | load `export/` and translate; the reference the ONNX build is checked against |
| `export_model.py` `export_dataset.py` | checkpoint to `export/`, corpus to a Hub dataset |
| `scripts/export_onnx.py` | `export/` to ONNX and int8, for the browser |
| `scripts/check_onnx.py` `check_tokenizer.*` | prove the browser build matches PyTorch |
| `scripts/upload_weights.py` | publish `export/` to the Hub |
| `web/` | the static demo: page, JS tokenizer, JS decode loop |

## Usage

```bash
python corpus.py                  # build + inspect the filtered corpus (cached)
python train.py                   # train; any config.py key works as --flag
python train.py --num_epochs 20 --batch_size 128

python translate.py "wo larki pyari ha"          # direction auto-detected
python translate.py "how are you" --to ur
python translate.py --interactive
python translate.py "کتاب میز پر ہے"             # Arabic script is romanised first

python export_model.py --half     # 973 MB checkpoint -> 162 MB inference artifact
python export_dataset.py          # package the corpus as a HF dataset
python urdu.py "آپ کیسے ہیں؟"     # inspect the transliterator -> aap kaisay hain?
```

Metrics append to `runs/en-ur_roman/metrics.csv` in long format; checkpoints go
to `romanurdu_en-ur_roman_weights/`, newest N plus `tmodel_best.pt`. Both are
generated at training time and neither is in the repo.

### Where training data comes from

`build_corpus` takes the cheapest available path:

1. **`roman-urdu-parallel/`** — the published dataset. Loads in under a second and needs
   nothing else. This is the normal path, and the one that makes results reproducible.
2. `corpus_cache/` — a local rebuild, if one exists.
3. A **full rebuild** from the upstream sources: ~40 minutes, several GB of downloads and
   a GPU for the LaBSE pass. Triggered only when the first two are absent.

The published dataset carries only redistributable sources, so it is ~213k pairs smaller
than what the shipped checkpoint saw. That is deliberate: anything trained from it is
fully reproducible by anyone. To reproduce the original mix instead, delete
`roman-urdu-parallel/` and let `corpus.py` rebuild with `opus100` in `sources`.

### The explicit attention path

`model.py` keeps a non-fused attention kernel alongside the fused one. Setting
`use_flash = False` makes `block.attention_scores` observable, which is useful
for plotting attention weights — and it is also what gets exported to ONNX,
since `scaled_dot_product_attention` becomes a single op that
`onnxruntime-web` does not implement on every backend.

## Getting the model and the dataset

Neither is in this repository. The training checkpoint is 973 MB and the
exported model is 162 MB — both over GitHub's 100 MB per-file limit — and the
dataset parquet is 413 MB. The repo carries the code plus the small artifacts
needed to run it: the tokenizer and the transliteration map.

```bash
# A. train it yourself -- the corpus is fetched automatically
python train.py

# B. or fetch the published weights into ./export/
pip install huggingface_hub
python -c "from huggingface_hub import snapshot_download; snapshot_download('hasyarshad/roman-urdu-translator', local_dir='export')"
```

`serve.py` and everything under `scripts/` need only `export/`, so option B is
enough unless you intend to resume training.

## Deployment: the model runs in the browser

The training checkpoint is 973 MB because it carries optimiser state.
`export_model.py` strips that and stores fp16 weights, giving a 162 MB
self-contained artifact — weights, tokenizer, transliteration map, and the
config needed to rebuild the architecture. That is what goes to the Hub.

From there the demo needs no server at all:

```bash
python export_model.py --half              # checkpoint  -> export/
python scripts/export_onnx.py              # export/     -> web/model/  (ONNX + int8)
python scripts/check_onnx.py               # verify against PyTorch
python scripts/check_tokenizer.py          # generate tokenizer cases
node    scripts/check_tokenizer.mjs        # verify the JS port
```

Two graphs are exported rather than one. ONNX has no natural way to express
"loop until `[EOS]`" without a `Loop` op that the web runtime handles poorly,
so the encoder and a single decode step are separate graphs and the loop
lives in JavaScript. The decoder returns logits for the **last position
only**: greedy decoding never reads the others, and the projection head is
512x24k, so slicing before it rather than after turns the heaviest op in the
model from `(T x 512) @ (512 x 24k)` into `(1 x 512) @ (512 x 24k)` on every
step.

### Does it still give the same answers?

Checked, not assumed. A tokenizer that is subtly wrong does not raise — it
just makes the model look worse in the browser.

| Check | Result |
|---|---|
| ONNX vs PyTorch, one forward pass | ~1e-5 max abs difference |
| Full greedy decode, fp32 **and** int8 | 6/6 output strings identical |
| JS tokenizer vs the Rust one | 2033/2033 encode and decode |
| Live page in a real browser | 4/4 identical, 0.11-0.20 s each |

int8 costs nothing measurable here and halves the download: 32 MB encoder +
51 MB decoder, against ~166 MB for fp16.

### Publishing

```bash
python scripts/upload_weights.py --token hf_xxx    # export/ -> Hub model repo
hf upload hasyarshad/roman-urdu-translator web/ . --type space   --exclude "model/encoder.onnx" --exclude "model/decoder.onnx"
```

The two exclusions matter: `scripts/export_onnx.py` writes both the fp32 graphs
(326 MB, kept locally for debugging) and the int8 pair the page actually
loads.

## What was optimised

Starting point was a reference English→Italian implementation.

| Area | Before | After |
|---|---|---|
| Padding | every sentence padded to `seq_len=350` | padded per batch to its own longest sentence, rounded to a multiple of 8 |
| Tokenisation | re-tokenised every `__getitem__` | tokenised once via the Rust batch encoder |
| Tokenizer | word-level, one per language | joint byte-level BPE — Roman Urdu has no standard spelling (*hai/hy/hae*), so word-level would explode the vocab and still emit `[UNK]` |
| Attention | always materialised the score matrix | fused `scaled_dot_product_attention`, explicit kernel retained for visualisation and for the ONNX export |
| Precision | fp32 | bf16 autocast + TF32 (310k tokens/s on one RTX 5090) |
| Validation decoding | greedy, `batch_size=1` | batched, finished rows frozen on `[PAD]`, scored per direction |
| Progress | `tqdm` | plain `print`; one rewriting line on a TTY, discrete lines when piped |
| Metrics | TensorBoard + a wandb copy of the script | one `metrics.csv` |
| LR schedule | constant (`LambdaLR` imported, never used) | warmup + inverse-sqrt decay, gradient clipping, early stopping |

Correctness fixes: `BLEUScore` was fed bare strings as references (torchmetrics treated
every *character* as a reference); over-long pairs raised `ValueError` mid-epoch;
`latest_weights_file_path` mistook `tmodel_best.pt` for the newest epoch; `translate.py`
ran at import time and fed the model a tensor with no batch dimension; `torch.has_mps` no
longer exists; the cross-attention heat-map had its axes swapped; attached punctuation
(`ہیں?`) defeated transliteration; and `pad_to_multiple_of` rounded a 350-token sequence
to 352, overflowing the positional encoding table two thirds of the way into an epoch.

## Limitations

- **Roman Urdu spelling is inconsistent.** The transliterated portion uses one canonical
  spelling per word, while the `urd_Latn` portion carries authentic human variation, so
  the model mixes conventions (*wo/woh*, *ye/yeh*, *main/mein*).
- **The character fallback (1.7%) loses short vowels**, because Urdu does not write them.
- **`urd_Latn` English is machine-translated** upstream, not human-written.
- **Web-derived text.** An adult-content blocklist is applied; filtering is not exhaustive.
- `kal` means both *yesterday* and *tomorrow*; the model gets this wrong.
- opus-100 is still used for local training but excluded from the published dataset —
  it carries no stated licence.

## Roadmap

- Train longer: validation loss was still falling at the epoch cap.
- KV cache in the decoder. Each browser decode step currently re-reads the
  whole prefix; a cache would make long sentences noticeably faster.
- Beam search; length-grouped batching.
- WebGPU backend for the demo, with the WASM path kept as the fallback.

## Credit

Model implementation follows Umar Jamil's
[Coding a Transformer from scratch](https://github.com/hkproj/pytorch-transformer).
The corpus construction, transliteration mining, filtering pipeline, bidirectional
training, decoding and tooling are my own.

Upstream data: [FineTranslations](https://huggingface.co/datasets/HuggingFaceFW/finetranslations)
(ODC-BY) · [Roman-Urdu-Parl](https://huggingface.co/datasets/Mavkif/Roman-Urdu-Parl-split)
(Apache-2.0) · [Tatoeba](https://huggingface.co/datasets/mteb/tatoeba-bitext-mining) (CC-BY).
