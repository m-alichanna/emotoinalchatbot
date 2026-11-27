import torch
from torch.utils.data import Dataset

# One tag per translation direction, prepended to the encoder input. This is the
# trick from Johnson et al. 2017 ("Google's Multilingual NMT System"): a single model
# learns both directions, and the tag tells it which language to emit. The tag names
# the *target*, so "[2UR] the girl is pretty" asks for Roman Urdu out.
DIRECTION_TOKENS = {"en": "[2EN]", "ur": "[2UR]"}

class BilingualDataset(Dataset):
    """English <-> Roman Urdu pairs, expanded into both translation directions.

    Because Roman Urdu is Latin script, both sides share one tokenizer and one
    vocabulary; the only thing distinguishing the directions is the leading tag.
    Each corpus row therefore yields two training samples (en->ur and ur->en) when
    `bidirectional` is set, which is why one training run gives a model that
    translates either way.

    Two deliberate departures from the naive implementation:

    1. Every sentence is tokenised **once**, in the constructor, using the tokenizers
       library's batch encoder, rather than once per sample per epoch.
    2. Nothing is padded here. Padding is the collator's job (see BilingualCollator)
       so each batch is only as wide as its own longest sentence.

    Pairs that do not fit in seq_len are dropped up front rather than raising
    mid-epoch, and the count is exposed as `num_skipped` for the training log.
    """

    def __init__(self, ds, tokenizer, lang_src, lang_tgt, seq_len, bidirectional=True):
        super().__init__()
        self.seq_len = seq_len
        self.tokenizer = tokenizer
        self.lang_src = lang_src
        self.lang_tgt = lang_tgt

        self.sos_token_id = tokenizer.token_to_id("[SOS]")
        self.eos_token_id = tokenizer.token_to_id("[EOS]")
        self.pad_token_id = tokenizer.token_to_id("[PAD]")

        # Pull the raw strings out of the dataset first, then hand them to the Rust
        # tokenizer in one batch call. Reading the whole column at once is far faster
        # than 750k individual row lookups; a torch Subset does not support that, so
        # fall back to iterating for the random-split case.
        try:
            translations = ds['translation']
        except (TypeError, KeyError):
            translations = [item['translation'] for item in ds]
        src_texts = [pair[lang_src] for pair in translations]
        tgt_texts = [pair[lang_tgt] for pair in translations]
        src_encodings = tokenizer.encode_batch(src_texts)
        tgt_encodings = tokenizer.encode_batch(tgt_texts)

        # Directions to generate: (source lang, target lang, id of the target's tag)
        directions = [(lang_src, lang_tgt)]
        if bidirectional:
            directions.append((lang_tgt, lang_src))

        self.samples = []
        self.num_skipped = 0
        for src_text, tgt_text, src_enc, tgt_enc in zip(src_texts, tgt_texts, src_encodings, tgt_encodings):
            for direction_src, direction_tgt in directions:
                # Swap the roles for the reverse direction
                forward = direction_src == lang_src
                a_ids, b_ids = (src_enc.ids, tgt_enc.ids) if forward else (tgt_enc.ids, src_enc.ids)
                a_text, b_text = (src_text, tgt_text) if forward else (tgt_text, src_text)
                # The encoder input carries the direction tag and [EOS] (2 extra
                # tokens); the decoder input carries [SOS] and the label [EOS] (1 each).
                if len(a_ids) + 2 > seq_len or len(b_ids) + 1 > seq_len:
                    self.num_skipped += 1
                    continue
                tag_id = tokenizer.token_to_id(DIRECTION_TOKENS[direction_tgt])
                self.samples.append((tag_id, a_ids, b_ids, a_text, b_text, direction_tgt))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        tag_id, src_ids, tgt_ids, src_text, tgt_text, direction = self.samples[idx]

        # Direction tag, the source sentence, then </s>
        encoder_input = torch.tensor([tag_id] + src_ids + [self.eos_token_id], dtype=torch.int64)
        # Add only <s>: the decoder is fed the target shifted right by one position
        decoder_input = torch.tensor([self.sos_token_id] + tgt_ids, dtype=torch.int64)
        # Add only </s>: the label is what the decoder must predict at each position
        label = torch.tensor(tgt_ids + [self.eos_token_id], dtype=torch.int64)

        # decoder_input[i] must predict label[i], so the two have to line up exactly
        assert decoder_input.size(0) == label.size(0)

        return {
            "encoder_input": encoder_input,  # (src_len)
            "decoder_input": decoder_input,  # (tgt_len)
            "label": label,                  # (tgt_len)
            "src_text": src_text,
            "tgt_text": tgt_text,
            "direction": direction,          # which language this sample asks for
        }


class BilingualCollator:
    """Pads a list of samples into rectangular batches and builds the attention masks.

    Written as a class rather than a closure so it can be pickled and sent to
    dataloader worker processes on every platform.
    """

    def __init__(self, pad_token_id: int, pad_to_multiple_of: int = 8, max_seq_len: int = None):
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = max(1, pad_to_multiple_of)
        # Rounding the width up must never exceed seq_len, or the padded batch would
        # be longer than the positional encoding table. A sequence of exactly 350
        # tokens rounds to 352 and used to crash the forward pass ~two thirds of the
        # way into an epoch, whenever a near-maximum-length pair finally showed up.
        self.max_seq_len = max_seq_len

    def __call__(self, batch):
        encoder_input = self._pad([sample["encoder_input"] for sample in batch])
        decoder_input = self._pad([sample["decoder_input"] for sample in batch])
        label = self._pad([sample["label"] for sample in batch])

        # (batch, 1, 1, src_len): broadcasts across heads and query positions, so a
        # padded *key* is invisible to every query in both self- and cross-attention.
        encoder_mask = (encoder_input != self.pad_token_id).unsqueeze(1).unsqueeze(1)

        # (batch, 1, tgt_len, tgt_len): hide padded keys AND anything to the right of
        # the current position, so the decoder cannot read the answer it is predicting.
        pad_mask = (decoder_input != self.pad_token_id).unsqueeze(1).unsqueeze(1)
        decoder_mask = pad_mask & causal_mask(decoder_input.size(1))

        return {
            "encoder_input": encoder_input,  # (batch, src_len)
            "decoder_input": decoder_input,  # (batch, tgt_len)
            "encoder_mask": encoder_mask,    # (batch, 1, 1, src_len)
            "decoder_mask": decoder_mask,    # (batch, 1, tgt_len, tgt_len)
            "label": label,                  # (batch, tgt_len)
            "src_text": [sample["src_text"] for sample in batch],
            "tgt_text": [sample["tgt_text"] for sample in batch],
            "direction": [sample["direction"] for sample in batch],
        }

    def _pad(self, sequences):
        """Right-pad 1-D tensors to a common length that is tensor-core friendly."""
        longest = max(sequence.size(0) for sequence in sequences)
        # Rounding the width up keeps GPU matmul shapes aligned and, as a bonus,
        # limits how many distinct shapes torch.compile has to specialise for.
        remainder = longest % self.pad_to_multiple_of
        max_len = longest + (self.pad_to_multiple_of - remainder) if remainder else longest
        if self.max_seq_len is not None:
            # Never exceed seq_len. Clamping is always safe: the dataset already
            # guarantees every sequence fits, so `longest` <= seq_len <= max_len.
            max_len = max(longest, min(max_len, self.max_seq_len))

        padded = torch.full((len(sequences), max_len), self.pad_token_id, dtype=torch.int64)
        for row, sequence in enumerate(sequences):
            padded[row, :sequence.size(0)] = sequence
        return padded


def causal_mask(size, device=None):
    """Lower-triangular (size, size) boolean mask, True where attention is allowed.

    Shaped (1, size, size) so it broadcasts over the batch dimension.
    """
    mask = torch.ones((1, size, size), dtype=torch.bool, device=device)
    return torch.tril(mask)
