import sys
import torch

from config import JOINT_TAG, apply_overrides, get_checkpoint_path, get_config, get_tokenizer_path
from dataset import DIRECTION_TOKENS, causal_mask
from model import build_transformer

# High-frequency Roman Urdu words that are not also English words. One hit is enough
# to decide the input is Roman Urdu rather than English, which is all the direction
# detection needs -- the two languages share an alphabet but almost no vocabulary.
# Deliberately excludes tokens that are valid English too (is, us, the, may, main, kar).
ROMAN_URDU_MARKERS = frozenset("""
    hai hain hy hae ha ho hoon hon hun tha thi thay thi
    ka ki ke ko se mein men aur wo woh yeh ye yh kya kyun kyunki
    nahi nahin nai naheen tum aap tumhara tumhari aapka aapki
    mera meri mere tera teri uska uski unka unki apna apni apne
    raha rahi rahe rahay kiya karna karta karti kartay karte
    bohat bahut boht bhi sirf magar lekin phir abhi kabhi
    wahan yahan idhar udhar jata jati jatay hota hoti hotay
    hoga hogi honge chahiye zaroor bilkul acha achi achay
    pyara pyari larka larki larkay admi aurat bacha bachay
    khana pani ghar dost bhai behan waqt kaam baat log
    kaise kaisay kitna kitni thora zyada jaldi ajj kal
""".split())

def detect_target_language(sentence: str) -> str:
    """Guess which way to translate: returns the language code to translate *into*.

    'ur' means the input looked like English, so produce Roman Urdu; 'en' means the
    input looked like Roman Urdu, so produce English.
    """
    words = {word.strip('.,!?;:"\'()').lower() for word in sentence.split()}
    return 'en' if words & ROMAN_URDU_MARKERS else 'ur'

@torch.no_grad()
def greedy_decode(model, source, source_mask, tokenizer, max_len, device):
    """Generate translations for a whole batch at once, greedily.

    The original version only handled a batch of one, which made validation dominate
    epoch time. Here every sentence in the batch advances one token per step and
    finished rows are frozen on [PAD], so a batch of 32 costs roughly what a single
    sentence used to.

    The translation direction is already encoded in `source` (its first token is the
    direction tag), so nothing extra is needed here.

    Returns a (batch, generated_len) tensor of token ids, [SOS] first.
    """
    sos_idx = tokenizer.token_to_id('[SOS]')
    eos_idx = tokenizer.token_to_id('[EOS]')
    pad_idx = tokenizer.token_to_id('[PAD]')

    # Precompute the encoder output and reuse it for every step
    encoder_output = model.encode(source, source_mask)

    # Initialize the decoder input with the sos token
    batch_size = source.size(0)
    decoder_input = torch.full((batch_size, 1), sos_idx, dtype=torch.int64, device=device)
    # Tracks which rows have already emitted [EOS] and must stop growing
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

    while decoder_input.size(1) < max_len:
        # Build the causal mask for the target prefix generated so far
        decoder_mask = causal_mask(decoder_input.size(1), device=device)

        # Calculate output and project only the last position to the vocabulary
        out = model.decode(encoder_output, source_mask, decoder_input, decoder_mask)
        logits = model.project(out[:, -1])  # (batch, vocab_size)

        # Get next token: greedy means simply take the arg-max
        next_token = logits.argmax(dim=-1)  # (batch)
        # Rows that already produced [EOS] keep emitting padding
        next_token = torch.where(finished, torch.full_like(next_token, pad_idx), next_token)
        decoder_input = torch.cat([decoder_input, next_token.unsqueeze(1)], dim=1)

        finished |= next_token == eos_idx
        if bool(finished.all()):
            break

    return decoder_input

def decode_tokens(tokenizer, token_ids) -> str:
    """Turn one row of generated ids into a clean string, dropping the special tokens."""
    special = ["[SOS]", "[EOS]", "[PAD]", "[UNK]", *DIRECTION_TOKENS.values()]
    special_ids = {tokenizer.token_to_id(token) for token in special}
    kept = [int(i) for i in token_ids if int(i) not in special_ids]
    return tokenizer.decode(kept).strip()

def load_for_inference(config, device):
    """Load the joint tokenizer and the trained weights needed to translate."""
    tokenizer_path = get_tokenizer_path(config, JOINT_TAG)
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"Tokenizer '{tokenizer_path}' not found. Run `python train.py` first.")

    # Imported here so the module stays importable without loading the extras early
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    # One shared vocabulary: English and Roman Urdu are both Latin script
    vocab_size = tokenizer.get_vocab_size()
    model = build_transformer(
        vocab_size,
        vocab_size,
        config['seq_len'],
        config['seq_len'],
        d_model=config['d_model'],
        N=config['num_layers'],
        h=config['num_heads'],
        dropout=config['dropout'],
        d_ff=config['d_ff'],
        use_flash=config['use_flash_attention'],
    ).to(device)

    # Prefer the best checkpoint by validation loss, then fall back to the newest epoch
    model_filename = get_checkpoint_path(config, 'best') or get_checkpoint_path(config, 'latest')
    if model_filename is None:
        raise FileNotFoundError("No checkpoint found. Run `python train.py` first.")
    print(f"Loading weights from {model_filename}")
    state = torch.load(model_filename, map_location=device, weights_only=True)
    model.load_state_dict(state['model_state_dict'])
    model.eval()

    return model, tokenizer

def encode_source(sentence: str, tokenizer, to_lang: str, seq_len: int, device):
    """Tag the sentence with its target language and add the batch dimension.

    No padding is needed at inference time: the batch holds a single sentence, so the
    mask is all-ones and the tensor is exactly as long as the sentence.
    """
    ids = tokenizer.encode(sentence).ids
    # Leave room for the direction tag and [EOS] rather than crashing on a long input
    ids = ids[: seq_len - 2]
    tag_id = tokenizer.token_to_id(DIRECTION_TOKENS[to_lang])
    source = torch.tensor(
        [tag_id] + ids + [tokenizer.token_to_id('[EOS]')],
        dtype=torch.int64,
        device=device,
    ).unsqueeze(0)                                  # (1, src_len)
    source_mask = torch.ones((1, 1, 1, source.size(1)), dtype=torch.bool, device=device)
    return source, source_mask

def translate(sentence, to='auto', config=None, model=None, tokenizer=None, device=None, verbose=True):
    """Translate English -> Roman Urdu or Roman Urdu -> English.

    `to` is 'en', 'ur', or 'auto' to pick the direction from the input. Arabic-script
    Urdu is accepted too: it gets romanised first, then translated to English.

    The loaded model and tokenizer can be passed in so an interactive session pays the
    (slow) load cost only once.
    """
    config = config or get_config()
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if model is None:
        model, tokenizer = load_for_inference(config, device)

    sentence = str(sentence).strip()
    original = sentence

    # Arabic-script input: romanise it, since the model has only ever seen Roman Urdu
    from urdu import _URDU_RUN, get_transliterator, normalize_urdu
    if _URDU_RUN.search(sentence):
        transliterator = get_transliterator(config, verbose=False)
        sentence = transliterator.transliterate(normalize_urdu(sentence))
        to = 'en' if to == 'auto' else to

    if to == 'auto':
        to = detect_target_language(sentence)

    source, source_mask = encode_source(sentence, tokenizer, to, config['seq_len'], device)
    max_len = min(config['seq_len'], source.size(1) + config['val_max_new_tokens'])
    token_ids = greedy_decode(model, source, source_mask, tokenizer, max_len, device)
    prediction = decode_tokens(tokenizer, token_ids[0])

    if verbose:
        direction = 'en -> roman urdu' if to == 'ur' else 'roman urdu -> en'
        print(f"{'DIRECTION: ':>12}{direction}")
        if sentence != original:
            print(f"{'INPUT: ':>12}{original}")
            print(f"{'ROMANISED: ':>12}{sentence}")
        else:
            print(f"{'SOURCE: ':>12}{sentence}")
        print(f"{'PREDICTED: ':>12}{prediction}")

    return prediction

def main(argv):
    """Usage: python translate.py "a sentence" [--to en|ur|auto] [--interactive]"""
    config = get_config()

    # Everything before the first '--' option is the sentence to translate
    positional = []
    while argv and not argv[0].startswith('--'):
        positional.append(argv.pop(0))

    interactive = '--interactive' in argv
    if interactive:
        argv.remove('--interactive')

    # --to is ours, not a config key, so pull it out before the config overrides
    to = 'auto'
    if '--to' in argv:
        index = argv.index('--to')
        to = argv[index + 1] if index + 1 < len(argv) else ''
        del argv[index:index + 2]
        if to not in ('en', 'ur', 'auto'):
            raise ValueError("--to must be 'en', 'ur' or 'auto'")
    apply_overrides(config, argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    model, tokenizer = load_for_inference(config, device)
    loaded = dict(config=config, model=model, tokenizer=tokenizer, device=device)

    if interactive:
        print("Type English or Roman Urdu; the direction is detected automatically.")
        print("Ctrl-D or 'quit' to exit.")
        while True:
            try:
                line = input("\n> ").strip()
            except EOFError:
                break
            if line in ("quit", "exit"):
                break
            if line:
                translate(line, to=to, **loaded)
        return

    sentence = " ".join(positional) or "wo larki pyari ha"
    translate(sentence, to=to, **loaded)

if __name__ == '__main__':
    try:
        main(sys.argv[1:])
    except (KeyError, ValueError, FileNotFoundError) as error:
        # Missing weights or a typo in a --flag should read as a one-line message
        sys.exit(f"Error: {error}")
