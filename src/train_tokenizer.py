"""Train NyayaLM's byte-level BPE tokenizer from scratch (PLAN.md section 5).

Uses only the `tokenizers` library's BPE trainer; no pretrained vocabulary. Trains on ~2 GB of text,
half legal (SC + HC in proportion to their size) and half FineWeb-Edu, all from the training splits.
Writes tokenizer/nyaya_bpe_32k.json.
"""
import json, os, random
from tokenizers import Regex, Tokenizer, models, normalizers, pre_tokenizers, decoders, trainers

VOCAB = 32000
SPECIALS = ["<|endoftext|>", "<|pad|>", "<|sep|>", "<|task_rr|>", "<|task_ner|>", "<|task_lsi|>",
            "<|task_summ|>", "<|summary|>", "<|reserved_0|>", "<|reserved_1|>"]  # ids 0-9
SAMPLE_BYTES = {"sc": 700_000_000, "hc": 300_000_000, "web": 1_000_000_000}


# GPT-2's split pattern, except numbers are chunks of at most 3 digits that keep their leading space,
# so " 302" can be one token instead of " " + "3" + "0" + "2".
GROUPED = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}{1,3}| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def build(digits="grouped"):
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFKC()
    if digits == "single":
        # Every digit on its own, then GPT-2-style byte-level splitting.
        tok.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Digits(individual_digits=True),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True),
        ])
    else:
        tok.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(GROUPED), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ])
    tok.decoder = decoders.ByteLevel()
    return tok


def sample_texts(seed=1337):
    rng = random.Random(seed)
    for src, budget in SAMPLE_BYTES.items():
        path = f"data/final/{src}_train.jsonl"
        size = os.path.getsize(path)
        keep = min(1.0, budget / size)
        got = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                if rng.random() > keep:
                    continue
                t = json.loads(line)["text"]
                got += len(t.encode("utf-8"))
                yield t
                if got >= budget:
                    break
        print(f"{src}: sampled {got/1e6:.0f} MB", flush=True)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--digits", choices=["grouped", "single"], default="grouped")
    ap.add_argument("--out", default="tokenizer/nyaya_bpe_32k.json")
    a = ap.parse_args()
    tok = build(a.digits)
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB,
        min_frequency=2,
        special_tokens=SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tok.train_from_iterator(sample_texts(), trainer=trainer)
    os.makedirs("tokenizer", exist_ok=True)
    tok.save(a.out)
    assert [tok.token_to_id(s) for s in SPECIALS] == list(range(len(SPECIALS))), "special token ids moved"
    print("vocab size", tok.get_vocab_size())


if __name__ == "__main__":
    main()
