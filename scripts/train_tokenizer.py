"""Train a byte-level BPE tokenizer on the corpus.

    python -m scripts.train_tokenizer --jsonl corpus/pypi.jsonl --vocab-size 8192

Why not GPT-2's BPE: this environment cannot reach the OpenAI encoding host, and
a corpus-trained tokenizer is in any case the honest choice for a non-web corpus
-- GPT-2's merges are fitted to WebText, and using them here would waste vocabulary
on tokens this corpus never produces. Vocabulary size is also the dominant cost
term for a small model on CPU (the lm_head matmul), so 8k keeps runs affordable.

Trained ONCE, before the val/pool split, on a sample of documents. Every arm and
the validation set share it, so it cannot differ across arms.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


def iter_texts(jsonl: Path, limit: int | None, seed: int = 0):
    lines = Path(jsonl).read_text(errors="replace").splitlines()
    if limit and limit < len(lines):
        lines = random.Random(seed).sample(lines, limit)
    for line in lines:
        try:
            yield json.loads(line)["text"]
        except Exception:
            continue


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--jsonl", default="corpus/pypi.jsonl")
    p.add_argument("--vocab-size", type=int, default=8192)
    p.add_argument("--sample-docs", type=int, default=20000)
    p.add_argument("--out", default="corpus/tokenizer.json")
    args = p.parse_args()

    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tok.train_from_iterator(iter_texts(Path(args.jsonl), args.sample_docs), trainer)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tok.save(args.out)
    probe = "Install with pip install foo. See the documentation for details."
    ids = tok.encode(probe).ids
    print(f"[tok] vocab {tok.get_vocab_size()} -> {args.out}")
    print(f"[tok] probe: {len(probe)} chars -> {len(ids)} tokens "
          f"({len(probe)/len(ids):.2f} chars/token)")
    print(f"[tok] roundtrip ok: {tok.decode(ids) == probe}")


if __name__ == "__main__":
    main()
