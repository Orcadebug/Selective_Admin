#!/usr/bin/env python3
"""Export EXP-009-style frozen JSONL using VERBATIM official RULER niah templates.

Templates are copied verbatim from NVIDIA/RULER scripts/data/synthetic/constants.py
and niah.py (needle sentence + task template + answer prefix). Documented
deviations from the official harness (kept minimal and stated in claim notes):
  - values come from the model's 64-value vocabulary rendered as digits,
    because the tiny classifier head predicts only those tokens;
  - haystack filler is synthetic filler tokens rather than Paul Graham essays;
  - optional repeated keys with different values add overwrite semantics
    (RULER multiquery asks multiple needles; we additionally support
    same-key-later-value to keep the mutable-KV family comparable).

The output rows follow the frozen protocol schema (config block + input +
outputs) so the existing locked scorer/summarizer work unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

NEEDLE = "One of the special magic {type_needle_v} for {key} is: {value}."
TASK_TEMPLATE = (
    "Some special magic {type_needle_v} are hidden within the following text. "
    "Make sure to memorize it. I will quiz you about the {type_needle_v} afterwards.\n{context}\n"
    "What are all the special magic {type_needle_v} for {query} mentioned in the provided text?"
)
ANSWER_PREFIX = " The special magic {type_needle_v} for {query} mentioned in the provided text are"


def build_row(rng: random.Random, row_id: int, seq_words: int, num_keys: int,
              overwrite_count: int, decoy_count: int, value_vocab: int,
              hard_decoys: bool) -> dict:
    # Keys and values live in the small controlled vocabs; rendering stays official.
    # Keys use the repo's controlled surface K<i> (tokenizer KEY_RE ^K\d+$).
    keys = [f"K{i}" for i in range(num_keys)]
    values = [str(rng.randrange(value_vocab)) for _ in range(num_keys)]
    facts = list(zip(keys, values))
    # overwrites: repeat some keys later with fresh values (mutable-KV semantics)
    ow_pairs = []
    for i in rng.sample(range(num_keys), min(overwrite_count, num_keys)):
        nv = str(rng.randrange(value_vocab))
        while len(nv) < 1 or nv == values[i]:
            nv = str(rng.randrange(value_vocab))
        ow_pairs.append((keys[i], nv))
        values[i] = nv

    needle_sents = [NEEDLE.format(type_needle_v="numbers", key=k, value=v) for k, v in facts]
    ow_sents = [NEEDLE.format(type_needle_v="numbers", key=k, value=v) for k, v in ow_pairs]
    decoy_sents = []
    for _ in range(decoy_count):
        k = rng.choice(keys)
        wrong_op = rng.choice(["MIGHT", "NOT", "SAYS"]) if hard_decoys else "MIGHT"
        dv = str(rng.randrange(value_vocab))
        decoy_sents.append(
            f"One of the special magic numbers for {k} is: {dv}."
            .replace(" is:", f" {wrong_op}:")
        )

    events = [(s, True) for s in needle_sents] + [(s, False) for s in decoy_sents]
    rng.shuffle(events)
    # interleave: fillers between event sentences, overwrites later than originals
    pieces: list[str] = []
    total_fillers = max(seq_words - sum(len(s.split()) for s, _ in events) - sum(len(s.split()) for s in ow_sents), 0)
    fill_budget = total_fillers
    n_blocks = len(events) + 1
    per_block = fill_budget // n_blocks
    filler_word = "the"
    for idx in range(len(events)):
        # Filler blocks end with a period so sentence-splitting keeps
        # needles in their own segments.
        pieces.append(" ".join([filler_word] * max(per_block - 1, 0)) + "." if per_block >= 1 else "")
        pieces.append(events[idx][0])
    tail_fill = " ".join([filler_word] * max(fill_budget - per_block * len(events), 0))
    if tail_fill:
        pieces.append(tail_fill + ".")
    for s in ow_sents:
        pieces.append(s)
    context = " ".join(p for p in pieces if p)

    qkey = rng.choice(keys)
    # Question + answer prefix form one trailing sentence-segment so the
    # tokenizer's sentence splitter keeps it contiguous.
    full_input = (
        context + ' '
        + f"What are all the special magic numbers for {qkey} mentioned in the provided text? "
        + f"The special magic numbers for {qkey} mentioned in the provided text are"
    )

    latest = dict(facts + ow_pairs)
    # Protocol surfaces answers as V<n> (output_surface convention).
    outputs = ['V' + latest[qkey]]
    config = {
        "num_keys": num_keys,
        "num_queries": 1,
        "query_after_overwrites": False,
        "distractor_count": seq_words,
        "decoy_count": decoy_count,
        "overwrite_count": len(ow_pairs),
        "hard_decoy_templates": hard_decoys,
        "value_distractor_frac": 0.5,
        "value_vocab": value_vocab,
        "template": "official_ruler_niah_verbatim",
    }
    return {"id": f"ruler_official_{row_id}", "config": config, "input": full_input, "outputs": outputs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-examples", type=int, default=64)
    ap.add_argument("--seed", type=int, default=2001)
    ap.add_argument("--seq-len-target", type=int, default=4200, help='approx words in context')
    ap.add_argument("--num-keys", type=int, default=8)
    ap.add_argument("--overwrite-count", type=int, default=4)
    ap.add_argument("--decoy-count", type=int, default=16)
    ap.add_argument("--value-vocab", type=int, default=64)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for i in range(args.num_examples):
            row = build_row(rng, i, args.seq_len_target, args.num_keys,
                            args.overwrite_count, args.decoy_count, args.value_vocab, True)
            f.write(json.dumps(row) + "\n")
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(json.dumps({"out": str(out_path), "rows": args.num_examples, "sha256": sha}, indent=2))


if __name__ == "__main__":
    main()
