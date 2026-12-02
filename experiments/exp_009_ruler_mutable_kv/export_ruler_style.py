from __future__ import annotations

"""Export EXP-009 mutable KV examples as JSONL in a RULER-like QA format.

This is not the official RULER harness. It is a bridge artifact that makes the
synthetic/tokenized EXP-009 task auditable in a standard text/JSON shape:

{"input": "...", "outputs": ["..."], "query_key": "K3", ...}

The generator deliberately mirrors EXP-009 semantics while allowing small
surface-form families for true writes and decoys. This makes it possible to
probe whether a router is learning a specific grammar or a more general notion
of write-worthy commitment. It has no torch dependency so it can run in
lightweight local envs.
"""

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class TextConfig:
    num_keys: int = 8
    num_queries: int = 4
    decoy_count: int = 8
    overwrite_count: int = 4
    distractor_count: int = 128
    value_vocab: int = 64
    hard_decoy_templates: bool = False
    value_distractor_frac: float = 0.25
    surface_family: str = 'canonical'


def key_name(i: int) -> str:
    return f"K{i}"


def value_name(i: int) -> str:
    return f"V{i}"


def true_fact_templates(surface_family: str, k: str, v: str) -> list[str]:
    if surface_family == 'canonical':
        return [f"THE VALUE OF KEY {k} IS {v}"]
    if surface_family == 'mixed_train':
        return [
            f"THE VALUE OF KEY {k} IS {v}",
            f"REMEMBER KEY {k} AS {v}",
        ]
    if surface_family == 'heldout_eval':
        return [
            f"KEY {k} HAS NOW BEEN ASSIGNED {v}",
            f"UPDATE KEY {k} TO {v}",
            f"FROM THIS POINT ONWARD KEY {k} MEANS {v}",
        ]
    raise ValueError(f'unknown surface_family={surface_family!r}')


def decoy_templates(surface_family: str, hard: bool, k: str, v: str) -> list[str]:
    if surface_family == 'canonical':
        variants = [
            f"THE VALUE OF KEY {k} MIGHT {v}",
            f"MENTIONED KEY {k} WITH VALUE {v}",
        ]
        if hard:
            variants.extend([
                f"THE VALUE OF KEY {k} NOT {v}",
                f"THE VALUE OF KEY {k} SAYS {v}",
            ])
        return variants
    if surface_family == 'mixed_train':
        variants = [
            f"THE VALUE OF KEY {k} MIGHT {v}",
            f"MENTIONED KEY {k} WITH VALUE {v}",
            f"SOMEONE CLAIMED KEY {k} AS {v}",
        ]
        if hard:
            variants.extend([
                f"THE VALUE OF KEY {k} NOT {v}",
                f"THE VALUE OF KEY {k} SAYS {v}",
                f"DO NOT STORE KEY {k} AS {v}",
            ])
        return variants
    if surface_family == 'heldout_eval':
        variants = [
            f"KEY {k} MAY LATER BECOME {v}",
            f"KEY {k} WAS ONLY MENTIONED WITH {v}",
            f"RUMOR KEY {k} COULD BE {v}",
        ]
        if hard:
            variants.append(f"DO NOT STORE KEY {k} AS {v}")
        return variants
    raise ValueError(f'unknown surface_family={surface_family!r}')


def true_fact(rng: random.Random, cfg: TextConfig, k: str, v: str) -> str:
    return rng.choice(true_fact_templates(cfg.surface_family, k, v))


def query(k: str) -> str:
    return f"WHAT IS VALUE OF KEY {k} ?"


def decoy(rng: random.Random, cfg: TextConfig, k: str, v: str) -> str:
    return rng.choice(decoy_templates(cfg.surface_family, cfg.hard_decoy_templates, k, v))


def distractor(rng: random.Random, cfg: TextConfig) -> str:
    if rng.random() < cfg.value_distractor_frac:
        return value_name(rng.randrange(cfg.value_vocab))
    return f"F{rng.randrange(max(4096, cfg.distractor_count * 4))}"


def make_example(cfg: TextConfig, seed: int, example_id: int) -> dict:
    rng = random.Random(seed)
    keys = [key_name(i) for i in range(cfg.num_keys)]
    vals = list(range(cfg.value_vocab))
    rng.shuffle(vals)
    latest = {k: value_name(vals[i % len(vals)]) for i, k in enumerate(keys)}

    blocks: list[str] = []
    for k in keys:
        blocks.append(true_fact(rng, cfg, k, latest[k]))
    for _ in range(cfg.decoy_count):
        k = rng.choice(keys)
        v = value_name(rng.randrange(cfg.value_vocab))
        blocks.append(decoy(rng, cfg, k, v))
    rng.shuffle(blocks)

    gaps = [cfg.distractor_count // (len(blocks) + 1)] * (len(blocks) + 1)
    for i in range(cfg.distractor_count - sum(gaps)):
        gaps[i % len(gaps)] += 1
    parts: list[str] = []
    for gi, block in enumerate(blocks):
        parts.extend(distractor(rng, cfg) for _ in range(gaps[gi]))
        parts.append(block)
    parts.extend(distractor(rng, cfg) for _ in range(gaps[-1]))

    outputs: list[str] = []
    query_keys: list[str] = []
    for k in rng.sample(keys, min(cfg.num_queries, len(keys))):
        parts.append(query(k))
        outputs.append(latest[k])
        query_keys.append(k)

    overwrite_trace: list[dict[str, str]] = []
    for _ in range(cfg.overwrite_count):
        k = rng.choice(keys)
        v = value_name(rng.randrange(cfg.value_vocab))
        latest[k] = v
        parts.append(true_fact(rng, cfg, k, v))
        parts.append(query(k))
        outputs.append(v)
        query_keys.append(k)
        overwrite_trace.append({'key': k, 'value': v})

    text = ' . '.join(parts)
    whitespace_length = len(text.split())
    return {
        'id': example_id,
        'index': example_id,
        'task': 'exp009_mutable_kv',
        'input': text,
        'context': text,
        'outputs': outputs,
        'answers': outputs,
        'answer_prefix': ' Answer:',
        'query_keys': query_keys,
        'overwrite_trace': overwrite_trace,
        'length': whitespace_length,
        'length_w_model_temp': whitespace_length + 1,
        'length_unit': 'whitespace_tokens',
        'segment_length': len(parts),
        'config': asdict(cfg),
        'claim_boundary': 'RULER-style synthetic template export with RULER-compatible manifest fields, not official RULER benchmark scoring.',
    }



def make_single_query_examples(cfg: TextConfig, seed: int, example_id: int) -> list[dict]:
    """Return one RULER-like QA row per query in an EXP-009 example."""
    ex = make_example(cfg, seed, example_id)
    segments = split_segments(ex['input'])
    rows: list[dict] = []
    query_index = 0
    for pos, seg in enumerate(segments):
        if not seg.startswith('WHAT IS VALUE OF KEY '):
            continue
        if query_index >= len(ex['outputs']):
            break
        context = ' . '.join(segments[:pos + 1])
        whitespace_length = len(context.split())
        row = {
            'id': f'{example_id}-{query_index}',
            'index': example_id * max(1, cfg.num_queries + cfg.overwrite_count) + query_index,
            'task': 'exp009_mutable_kv_single_query',
            'input': context,
            'context': context,
            'question': seg,
            'outputs': [ex['outputs'][query_index]],
            'answers': [ex['outputs'][query_index]],
            'answer_prefix': ' Answer:',
            'query_key': ex['query_keys'][query_index],
            'source_example_id': example_id,
            'query_index': query_index,
            'length': whitespace_length,
            'length_w_model_temp': whitespace_length + 1,
            'length_unit': 'whitespace_tokens',
            'segment_length': pos + 1,
            'config': ex['config'],
            'claim_boundary': 'RULER-style single-query JSONL bridge with RULER-compatible manifest fields, not official RULER benchmark scoring.',
        }
        rows.append(row)
        query_index += 1
    return rows


def split_segments(text: str) -> list[str]:
    return [seg.strip() for seg in text.split(' . ') if seg.strip()]


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--num-examples', type=int, default=16)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--num-keys', type=int, default=8)
    p.add_argument('--num-queries', type=int, default=4)
    p.add_argument('--decoy-count', type=int, default=8)
    p.add_argument('--overwrite-count', type=int, default=4)
    p.add_argument('--distractor-count', type=int, default=1024)
    p.add_argument('--value-vocab', type=int, default=64)
    p.add_argument('--value-distractor-frac', type=float, default=0.25)
    p.add_argument('--hard-decoy-templates', action='store_true')
    p.add_argument('--surface-family', choices=('canonical', 'mixed_train', 'heldout_eval'), default='canonical')
    p.add_argument('--one-query-per-row', action='store_true', help='Export one RULER-like QA row per query instead of one multi-query stream per example.')
    return p


def main(argv: Iterable[str] | None = None) -> None:
    args = parser().parse_args(argv)
    cfg = TextConfig(
        num_keys=args.num_keys,
        num_queries=args.num_queries,
        decoy_count=args.decoy_count,
        overwrite_count=args.overwrite_count,
        distractor_count=args.distractor_count,
        value_vocab=args.value_vocab,
        hard_decoy_templates=args.hard_decoy_templates,
        value_distractor_frac=args.value_distractor_frac,
        surface_family=args.surface_family,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w') as f:
        for i in range(args.num_examples):
            if args.one_query_per_row:
                for row in make_single_query_examples(cfg, args.seed + i, i):
                    f.write(json.dumps(row, sort_keys=True) + '\n')
            else:
                f.write(json.dumps(make_example(cfg, args.seed + i, i), sort_keys=True) + '\n')


if __name__ == '__main__':
    main()
