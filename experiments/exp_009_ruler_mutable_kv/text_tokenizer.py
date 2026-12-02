from __future__ import annotations

"""Torch-free tokenizer bridge for EXP-009 RULER-style JSONL text.

The text export uses human-readable segments such as
"THE VALUE OF KEY K3 IS V17". The neural EXP-009 model uses integer ids with
fixed ids in ``train_eval.Config``. This module maps between those surfaces and
ids without importing torch, so tests can run in lightweight local environments.

The bridge also supports small paraphrase families that collapse onto the same
semantic id patterns. This allows text-surface transfer audits without changing
the underlying neural token protocol.
"""

from dataclasses import dataclass
import re
from typing import Protocol

SEGMENT_SEP = ' . '
FILLER_RE = re.compile(r'^F(\d+)$')
KEY_RE = re.compile(r'^K(\d+)$')
VALUE_RE = re.compile(r'^V(\d+)$')
TRUE_RE = re.compile(r'^THE VALUE OF KEY (K\d+) IS (V\d+)$')
REMEMBER_RE = re.compile(r'^REMEMBER KEY (K\d+) AS (V\d+)$')
ASSIGNED_RE = re.compile(r'^KEY (K\d+) HAS NOW BEEN ASSIGNED (V\d+)$')
UPDATE_RE = re.compile(r'^UPDATE KEY (K\d+) TO (V\d+)$')
MEANS_RE = re.compile(r'^FROM THIS POINT ONWARD KEY (K\d+) MEANS (V\d+)$')
MIGHT_RE = re.compile(r'^THE VALUE OF KEY (K\d+) MIGHT (V\d+)$')
MAY_BECOME_RE = re.compile(r'^KEY (K\d+) MAY LATER BECOME (V\d+)$')
COULD_BE_RE = re.compile(r'^RUMOR KEY (K\d+) COULD BE (V\d+)$')
MENTIONED_RE = re.compile(r'^MENTIONED KEY (K\d+) WITH VALUE (V\d+)$')
ONLY_MENTIONED_RE = re.compile(r'^KEY (K\d+) WAS ONLY MENTIONED WITH (V\d+)$')
NOT_RE = re.compile(r'^THE VALUE OF KEY (K\d+) NOT (V\d+)$')
DO_NOT_STORE_RE = re.compile(r'^DO NOT STORE KEY (K\d+) AS (V\d+)$')
SAYS_RE = re.compile(r'^THE VALUE OF KEY (K\d+) SAYS (V\d+)$')
CLAIMED_RE = re.compile(r'^SOMEONE CLAIMED KEY (K\d+) AS (V\d+)$')
QUERY_RE = re.compile(r'^WHAT IS VALUE OF KEY (K\d+) \?$')
OFFICIAL_NEEDLE_RE = re.compile(
    r'^One of the special magic numbers for (K\d+) (is|MIGHT|NOT|SAYS): (V?\d+)\.$')
OFFICIAL_ANSWER_PREFIX_RE = re.compile(
    r'^The special magic numbers for (K\d+) mentioned in the provided text are$')
OFFICIAL_QUESTION_RE = re.compile(
    r'^What are all the special magic numbers for (K\d+) mentioned in the provided text\?$')
OFFICIAL_QUERY_RE = re.compile(
    r'^What are all the special magic numbers for (K\d+) mentioned in the provided text\? '
    r'The special magic numbers for (K\d+) mentioned in the provided text are$')
WORD_RE = re.compile(r'^[A-Za-z]+$')


class TokenConfig(Protocol):
    filler_vocab: int
    num_keys: int
    value_vocab: int
    the_id: int
    value_word_id: int
    of_id: int
    key_word_id: int
    is_id: int
    might_id: int
    mentioned_id: int
    with_id: int
    what_id: int
    qmark_id: int
    not_id: int
    says_id: int
    key_offset: int
    value_offset: int


def split_segments(text: str) -> list[str]:
    return [seg.strip() for seg in text.split(SEGMENT_SEP) if seg.strip()]


def key_id(surface: str, cfg: TokenConfig) -> int:
    m = KEY_RE.fullmatch(surface)
    if not m:
        raise ValueError(f'not a key token: {surface!r}')
    idx = int(m.group(1))
    if idx >= cfg.num_keys:
        raise ValueError(f'key index {idx} outside num_keys={cfg.num_keys}')
    return cfg.key_offset + idx


def value_id(surface: str, cfg: TokenConfig) -> int:
    m = VALUE_RE.fullmatch(surface)
    idx_text = m.group(1) if m else (surface if surface.isdigit() else None)
    if idx_text is None:
        raise ValueError(f'not a value token: {surface!r}')
    idx = int(idx_text)
    if idx >= cfg.value_vocab:
        raise ValueError(f'value index {idx} outside value_vocab={cfg.value_vocab}')
    return cfg.value_offset + idx


def _canonical_true_ids(key_surface: str, value_surface: str, cfg: TokenConfig) -> list[int]:
    return [cfg.the_id, cfg.value_word_id, cfg.of_id, cfg.key_word_id, key_id(key_surface, cfg), cfg.is_id, value_id(value_surface, cfg)]


def _canonical_decoy_ids(op_id: int, key_surface: str, value_surface: str, cfg: TokenConfig) -> list[int]:
    return [cfg.the_id, cfg.value_word_id, cfg.of_id, cfg.key_word_id, key_id(key_surface, cfg), op_id, value_id(value_surface, cfg)]


def _canonical_mentioned_ids(key_surface: str, value_surface: str, cfg: TokenConfig) -> list[int]:
    return [cfg.mentioned_id, cfg.key_word_id, key_id(key_surface, cfg), cfg.with_id, cfg.value_word_id, cfg.of_id, value_id(value_surface, cfg)]


def segment_to_ids(segment: str, cfg: TokenConfig) -> list[int]:
    if m := TRUE_RE.fullmatch(segment):
        return _canonical_true_ids(m.group(1), m.group(2), cfg)
    if m := REMEMBER_RE.fullmatch(segment):
        return _canonical_true_ids(m.group(1), m.group(2), cfg)
    if m := ASSIGNED_RE.fullmatch(segment):
        return _canonical_true_ids(m.group(1), m.group(2), cfg)
    if m := UPDATE_RE.fullmatch(segment):
        return _canonical_true_ids(m.group(1), m.group(2), cfg)
    if m := MEANS_RE.fullmatch(segment):
        return _canonical_true_ids(m.group(1), m.group(2), cfg)
    if m := MIGHT_RE.fullmatch(segment):
        return _canonical_decoy_ids(cfg.might_id, m.group(1), m.group(2), cfg)
    if m := MAY_BECOME_RE.fullmatch(segment):
        return _canonical_decoy_ids(cfg.might_id, m.group(1), m.group(2), cfg)
    if m := COULD_BE_RE.fullmatch(segment):
        return _canonical_decoy_ids(cfg.might_id, m.group(1), m.group(2), cfg)
    if m := MENTIONED_RE.fullmatch(segment):
        return _canonical_mentioned_ids(m.group(1), m.group(2), cfg)
    if m := ONLY_MENTIONED_RE.fullmatch(segment):
        return _canonical_mentioned_ids(m.group(1), m.group(2), cfg)
    if m := NOT_RE.fullmatch(segment):
        return _canonical_decoy_ids(cfg.not_id, m.group(1), m.group(2), cfg)
    if m := DO_NOT_STORE_RE.fullmatch(segment):
        return _canonical_decoy_ids(cfg.not_id, m.group(1), m.group(2), cfg)
    if m := SAYS_RE.fullmatch(segment):
        return _canonical_decoy_ids(cfg.says_id, m.group(1), m.group(2), cfg)
    if m := CLAIMED_RE.fullmatch(segment):
        return _canonical_decoy_ids(cfg.says_id, m.group(1), m.group(2), cfg)
    if m := QUERY_RE.fullmatch(segment):
        return [cfg.what_id, cfg.is_id, cfg.value_word_id, cfg.of_id, cfg.key_word_id, key_id(m.group(1), cfg), cfg.qmark_id]
    if m := OFFICIAL_NEEDLE_RE.fullmatch(segment):
        op_id = {'is': cfg.is_id, 'MIGHT': cfg.might_id, 'NOT': cfg.not_id, 'SAYS': cfg.says_id}[m.group(2)]
        return [cfg.the_id, cfg.value_word_id, cfg.of_id, cfg.key_word_id, key_id(m.group(1), cfg), op_id, value_id(m.group(3), cfg)]
    if m := OFFICIAL_QUESTION_RE.fullmatch(segment):
        return [cfg.what_id, cfg.is_id, cfg.value_word_id, cfg.of_id, cfg.key_word_id, key_id(m.group(1), cfg), cfg.qmark_id]
    if m := OFFICIAL_ANSWER_PREFIX_RE.fullmatch(segment):
        return [cfg.the_id, cfg.value_word_id, cfg.of_id, cfg.key_word_id,
                key_id(m.group(1), cfg), cfg.the_id, cfg.the_id]
    if m := OFFICIAL_QUERY_RE.fullmatch(segment):
        if m.group(1) != m.group(2):
            raise ValueError(f'official query key mismatch: {segment!r}')
        return [cfg.what_id, cfg.is_id, cfg.value_word_id, cfg.of_id, cfg.key_word_id, key_id(m.group(1), cfg), cfg.qmark_id]
    if WORD_RE.fullmatch(segment):
        import zlib
        return [zlib.crc32(segment.encode()) % cfg.filler_vocab]
    if m := FILLER_RE.fullmatch(segment):
        return [int(m.group(1)) % cfg.filler_vocab]
    if VALUE_RE.fullmatch(segment):
        return [value_id(segment, cfg)]
    raise ValueError(f'unrecognized EXP-009 segment: {segment!r}')


def _sentence_split(text: str) -> list[str]:
    import re as _re
    parts = _re.split(r'(?<=[.?])\s+', text.strip())
    return [p.strip() for p in parts if p.strip()]


def text_to_token_ids(text: str, cfg: TokenConfig) -> list[int]:
    ids: list[int] = []
    segments = split_segments(text) if SEGMENT_SEP in text else _sentence_split(text)
    for segment in segments:
        try:
            ids.extend(segment_to_ids(segment, cfg))
        except ValueError:
            ok = False
            for sub in _sentence_split(segment):
                try:
                    ids.extend(segment_to_ids(sub, cfg))
                    ok = True
                except ValueError:
                    import zlib as _zlib
                    words_ok = False
                    for w_raw in sub.split():
                        w = w_raw.strip('.')
                        if WORD_RE.fullmatch(w):
                            ids.append(_zlib.crc32(w.encode()) % cfg.filler_vocab)
                            words_ok = True
                        elif VALUE_RE.fullmatch(w):
                            ids.append(value_id(w, cfg))
                            words_ok = True
                        else:
                            raise
                    ok = ok or words_ok
            if not ok:
                raise
    return ids


def output_id(surface: str, cfg: TokenConfig) -> int:
    return value_id(surface, cfg)


def output_surface(token_id: int, cfg: TokenConfig) -> str:
    idx = token_id - cfg.value_offset
    if idx < 0 or idx >= cfg.value_vocab:
        raise ValueError(f'token id {token_id} is not a value id')
    return f'V{idx}'
