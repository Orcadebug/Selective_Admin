#!/usr/bin/env python3
"""Lightweight paper-asset sanity checks for Research_exp.

This does not compile LaTeX. It catches the recurring failure modes that are
cheap to validate locally: malformed control characters, unbalanced begin/end,
missing figure files, and missing result files referenced by paper docs.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'paper' / 'main.tex'
DOCS = [
    ROOT / 'docs' / 'paper_assets' / 'reproducibility_appendix.md',
    ROOT / 'docs' / 'paper_assets' / 'final_publication_tables.md',
    ROOT / 'docs' / 'paper_assets' / 'paper_readiness_checklist.md',
]


def fail(msg: str) -> None:
    print(f'FAIL: {msg}')
    raise SystemExit(1)


def main() -> None:
    if not PAPER.exists():
        fail(f'missing {PAPER}')
    tex = PAPER.read_text()
    bad = {'backspace': '\x08', 'tab': '\t'}
    for name, char in bad.items():
        if char in tex:
            fail(f'{PAPER} contains {name} control characters')
    begin_count = tex.count('\\begin')
    end_count = tex.count('\\end')
    if begin_count != end_count:
        fail(f'LaTeX begin/end count mismatch: {begin_count} != {end_count}')
    missing_figs = []
    for fig in re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}', tex):
        path = ROOT / 'paper' / fig
        if not path.exists():
            missing_figs.append(fig)
    if missing_figs:
        fail('missing figures: ' + ', '.join(missing_figs))

    missing_results = []
    for doc in DOCS:
        if not doc.exists():
            fail(f'missing doc {doc}')
        text = doc.read_text()
        for match in re.findall(r'gpu/results/([A-Za-z0-9_.-]+\.md)', text):
            if 'XXX' in match:
                continue
            if not (ROOT / 'gpu' / 'results' / match).exists():
                missing_results.append(f'{doc.relative_to(ROOT)} -> gpu/results/{match}')
        # Also catch backticked bare EXP result references.
        for match in re.findall(r'`(EXP-[0-9]+-run-[0-9]+\.md|KAGGLE-[A-Za-z0-9-]+\.md)`', text):
            if 'XXX' in match:
                continue
            if not (ROOT / 'gpu' / 'results' / match).exists():
                missing_results.append(f'{doc.relative_to(ROOT)} -> gpu/results/{match}')
    if missing_results:
        fail('missing result references:\n  ' + '\n  '.join(sorted(set(missing_results))))

    print('paper asset sanity checks passed')
    print(f'LaTeX begin/end count: {begin_count}/{end_count}')
    print('figures referenced:', ', '.join(re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}', tex)))


if __name__ == '__main__':
    main()
