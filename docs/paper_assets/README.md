# Paper Asset Index

- `related_work_polished.md` — polished related work draft with citation targets.
- `final_publication_tables.md` — consistent EXP-007 tables with settings, failure counts, and caveats.
- `figure_plan.md` — planned figure set and captions.
- `reproducibility_appendix.md` — section-to-result-file provenance mapping.
- `scientific_gap_roadmap.md` — what remains for a stronger FG2-GDN/KDA main-track architecture paper.

Canonical LaTeX manuscript lives in `paper/full_draft_v1.tex`; figures live in `paper/figures/`. Legacy `paper/main.tex` + `paper/references.bib` wiring is stale and should not be used as the default final compile target without an explicit sync pass.

## Latest paper draft update

`paper/full_draft_v1.tex` is now the canonical self-contained manuscript with the current bounded claim posture, official-surface-family wording, softened 16k interpretation, and the lexicalized transfer boundary updates. GPU credit policy: keep no idle sessions and use cheaper GPUs/local work when possible.

## Latest paper draft polish after auditor

The remaining manuscript bottleneck is no longer basic wording cleanup but only final human taste-level polish for `paper/full_draft_v1.tex`; the local `tectonic` compile path and PDF spot-checks have already been validated. Static checks already confirm balanced begin/end counts, no missing ref targets, and no missing embedded bibliography keys in the canonical manuscript.

## Event-count scaling figure

Added `paper/figures/event_count_scaling.svg` and included it in `paper/main.tex`. It visualizes EXP-009-run-007 W=0/16/32 write-rate tracking, with W=0 marked red because retrieval was not robust despite ideal write rate. This is a publication-asset placeholder grounded in recorded numeric results, not a stylized unsupported plot.

## EXP-009 teacher-gate transfer in paper draft

Added an EXP-009-run-006 table to `paper/main.tex` for RULER-style teacher-gate route transfer: calibrated teacher and teacher-distilled student are exact at seq_len2227, while no-route-label task+write fails. Caption explicitly states this is route transfer, not label-free discovery.

## Gap closure matrix

Added `docs/paper_assets/remaining_gap_closure_matrix.md`, a conservative audit-to-action matrix covering each proof gap, safe/unsafe claims, and the highest-value next experiments for moving from a controlled mechanism paper toward FG1-quality/main-track confidence.

## EXP-009 JSONL export README

Added `data/exp009_ruler_style/README.md` with schema, regeneration commands, and explicit safe/unsafe claim boundary for the RULER-style export bridge.

## Paper asset sanity checker

Added `scripts/check_paper_assets.py` and validated it locally. It checks for malformed control characters in `paper/main.tex`, balanced LaTeX begin/end counts, missing figure files, and missing result files referenced by paper docs. Placeholder references like `EXP-007-run-XXX.md` are ignored. It does not replace a full LaTeX compile; `pdflatex` is not installed locally.

Run:

```bash
python3 scripts/check_paper_assets.py
```

## Paper writing transition plan

Added `docs/paper_assets/paper_writing_transition_plan.md`, which converts the final audit into a concrete controlled-paper outline, claim hierarchy, non-claims, reviewer-objection responses, and pre-submission polish checklist.

## Artifact index

Added `docs/paper_assets/artifact_index.md`, a compact map of paper-facing drafts, figures, result logs, EXP-009 bridge utilities, tests, and compute-policy status.

## Next result-package plan

Added `docs/paper_assets/next_proof_package_plan.md`, which turns the user's thesis into EXP-010/011/012/013 goals: same-window dense-vs-routed contrast, span scaling through 16k, hard anti-shortcut robustness, official/near-official RULER bridge, and efficiency/reliability figures.
