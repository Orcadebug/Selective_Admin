# Research_exp Artifact Index

This index lists the paper-facing artifacts needed to resume writing or audit the current evidence package.

## Main draft and checks

| Artifact | Purpose |
|---|---|
| `paper/full_draft_v1.tex` | Canonical self-contained manuscript and final compile target |
| `paper/main.tex` | Legacy draft path retained for reference only; not the default final compile target |
| `scripts/check_paper_assets.py` | Local sanity checker for LaTeX control chars, begin/end counts, figure paths, and result references |
| `docs/paper_assets/final_goal_audit.md` | Requirement-by-requirement final audit of active goal |
| `docs/paper_assets/paper_writing_transition_plan.md` | Controlled-paper outline, claim hierarchy, non-claims, reviewer objections |
| `docs/paper_assets/remaining_gap_closure_matrix.md` | Gap-by-gap safe/unsafe claim matrix and next experiments |

## Figures

| Figure | Status / caveat |
|---|---|
| `paper/figures/method_diagram.svg` | Method schematic; SVG support/conversion needed for final compile |
| `paper/figures/task_diagram.svg` | EXP-007 task schematic; SVG support/conversion needed |
| `paper/figures/sparse_timing_summary.svg` | Timing schematic/result figure; should eventually be regenerated as publication-quality plot |
| `paper/figures/event_count_scaling.svg` | EXP-009-run-007 W-scaling plot grounded in recorded values; W=0 marked partial/negative |

## Evidence logs

| Evidence group | Key files |
|---|---|
| EXP-007 robust corrected KDA-like benchmark | `gpu/results/EXP-007-run-029.md`, `EXP-007-run-033.md`, `EXP-007-run-034.md`, `EXP-007-run-035.md`, `EXP-007-run-041.md` |
| EXP-007 predicted-route/sparse timing | `gpu/results/EXP-007-run-038.md`, `EXP-007-run-039.md`, `EXP-007-run-040.md` |
| EXP-008 FG2-style bridge | `gpu/results/EXP-008-run-002.md`, `EXP-008-run-003.md`, `EXP-008-run-004.md` |
| EXP-009 RULER-style transfer | `gpu/results/EXP-009-run-001.md` through `EXP-009-run-007.md` |
| Kaggle runner smoke/blocker | `gpu/results/KAGGLE-smoke-003.md`, `KAGGLE-smoke-004.md` |

## EXP-009 bridge utilities

| Artifact | Purpose |
|---|---|
| `experiments/exp_009_ruler_mutable_kv/train_eval.py` | Main RULER-style mutable KV neural benchmark |
| `experiments/exp_009_ruler_mutable_kv/teacher_distill.py` | Teacher-gate route transfer pilot |
| `experiments/exp_009_ruler_mutable_kv/export_ruler_style.py` | No-Torch JSONL text/QA export bridge |
| `experiments/exp_009_ruler_mutable_kv/evaluate_jsonl_baselines.py` | Symbolic baselines for exported JSONL audit |
| `data/exp009_ruler_style/README.md` | Export schema, RULER-compatible manifest fields, regeneration commands, symbolic baseline audit |
| `data/exp009_ruler_style/sample_hard.jsonl` | Small inspectable sample export |
| `docs/paper_assets/official_ruler_bridge_note.md` | Upstream RULER interface inspection, current compatibility mapping, and official-scoring blocker |
| `docs/paper_assets/upgrade_goal_progress.md` | Active goal progress across official path, routing, 16k robustness, and fair baselines |
| `docs/paper_assets/upgrade_goal_final_report.md` | Final report for active upgrade goal after high-capability auditor GO |
| `docs/paper_assets/upgrade_goal_final_report_draft.md` | Earlier draft final report retained for traceability |
| `docs/paper_assets/latest_exp013_summary.md` | Compact table of EXP-013 hard 16k sparse and teacher-student results |

## Tests

| Test | Notes |
|---|---|
| `tests/test_exp009_ruler_mutable_kv.py` | Torch-dependent EXP-009 masks/generator tests; skipped locally without Torch |
| `tests/test_exp009_ruler_style_export.py` | No-Torch JSONL export tests; pass locally |
| `tests/test_exp009_jsonl_baselines.py` | No-Torch symbolic baseline tests; pass locally |
| `tests/test_exp007_decoys.py` | Torch-dependent EXP-007 decoy/overwrite tests; skipped locally without Torch |

## Compute policy

Colab CLI remains the authoritative paper-facing GPU backend. Use no idle sessions. Prefer L4/G4/T4 pilots; reserve A100 for short headline/scale runs. Kaggle CLI credentials and runner work, but current Kaggle P100 + preinstalled Torch cannot execute CUDA tensor ops, so Kaggle is not paper-facing until compatibility is fixed.
