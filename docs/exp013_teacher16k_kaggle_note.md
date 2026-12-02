# EXP-013 Kaggle Teacher-Distilled 16k Generalization Note

Updated: 2026-08-21T09:14:24

## Claim boundary

This is **supporting evidence**, not the final EXP-009 frozen-proof breakthrough. It uses the online/synthetic `teacher_distill.py` evaluator rather than the frozen RULER-style JSONL scorer. The student is trained from teacher gates and task loss, not parser `route_target` labels directly; however, the teacher is still parser-calibrated, so this does not fully remove privileged structure.

## Provenance

- Result file: `gpu/results/EXP-013-run-002.md`
- Kaggle kernel: `saipittala/exp013-teacher16k-002`
- Extracted rows: `docs/paper_assets/exp013_teacher16k_kaggle_summary_rows.json`
- Hardware: Kaggle Tesla P100; runner installed `torch==2.5.1+cu121` after default torch was incompatible with P100.
- Command: see `gpu/missions/done/EXP-013-run-002.md`.

## Result

| model | seq_len | exact | query_acc | write_rate | gate_on_value | gate_on_distractor |
|---|---:|---:|---:|---:|---:|---:|
| student_teacher_distilled | 4331 | 1.0000 | 1.0000 | 0.002771 | 1.0000 | 0.000000 |
| student_teacher_distilled | 8427 | 1.0000 | 1.0000 | 0.001424 | 1.0000 | 0.000000 |
| student_teacher_distilled | 16619 | 1.0000 | 1.0000 | 0.000722 | 1.0000 | 0.000000 |
| task_write | 4331 | 0.0000 | 0.0000 | 0.000058 | 0.0000 | 0.000058 |
| task_write | 8427 | 0.0000 | 0.0000 | 0.000119 | 0.0000 | 0.000119 |
| task_write | 16619 | 0.0000 | 0.0000 | 0.000105 | 0.0000 | 0.000106 |
| teacher_calibrated | 4331 | 1.0000 | 1.0000 | 0.002771 | 1.0000 | 0.000000 |
| teacher_calibrated | 8427 | 1.0000 | 1.0000 | 0.001424 | 1.0000 | 0.000000 |
| teacher_calibrated | 16619 | 1.0000 | 1.0000 | 0.000722 | 1.0000 | 0.000000 |

## Interpretation

- The teacher-distilled student achieved exact/query accuracy 1.0 at sequence lengths ~4k, ~8k, and ~16k, including an eval length (`16367` distractors, `seq_len=16619`) beyond the shorter train/eval regime.
- Write rates shrink with length and match the ideal sparse write rate, reaching about `0.000722` at ~16k; gates fire on value events and not on distractors in this synthetic evaluator.
- The task+write/no-teacher control collapses to 0 accuracy at all lengths, reinforcing that task/write pressure alone is not sufficient.
- Because this is not frozen JSONL scoring, the decisive next-proof criterion remains unchanged: run the frozen no-parser-label/weak-candidate student and require it to beat locked non-privileged controls on the frozen heldout.

## Next action

Do not spend on broad sweeps. When a GPU backend is available, run a single frozen weak-candidate student-only candidate with checkpoint/result-safe output. Use EXP-013 as the reason to try one small frozen follow-up, not as the final claim.
