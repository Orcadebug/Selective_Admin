# Final Goal Audit Before Paper-Writing Decision

This audit checks the active goal requirements against repository state as of the latest autonomous loop.

## Requirement audit

| Requirement | Status | Evidence / blocker documentation |
|---|---|---|
| EXP-007 corrected overwrite/decoy evidence preserved | Satisfied | `gpu/results/EXP-007-run-029.md`, `033/034/035`, `041`; summarized in `docs/results_log.md`, `docs/consolidated_claims.md`, `paper/full_draft_v1.tex` |
| EXP-008 closer FG2-style/KDA integration | Partially satisfied with documented boundary | `EXP-008-run-002/003/004`: sequential channelwise-beta FG2-style bridge exact at 4k 3 seeds; blocker: not official/chunkwise FG2-GDN/KDA |
| EXP-009 recognizable/RULER-style transfer | Substantially satisfied with documented boundary | `EXP-009-run-001..005`: 2k, 4k 3-seed, 8k pilot, hard decoys; blocker: synthetic tokenized RULER-style templates, not official RULER/LongBench |
| Learned routing beyond direct calibrated supervision | Partially satisfied | `EXP-007-run-041`, `EXP-009-run-006`: teacher-gate route transfer; blocker: teacher remains parser-calibrated, label-free routing unsolved |
| Predicted-route sparse execution | Partially satisfied | `EXP-007-run-038..040`: ragged predicted route path and ~2x timing; blocker: not exact due FP/FN route errors |
| Scale / event-count scaling | Partially satisfied | 4k robust, 8k pilot, `EXP-009-run-007` W=16/32 exact with ideal write rates; blocker: W=0 unresolved, W=64/16k not tested |
| Harder anti-shortcut evaluation | Partially/substantially satisfied for synthetic setting | `EXP-009-run-005`: hard_decoy_templates, 16 decoys, 50% value distractors exact; blocker: not broad paraphrase/semantic distribution |
| Paper assets organized | Satisfied for draft-writing start | `paper/full_draft_v1.tex`, figures, final tables, related work, reproducibility appendix, gap matrix, final audit; `scripts/check_paper_assets.py` passes |
| Skeptical paper-readiness audit | Satisfied | `paper-readiness-auditor-2` verdict recorded in `docs/paper_assets/paper_readiness_checklist.md` |
| GPU credit conservation | Satisfied | No active Colab sessions; status docs record no-idle policy; Kaggle evaluated but blocked by P100/Torch incompatibility |

## Overall conclusion

The major gaps are either closed in a bounded controlled/prototype sense or explicitly documented as blockers. The package is ready to transition to writing the current bounded controlled-mechanism / architecture-prototype paper. A stronger main-track framing would still need at least one of: official/chunkwise FG2-GDN/KDA integration, official benchmark scoring, label-free routing, exact predicted-route sparse execution, or stronger event-count/16k evidence.

## Required final user-facing question

Before marking the active goal complete, ask the user:

> Hey, do I have everything I need to write the current bounded controlled-mechanism paper with enough evidence to proceed?
