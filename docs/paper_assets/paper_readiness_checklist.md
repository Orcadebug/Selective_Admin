# Paper Readiness Checklist Snapshot

## Current status

The repository is now close to a strong **controlled mechanism / architecture-prototype paper** on temporal sparsification of recurrent memory writes. It should not be framed as a generic long-context LM speedup paper.

## Assets present

- Canonical LaTeX manuscript: `paper/full_draft_v1.tex` (self-contained, embedded bibliography, final compile target).
- Legacy `paper/main.tex` / `paper/references.bib` remain in the repo but are not the default final submission target.
- Figures: `paper/figures/method_diagram.svg`, `task_diagram.svg`, `write_rate_summary.svg`, `sparse_timing_summary.svg`.
- Tables: `docs/paper_assets/final_publication_tables.md` includes EXP-007/008, route ablations, teacher-student, timing, provenance/failure counts.
- Reproducibility: `docs/paper_assets/reproducibility_appendix.md` maps paper sections to result files and metadata.
- Related work: `docs/paper_assets/related_work_polished.md`.
- Scientific gap roadmap: `docs/paper_assets/scientific_gap_roadmap.md`.

## Evidence now available

1. Corrected EXP-007 4k controlled benchmark: exact retrieval with near-event writes across small-eval seeds and 128-seq larger eval.
2. Provenance-enabled 4k reruns: runs 033/034/035, 0/96 sequence failures and 0/768 query failures.
3. Teacher-student route transfer: run-041, student matches calibrated teacher at 2k/4k using teacher gates rather than direct parser route labels.
4. Predicted-route sparse execution: runs 038--040, implemented with ragged predictions and ~2x speedup including router scan, but exact predicted event-set selection remains open.
5. EXP-008 closer FG2-style bridge: run-002 exact sparse routing at 2k/4k with channelwise beta; run-003 shows beta-only fails/overwrites while router_beta works.

## Remaining before submission-quality paper

- Convert SVG figures to PDF/PNG or configure LaTeX SVG support.
- Polish `references.bib` and verify final FG2-GDN/KDA citation metadata.
- Generate publication-quality plots from result JSON/markdown rather than stylized SVG placeholders.
- Decide venue/framing: controlled mechanism/prototype paper versus main-track architecture paper.
- If aiming high/main-track, add at least one of:
  - multi-seed EXP-008 robustness;
  - harder/standard benchmark variant;
  - optimized predicted-route timing;
  - more faithful official FG2-GDN stack.

## Stop/continue recommendation

- For a controlled mechanism + architecture-prototype paper: ready to proceed with the current bounded paper.
- For a stronger main-track framing: only pursue a venue-specific follow-up such as a standard benchmark variant or more official FG2-GDN-style integration if there is a concrete submission reason to do so.

## Update after EXP-008 multi-seed robustness

EXP-008-run-004 adds seeds 124/125 to seed 121 from EXP-008-run-002. The closer channelwise-beta sparse bridge is now exact at 4k across three seeds with aggregate 0/48 sequence failures and 0/384 query failures, mean write_rate≈0.00378. This upgrades the faithful-integration story from a one-seed pilot to a small robustness result.

Current stopping assessment: enough to write a serious controlled mechanism / architecture-prototype paper. For a stronger main-track framing, remaining desirable additions are standard benchmark variants and official/chunkwise FG2-GDN implementation, but the corpus already has enough core evidence, tables, figures, related work, reproducibility mapping, and claim caveats to proceed with the current bounded paper.

## Final pre-writing question to user

At this point the agent should ask the user whether to stop the autonomous experiment loop and transition to paper writing. The exact question requested by the user:

> Hey, do I have everything I need to write the current bounded controlled-mechanism paper with enough evidence to proceed?

Recommended answer from current evidence: yes for a controlled mechanism / architecture-prototype paper; probably not yet for a maximal main-track claim without additional standard benchmark or official FG2-GDN implementation. But the corpus is now strong enough to proceed with the current bounded paper.

## Update after EXP-009 RULER-style transfer and credit-conservative routing pilot

EXP-009 materially improves the recognizable-transfer story:

- 2k pilot exact with ideal event-count writes (`EXP-009-run-001`).
- 4k transfer exact with dense and beta_only/router_beta ablations (`EXP-009-run-002`).
- 4k three-seed aggregate: 0/48 sequence failures and 0/384 query failures (`EXP-009-run-002/003`).
- 8k pilot exact with ideal event-count writes (`EXP-009-run-004`).
- Hard anti-shortcut stress exact at ~4k using negated/hypothetical decoys, doubled decoys, and 50% value-token distractors (`EXP-009-run-005`).
- Teacher-gate route transfer on EXP-009 succeeds on L4 while no-route-label task_write fails (`EXP-009-run-006`).

This closes much of the earlier “custom synthetic grammar only” concern, but not the full “official benchmark” concern: EXP-009 remains synthetic tokenized RULER-style templates and headline routing is still teacher/calibrated.

## Kaggle/compute-readiness update

Kaggle CLI credentials work and `scripts/run_gpu_mission_kaggle.py` can run private kernels and capture logs. Current Kaggle GPU allocation is P100, but PyTorch tensor compute fails with the preinstalled CUDA build (`no kernel image is available for execution on the device`). Use Kaggle only after fixing Torch compatibility or obtaining a newer accelerator. Colab sessions should remain stopped when idle; current policy is no idle sessions and cheaper GPU pilots first.

## Revised stopping assessment

- Strong enough to write a serious controlled mechanism / architecture-prototype paper now.
- Stronger than the earlier state because EXP-009 adds recognizable RULER-style transfer, 8k scaling, hard anti-shortcut evaluation, and route-transfer evidence.
- Still not a fully generic/main-track long-context LM speedup paper because official chunkwise FG2-GDN integration, label-free routing, exact predicted-route sparse execution, and official RULER/LongBench remain open or bounded.

## Skeptical audit update

`paper-readiness-auditor-2` verdict: enough for a controlled mechanism / architecture-prototype paper if framed narrowly and caveated; not enough yet for a stronger main-track paper claiming faithful FG2-GDN/KDA integration or generic long-context speedup. For the current bounded submission path, only final human taste-level polish remains. For a stronger main-track framing, the main remaining limitations are robust fully learned hard-regime lexicalized transfer and, only if venue pressure demands it, stronger 16k mechanism isolation.

Immediate fix completed after audit: repaired malformed EXP-009 table control/backspace characters in `paper/main.tex`. Remaining paper polish: final human taste-level review plus any optional publication-quality plot refinements.

## Update after EXP-009 event-count W scaling pilot

EXP-009-run-007 addresses part of the auditor's event-count scaling request. W=16 and W=32 are exact at ~4k with write rates exactly matching true event counts, but W=0 fails exact retrieval under the short L4 run despite ideal write rate. This improves the scaling story but does not fully close it; a robust W sweep would need more training/eval and likely W=0 rerun.

## Paper draft polish after event-count scaling

Updated `paper/main.tex` to narrow the title around controlled KDA-like token mixers and added the EXP-009-run-007 event-count W scaling pilot table. This directly reflects the skeptical auditor's requested claim narrowing and W-scaling evidence, while preserving the caveat that W=0 is unresolved and W=16/32 are small-pilot positives.

## Paper draft route-transfer polish

Updated `paper/main.tex` with an EXP-009 teacher-gate route transfer table. This makes the learned-routing evidence visible in the main draft while preserving the boundary that the teacher remains parser-calibrated.
