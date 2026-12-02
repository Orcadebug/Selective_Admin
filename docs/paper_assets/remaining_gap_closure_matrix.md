# Remaining Gap Closure Matrix

This matrix translates the current skeptical audit into concrete, claim-bounded next steps. It is intentionally conservative and should be used before deciding whether to stop experimentation and write.

## Current paper tier

| Target paper tier | Status | Safe framing |
|---|---|---|
| Controlled mechanism / architecture-prototype paper | Ready with caveats | Temporal write sparsification in controlled KDA-like / FG2-style recurrent-memory prototypes |
| Stronger main-track framing | Still limited | Needs either official/chunkwise FG2-GDN/KDA integration or official/standard benchmark evidence, plus stronger learned routing or exact predicted-route execution |

## Gap-by-gap status

| Gap | Current evidence | Remaining blocker | Safe claim now | Unsafe claim |
|---|---|---|---|---|
| Recognizable transfer | EXP-009 RULER-style mutable KV: 2k exact, 4k 3-seed exact, 8k pilot, hard decoys exact | Not official RULER/LongBench; synthetic tokenized templates | RULER-style synthetic template transfer | Official RULER benchmark solved |
| FG2-GDN/KDA integration | EXP-008 sequential channelwise-beta / FG2-like key scaling exact 4k 3-seed; beta_only fails | Not official/chunkwise FG2-GDN/KDA implementation | FG2-style/KDA-like prototype evidence | Integrated into production FG2-GDN |
| Learned routing | EXP-007 and EXP-009 teacher-gate distillation; no-route-label controls fail | Teacher remains parser-calibrated; label-free routing unsolved | Teacher-gate route transfer | Label-free route discovery |
| Predicted-route sparse execution | EXP-007 predicted route path exists, ragged events, ~2x total speed | Not exact; FP/FN route errors | approximate predicted-route speed/quality tradeoff | exact end-to-end sparse execution |
| Length scale | 4k robust and 8k pilot in EXP-009 | 16k not tested; 8k single seed | 8k pilot / 4k robust | robust 16k+ scaling |
| Event-count scale | EXP-009-run-007 W=16/32 exact with ideal write rates; W=0 fails retrieval in short pilot | W=0 unresolved; small eval; no W=64 | partial W scaling | fully closed event-count scaling |
| Anti-shortcut | EXP-009 hard_decoy_templates + 16 decoys + 50% value distractors exact | Still template/parser-calibrated; no broad paraphrase distribution | hard synthetic anti-shortcut stress | general semantic robustness |
| Compute backend | Colab CLI A100/L4 proven; Kaggle runner works but P100 Torch compute fails | Kaggle Torch/P100 incompatibility | Colab authoritative, Kaggle scaffolded | Kaggle ready for PyTorch training |

## Highest-value next experiments if continuing toward FG1-quality

1. **Official/standard benchmark path**: adapt EXP-009 to a closer official RULER-compatible JSON/task format or small official RULER subset. Goal: remove “RULER-style only” caveat.
2. **Faithful integration path**: implement a more official/chunkwise FG2-GDN/KDA block or stacked LM-like bridge with temporal route as a separate write/admission gate. Goal: remove “sequential prototype only” caveat.
3. **Learned routing path**: run 4k EXP-009 teacher-student with hard decoys and larger eval, then try reduced route supervision / teacher-hard pseudo-labels / held-out templates. Goal: stronger than direct calibrated labels.
4. **Predicted-route execution path**: tune threshold/top-k/margin route to exact event-set selection on held-out batches, or explicitly characterize speed/error frontier. Goal: avoid implying exact speedup where route FP/FN exist.
5. **Event-count path**: rerun W=0 with more steps or adjust curriculum, add W=8/16/32/64 with larger eval. Goal: make event-count scaling robust.

## Credit-conservative execution rule

Default to local documentation/code work. For GPU, use Colab L4/G4/T4 pilots first and stop sessions immediately after result capture. Use A100 only for short headline or scale runs. Kaggle is not paper-facing for PyTorch until Torch compatibility/newer GPU is solved.

## Follow-up closure actions completed after audit

| Audit item | Follow-up action | Status | Remaining caveat |
|---|---|---|---|
| Malformed EXP-009 LaTeX table | Stabilized the canonical manuscript path around `paper/full_draft_v1.tex` and added `scripts/check_paper_assets.py` plus follow-up static structure checks | Closed for local sanity checks | Real TeX/PDF compile is now validated locally via `tectonic`; remaining work is only final human taste-level polish |
| Claim overbreadth | Narrowed title to controlled KDA-like token mixers and preserved RULER/synthetic/calibrated caveats | Improved | Main-track claims still require stronger evidence |
| Event-count W scaling missing | Ran EXP-009-run-007 W=0/16/32 L4 pilot and added table/figure | Partially improved | W=0 failed retrieval; W=64 and larger eval missing |
| RULER-style not auditable enough | Added no-Torch JSONL exporter, sample data, README, and tests | Bridge artifact added | Still not official-harness end-to-end generative scoring |
| Paper asset fragility | Added local asset checker for control chars, begin/end counts, figure paths, result refs | Improved | Does not replace full compile or publication plot generation |
| GPU cost | Enforced no idle sessions; stopped L4/A100 sessions after runs; documented Kaggle limitation | Improved | Kaggle P100 Torch incompatibility unresolved |

## Current recommended next decision

If the goal is to write a controlled mechanism / prototype paper, transition to full writing now. If the goal remains FG1-quality/main-track, the next single most valuable experiment is probably either:

1. **standard benchmark integration** using the new JSONL bridge as a stepping stone toward official RULER formatting/scoring, or
2. **faithful/chunkwise FG2-GDN/KDA implementation** with temporal write admission.

Avoid spending GPU on incremental small synthetic repeats unless they directly close one of these blockers.
