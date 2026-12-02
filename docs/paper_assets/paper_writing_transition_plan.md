# Paper Writing Transition Plan

This plan assumes the experimental loop is transitioning into a controlled mechanism / architecture-prototype paper. It preserves the skeptical audit boundary: the current evidence is strong enough for a bounded paper, not for an uncaveated FG1-quality/main-track claim.

## Working title

Temporal Sparsification of Recurrent Memory Writes in Controlled KDA-like Long-Context Token Mixers

## One-sentence thesis

In event-structured long contexts, a separate thresholdable temporal write route can preserve exact recurrent-memory retrieval while reducing memory mutation work to near the true event count, and this holds across controlled KDA-like, FG2-style, and RULER-style template benchmarks under calibrated/teacher routing.

## Claim hierarchy

### Primary supported claim

A contextual temporal route can sparsify recurrent memory writes to event-count rates without losing retrieval accuracy in controlled overwrite/decoy long-context tasks.

### Secondary supported claims

1. Native channelwise beta magnitude is not by itself a reliable sparse temporal event selector.
2. Sparse temporal routing composes with a sequential FG2-style/channelwise-beta bridge.
3. RULER-style mutable KV templates improve recognizability beyond the original EXP-007 grammar.
4. Teacher-gate route transfer works in pilot settings, but does not solve label-free routing.
5. Predicted-route sparse execution is feasible and gives measured approximate speedup, but exact event-set prediction remains open.

### Explicit non-claims

- Not official RULER/LongBench performance.
- Not official/chunkwise FG2-GDN integration.
- Not label-free route discovery.
- Not a generic LM inference speedup.
- Not exact end-to-end predicted-route sparse execution.

## Suggested paper structure

1. **Introduction**
   - Problem: dense recurrent memory updates waste work in sparse-event streams.
   - Hypothesis: memory admission should be separated from memory parameterization.
   - Contributions with caveats.
2. **Background and Method**
   - Delta/KDA/GDN-style recurrent memory update.
   - Channelwise beta vs separate temporal write route.
   - Thresholded sparse write execution and claim boundaries.
3. **Benchmarks**
   - EXP-007 corrected overwrite/decoy grammar.
   - EXP-008 FG2-style bridge.
   - EXP-009 RULER-style mutable KV template export.
   - Controls and anti-shortcut design.
4. **Results**
   - EXP-007 4k robustness and controls.
   - EXP-008 FG2-style integration and beta-only ablation.
   - EXP-009 2k/4k/8k transfer, hard decoys, W scaling.
   - Teacher-student route transfer.
   - Sparse timing: known-position upper bound and predicted-route measured intermediate.
5. **Discussion**
   - What this says about recurrent memory architectures.
   - Why temporal admission is distinct from beta/gating inside the delta rule.
   - Why synthetic/control benchmarks are appropriate first evidence but not final deployment proof.
6. **Limitations**
   - Official FG2-GDN/KDA missing.
   - Official RULER/LongBench missing.
   - Label-free routing missing.
   - Predicted route exactness missing.
   - W=0 / W=64 / 16k scaling missing.
7. **Reproducibility**
   - Result files, code hashes, Colab metadata, GPU credit policy.

## Highest-risk reviewer objections and planned response

| Objection | Response in paper |
|---|---|
| "This is synthetic." | Agree; present as controlled mechanism/prototype. EXP-009 adds RULER-style templates and hard decoys, but official benchmarks remain future work. |
| "Route labels leak task grammar." | Agree; headline route is calibrated. Teacher-gate transfer is route transfer only. No label-free claim. |
| "Not FG2-GDN." | Agree; call EXP-008 sequential FG2-style/channelwise-beta, not official chunkwise FG2-GDN. |
| "Speedup is not real if router scans all tokens." | Separate known-position upper-bound timing from predicted-route measured ~2x timing and report FP/FN caveat. |
| "Beta already gates updates." | EXP-007/008/009 beta_only ablations fail or over/under-write; separate temporal route is the main differentiating factor in these comparisons. |
| "Event-count scaling incomplete." | Report W=16/32 positive pilot and W=0 negative; do not claim fully closed W scaling. |

## Minimum pre-submission polish checklist

- [x] Main LaTeX draft includes EXP-007/008/009 tables.
- [x] Paper asset sanity checker passes.
- [x] Reproducibility appendix maps claims to result files.
- [x] Skeptical audit recorded.
- [ ] Full LaTeX compile with SVG handling or converted figures.
- [ ] Replace stylized placeholder SVGs with publication-quality plots where feasible.
- [ ] Verify BibTeX metadata for FG2-GDN/KDA/GDN references.
- [ ] Decide venue/framing: workshop/prototype vs main-track.

## If continuing experiments before writing

`EXP-040` has already been completed and the default recommendation is now to stop experiments.

Only reopen GPU work for a venue-specific follow-up such as:

1. one focused 16k capacity/interference test if a target venue truly requires it; or
2. one more official integration/benchmark step if there is a concrete submission reason.

Avoid additional bridge repeats or generic exploratory runs.
