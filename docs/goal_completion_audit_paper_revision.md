# Goal Completion Audit: Paper Revision Assessment Package

Objective audited:

> Fully assess the paper draft against the critique, audit the cited/prior literature and manuscript claims, inspect the repository materials, design a concrete revision strategy and experiment plan, and prepare actionable rewrite prompts/files; use external compute such as Vast.ai only if additional experiments are genuinely needed and feasible.

## Requirement-by-requirement audit

### 1. Fully assess the paper draft against the critique

Status: **done**

Evidence created:
- `paper_ingredients/02_strategy_and_claims/review_critique_audit_and_revision_plan.md`
- `paper_ingredients/02_strategy_and_claims/exact_manuscript_rewrite_map.md`

What was assessed:
- novelty vulnerability
- overbroad thesis / claim scope
- supervision wording weakness
- 16k bottleneck-localization overclaim
- method algebra/prose mismatch around no-write semantics
- speedup headline inflation risk
- rhetoric/tone issues in section titles and captions

### 2. Audit the cited/prior literature and manuscript claims

Status: **done**

Evidence created:
- `paper_ingredients/02_strategy_and_claims/bibliography_repair_checklist.md`
- `docs/paper_assets/related_work_polished.md`
- child memo from `literature-auditor` captured in session

What was audited:
- selective-update precedents missing from current draft (ACT, Clockwork RNN, HM-RNN, Skip RNN, LSTM-Jump, Phased LSTM)
- delta-rule lineage positioning
- current bibliography merge/error around Gated Delta Networks vs Parallelizing Linear Transformers with the Delta Rule
- KDA/Kimi Linear and Gated DeltaNet-2 relevance
- exact manuscript claims that overstate novelty or certainty

### 3. Inspect the repository materials

Status: **done**

Evidence used:
- `paper/full_draft_v1.tex`
- `paper/main.tex` (legacy/stale comparison target inspected during audit)
- `paper/references.bib` (legacy bibliography inspected for comparison; not the canonical final compile path)
- `docs/manuscript_results_draft.md`
- `docs/consolidated_claims.md`
- `docs/paper_assets/related_work_polished.md`
- EXP-009 code and frozen JSONL exports under `experiments/exp_009_ruler_mutable_kv/` and `data/exp009_ruler_style/`
- child memo from `manuscript-auditor` captured in session

### 4. Design a concrete revision strategy

Status: **done**

Evidence created:
- `paper_ingredients/02_strategy_and_claims/review_critique_audit_and_revision_plan.md`
- `paper_ingredients/02_strategy_and_claims/scoped_title_abstract_seed.md`
- `paper_ingredients/02_strategy_and_claims/exact_manuscript_rewrite_map.md`

Revision strategy includes:
- shrink claim to a mechanism paper
- rewrite title/abstract/intro/contribution bullets
- fix related work and citations
- neutralize hype/defensive rhetoric
- repair method wording
- soften 16k mechanism claims unless new evidence is added
- present speedups conservatively

### 5. Design a concrete experiment plan

Status: **done**

Evidence created:
- `paper_ingredients/02_strategy_and_claims/experiment_gap_plan.md`
- `paper_ingredients/02_strategy_and_claims/weak_candidate_audit.md`

Prioritized plan:
- zero-compute candidate-set audit
- route-all-candidates baseline
- small targeted 16k interference/capacity study
- stronger dense delta-family comparison only if needed
- defer systems/kernel work unless the paper wants stronger efficiency emphasis

### 6. Prepare actionable rewrite prompts/files

Status: **done**

Evidence created:
- `paper_ingredients/02_strategy_and_claims/rewrite_prompts_main_conference.md`
- `paper_ingredients/02_strategy_and_claims/scoped_title_abstract_seed.md`
- `paper_ingredients/02_strategy_and_claims/exact_manuscript_rewrite_map.md`

These files provide:
- title/abstract/introduction rewrite prompt
- related-work and bibliography repair prompt
- method wording repair prompt
- frozen benchmark/supervision cleanup prompt
- 16k subsection + experiment-planning prompt
- exact target snippets in `paper/full_draft_v1.tex`

### 7. Use external compute such as Vast.ai only if genuinely needed and feasible

Status: **satisfied by explicit decision**

Conclusion:
- No Vast.ai use is currently warranted.
- Highest-value next steps are manuscript rewrites and low-cost analyses.
- External GPU should only be used if, after those revisions, a narrowly scoped 16k interference study or stronger dense baseline is judged necessary for the target venue.

## Additional concrete result produced during this goal

### Weak-candidate supervision audit

Status: **done**

Evidence created:
- `paper_ingredients/02_strategy_and_claims/weak_candidate_audit.md`

Key result:
- weak candidate sets have recall **1.00** but precision **0.429** against true write events on frozen 4k/8k exports
- they expand **12** true writes to **28** candidate writes per sequence

This materially changes how the frozen-student supervision story should be written.

## Final audit conclusion

The stated objective has been met:
- the draft was assessed against the critique
- literature and claims were audited
- repository materials were inspected
- a concrete revision strategy and experiment plan were produced
- actionable rewrite prompts/files were created
- external compute was explicitly evaluated and deferred pending genuinely necessary focused experiments
