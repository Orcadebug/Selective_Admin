# Next Proof Package Artifact Index

Overall status: **BREAKTHROUGH_ARTIFACT_PRESENT**

Reproducibility index only. A core frozen no-parser-label evidence package requires an ok breakthrough_decision.json; supporting/negative artifacts are labeled separately.

Artifacts indexed: 39
Missing required artifacts: 0

| Role | Path | Required | Exists | SHA-256 | Boundary |
|---|---|---:|---:|---|---|
| frozen_4k_multiquery_dataset | `data/exp009_ruler_style/heldout_hard_4k.jsonl` | True | True | `59800bfeb8b9c6f5422b8df79e9819a4bb4af4a6f0eb0c7acca6b9c934ad18ec` |  |
| frozen_4k_singlequery_dataset | `data/exp009_ruler_style/heldout_hard_4k_single_query.jsonl` | True | True | `e791040b77544601ebe456929297e402835a44d83011ce48be68164fd0f7490f` |  |
| frozen_8k_multiquery_dataset | `data/exp009_ruler_style/heldout_hard_8k.jsonl` | True | True | `29d4e8a3d25c13425f7c4231a36f21e59a85f1a1f8f63d1243927758a9f5ccd3` |  |
| frozen_8k_singlequery_dataset | `data/exp009_ruler_style/heldout_hard_8k_single_query.jsonl` | True | True | `e0dc2ef89452ccba0f95ddf42080794c9dbc813d73014c50a8991e9ce6dcfd1c` |  |
| locked_4k_multiquery_scorer_and_controls | `docs/paper_assets/exp009_frozen_eval_protocol_report_multiquery.json` | True | True | `6996b04c821d97c5e4c57a93b8f97bd3e464e201476d0660bb293fb4b31d1019` |  |
| locked_4k_singlequery_scorer_and_controls | `docs/paper_assets/exp009_frozen_eval_protocol_report.json` | True | True | `3118bc8bd47fa461a0de6121b28bb879098f66399f770025a93138031371fdcb` |  |
| locked_8k_multiquery_scorer_and_controls | `docs/paper_assets/exp009_frozen_eval_protocol_report_8k_multiquery.json` | True | True | `a55b6d02efb429152df1baa069978fe66a834f8a0e7100ec03292a95f6010ee0` |  |
| locked_8k_singlequery_scorer_and_controls | `docs/paper_assets/exp009_frozen_eval_protocol_report_8k_single_query.json` | True | True | `1a7e31161841f0e51ef3d09ad7083335de78374728311535a2294ca44eaa3c2e` |  |
| external_fixed_scoring_code | `experiments/exp_009_ruler_mutable_kv/frozen_eval_protocol.py` | True | True | `14223e2b2bae526c2688985f99469ee33545c3bffec0033d6d6f9168a97bf8bd` |  |
| torch_free_symbolic_and_sparse_controls | `experiments/exp_009_ruler_mutable_kv/evaluate_jsonl_baselines.py` | True | True | `af79a5c8eaefe2b498d67ce4eb3d9d8d5989f8b6575fd3d7bae9ccbea51b02d6` |  |
| no_parser_student_frozen_gpu_runner | `experiments/exp_009_ruler_mutable_kv/frozen_teacher_distill_eval.py` | True | True | `a871e8d267e6307a2ba9339eaf5f960cec1a99caa38cd269a75518968df4da35` |  |
| learned_dense_and_sparse_baseline_gpu_runner | `experiments/exp_009_ruler_mutable_kv/neural_frozen_eval.py` | True | True | `17a010f755c4b3b8d22b1e25a492f24b43c17cbe3bbb5ec4f7187c64131f8cef` |  |
| one_shot_gpu_candidate_runner | `scripts/run_exp009_next_proof_candidate.sh` | True | True | `1ff128186bcb36d85a6782173f73c75f820d34ce05e9c7f7f5d196966b34d1f0` |  |
| recovery_safe_gpu_candidate_wrapper | `scripts/run_exp009_recovery_safe_candidate.sh` | True | True | `7c0ca2c6074191e6cbdb47893b2c1da6659d7cd3fcbb02cc86ea4ed8c3cefda2` |  |
| pending_primary_recovery_safe_gpu_mission | `gpu/missions/pending/EXP-009-frozen-weak-recovery-safe-001.md` | False | True | `b4ff905be5dee1e585d73462bb7e40517ecc9922af0bf2e3abf75ecc1b1ebea5` | pending mission; may move to done after execution |
| failed_kaggle_backend_attempt | `gpu/results/EXP-009-frozen-weak-kaggle-studentonly-001.md` | False | True | `497b2706f95d7ff44705211137455d462648d396408d044641113e6fc9748658` | backend failure before CUDA/frozen evidence; not empirical proof |
| current_gpu_backend_blocker_note | `docs/exp009_current_gpu_backend_blocker.md` | True | True | `7e737847ea1526679056120318dfb9a9e991003026086203cda93f8d4f20e2a6` |  |
| post_gpu_frozen_report_summarizer | `scripts/summarize_exp009_frozen_reports.py` | True | True | `e0cb53c5235483db3302fb6033affe21359dfa49908222591d1530f842f4ed78` |  |
| breakthrough_gate | `scripts/check_exp009_breakthrough.py` | True | True | `27d5a91d7760a291c9c92e657475bdb2aa2acab4a893330446b17ed8612667ac` |  |
| objective_audit | `scripts/audit_next_proof_package.py` | True | True | `e11dc3bc2ef9665a698261e35ba76f5926b36863a6f19aaf94daba3d5ef47879` |  |
| pre_relaunch_run_directory_inspector | `scripts/inspect_exp009_run_dir.py` | True | True | `5c5033a30bc42540b17a4d227cef12c440037f06fb03f5062053d535a9d2be15` |  |
| gpu_spend_preflight_gate | `scripts/preflight_exp009_gpu_spend.py` | True | True | `fd3fdae5146b1210ba6fdf4a559612ba96b358fb129e916a1a8022b613d57ee7` |  |
| current_gpu_spend_preflight | `docs/exp009_gpu_spend_preflight.md` | True | True | `3db80a2ea9d7763cd09cdfdcc8a961dfaf824ac99c098be9b2ec6df957d85f0b` |  |
| current_gpu_spend_preflight_json | `docs/paper_assets/exp009_gpu_spend_preflight.json` | True | True | `4c93216d69c667b9d1478459fde564b741ae24357706af59394e7689c5a93b30` |  |
| current_primary_run_directory_inspection | `docs/exp009_primary_run_dir_inspection.md` | True | True | `311140a5372e9ceed555eb6bb5ccb3537b9ab2699d83ca2f0339f33f94f14b16` |  |
| current_primary_run_directory_inspection_json | `docs/paper_assets/exp009_primary_run_dir_inspection.json` | True | True | `7b6eec6b6040f98ee9115cae6cd33555c6deec20749eb41c3c18c32b0b3d7b70` |  |
| objective_status_matrix | `docs/next_proof_package_objective_audit.md` | True | True | `e24191f691268adf7401fa6fd447dd5477a548f27849e33d8ebc9ce5e70e079c` |  |
| human_manifest | `docs/next_proof_package_manifest.md` | True | True | `165d58554e44af334993cccd3e4a509e5726bfbc018fcaf55c75a9c9b60ec6e6` |  |
| gpu_worker_runbook | `docs/next_proof_package_gpu_worker_runbook.md` | True | True | `b412eeaf3435aea403e6736d2fbc81cbe4f3df4d7e9495e4dbee0e7b364bd6e3` |  |
| supporting_16k_generalization_note | `docs/exp013_teacher16k_kaggle_note.md` | True | True | `cc64fbca3dfc4a9af2eb53b3270b37c69c75e0c8f1bdb9f8e809d77f3887c1a1` | online synthetic teacher-distill evidence, not frozen JSONL proof |
| supporting_16k_generalization_rows | `docs/paper_assets/exp013_teacher16k_kaggle_summary_rows.json` | True | True | `40bffe26aba3c344746e3ea026224e77679a784e04cb500d27bba73b097b6f04` | online synthetic teacher-distill evidence, not frozen JSONL proof |
| supporting_kaggle_teacher_distill_16k_result | `gpu/results/EXP-013-run-002.md` | True | True | `96a3eb3f265a745014029083d347c883af9cae2cea6c6e26f9b9929e3058ca41` | teacher still parser-calibrated; not the core frozen JSONL proof package |
| negative_no_teacher_task_write_frozen_result | `gpu/results/EXP-009-frozen-taskwrite-4k-a100-001.md` | False | True | `fa2726da7f0528b9bfb2402c3da454e26f6ef8770d562db6320241739725907c` | negative control: task/write pressure alone collapsed |
| decisive_4k_frozen_weak_candidate_breakthrough_gate | `gpu/results/EXP-009-frozen-weak-kaggle-regen-003/breakthrough_decision.json` | True | True | `c3f17e4ad6af5005a176281571fbc47ed2e4565a73541eb60f97aba98cd2c76a` | primary frozen no-parser-label candidate gate; ok=true means breakthrough candidate, still distinguish from 8k follow-up |
| decisive_4k_frozen_weak_candidate_student_report | `gpu/results/EXP-009-frozen-weak-kaggle-regen-003/student_teacher_distilled_frozen_report.json` | True | True | `b1ab7db759747bcd6d94e6cda74b18622ff5e03abe08c849fc8c6ee5a57250ab` | primary frozen JSONL no-parser-label student report |
| decisive_4k_frozen_weak_candidate_predictions | `gpu/results/EXP-009-frozen-weak-kaggle-regen-003/student_teacher_distilled_frozen_predictions.jsonl` | True | True | `0ead6b2bb2bc436385d31b28ca635da0231d57c1ba278d2f45a77d3980e2f558` | external/fixed scorer prediction input/output audit trail |
| decisive_4k_frozen_weak_candidate_proof_summary | `gpu/results/EXP-009-frozen-weak-kaggle-regen-003/proof_summary.json` | True | True | `3a5588d8e0a8658dea1aaeeb46d842be0774c7381cb64d7f58e1606f38cc6bc6` | summary versus locked non-privileged controls |
| decisive_4k_frozen_weak_candidate_environment_probe | `gpu/results/EXP-009-frozen-weak-kaggle-regen-003/env_probe.json` | True | True | `4ab0a1af9bd63a9269ff82d571c75a6880c8d81743cce1ec1a0a76910583d6e4` | Kaggle runtime/CUDA audit metadata |
| completion_audit | `docs/active_goal_completion_audit.md` | True | True | `2511d792a7f340f648480fbd1eecf78defefa1ac39cd1a59d5cf6b895d8afd1f` | final goal completion decision with explicit claim boundaries |

## Breakthrough decision files found

- `gpu/results/EXP-009-frozen-weak-kaggle-regen-003/breakthrough_decision.json`
