# Latest EXP-013 Upgrade Summary

| file | setting | model | seq_len | exact | query_acc | seq failures | query failures | write_rate | ideal_write_rate | gate_value | gate_distr |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| EXP-013-run-001.md | hard 16k sparse robustness | calibrated_sparse | 16619 | 1.0 | 1.0 | 0/8 | 0/64 | 0.000722 | 0.000722 | 1.0 | 0.0 |
| EXP-013-run-002.md | hard teacher-student | teacher_calibrated | 4331 | 1.0 | 1.0 | 0/4 | 0/32 | 0.002771 | 0.002771 | 1.0 | 0.0 |
| EXP-013-run-002.md | hard teacher-student | teacher_calibrated | 8427 | 1.0 | 1.0 | 0/4 | 0/32 | 0.001424 | 0.001424 | 1.0 | 0.0 |
| EXP-013-run-002.md | hard teacher-student | teacher_calibrated | 16619 | 1.0 | 1.0 | 0/4 | 0/32 | 0.000722 | 0.000722 | 1.0 | 0.0 |
| EXP-013-run-002.md | hard teacher-student | student_teacher_distilled | 4331 | 1.0 | 1.0 | 0/4 | 0/32 | 0.002771 | 0.002771 | 1.0 | 0.0 |
| EXP-013-run-002.md | hard teacher-student | student_teacher_distilled | 8427 | 1.0 | 1.0 | 0/4 | 0/32 | 0.001424 | 0.001424 | 1.0 | 0.0 |
| EXP-013-run-002.md | hard teacher-student | student_teacher_distilled | 16619 | 1.0 | 1.0 | 0/4 | 0/32 | 0.000722 | 0.000722 | 1.0 | 0.0 |
| EXP-013-run-002.md | hard no-route negative | task_write | 4331 | 0.0 | 0.0 | 4/4 | 32/32 | 0.000058 | 0.002771 | 0.0 | 0.000058 |
| EXP-013-run-002.md | hard no-route negative | task_write | 8427 | 0.0 | 0.0 | 4/4 | 32/32 | 0.000119 | 0.001424 | 0.0 | 0.000119 |
| EXP-013-run-002.md | hard no-route negative | task_write | 16619 | 0.0 | 0.0 | 4/4 | 32/32 | 0.000105 | 0.000722 | 0.0 | 0.000106 |

## Interpretation

EXP-013 closes two important controlled-paper upgrade gaps without Colab use:

1. Hard-decoy calibrated sparse memory admission remains exact at 16k in a larger pilot eval.
2. Student routing can be transferred from a calibrated teacher through hard 16k without direct parser route labels for the student, while task+sparsity without route labels fails completely.

## Claim boundary

Safe: hard 16k calibrated sparse robustness and hard 16k teacher-gate route transfer in controlled RULER-style mutable-KV prototypes.

Unsafe: official RULER benchmark performance, label-free route discovery, or fully replicated main-track benchmark closure.
