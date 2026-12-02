import unittest
from pathlib import Path

from experiments.exp_009_ruler_mutable_kv import frozen_teacher_distill_eval as distill

ROOT = Path(__file__).resolve().parents[1]


class Exp009FrozenTeacherDistillEvalTests(unittest.TestCase):
    def test_parser_defaults_to_reduced_teacher_supervision(self):
        args = distill.parser().parse_args(['--dataset', 'data/x.jsonl', '--out-dir', 'gpu/results/x'])
        self.assertEqual(args.teacher_route_supervision, 0.05)
        self.assertEqual(args.teacher_label_source, 'parser')
        self.assertTrue(args.require_cuda)
        self.assertEqual(args.distill_weight, 0.2)
        self.assertIsNone(args.max_eval_rows)
        self.assertFalse(args.include_task_write)

        smoke_args = distill.parser().parse_args([
            '--dataset', 'data/x.jsonl', '--out-dir', 'gpu/results/x', '--max-eval-rows', '2'
        ])
        self.assertEqual(smoke_args.max_eval_rows, 2)

        weak_args = distill.parser().parse_args([
            '--dataset', 'data/x.jsonl', '--out-dir', 'gpu/results/x',
            '--teacher-label-source', 'weak_candidates',
        ])
        self.assertEqual(weak_args.teacher_label_source, 'weak_candidates')

    def test_student_training_documents_no_parser_route_target(self):
        source = (ROOT / 'experiments' / 'exp_009_ruler_mutable_kv' / 'frozen_teacher_distill_eval.py').read_text()
        student_body = source.split('def train_student', 1)[1].split('def train_task_write', 1)[0]
        self.assertIn('No route_target here', student_body)
        self.assertNotIn('route_target(', student_body)
        self.assertIn('teacher_gate', student_body)

    def test_weak_candidate_teacher_labels_are_noisy_not_parser_labels(self):
        source = (ROOT / 'experiments' / 'exp_009_ruler_mutable_kv' / 'frozen_teacher_distill_eval.py').read_text()
        weak_body = source.split('def weak_candidate_route_target', 1)[1].split('def cfg_from_dataset_row', 1)[0]
        self.assertIn('c.might_id', weak_body)
        self.assertIn('c.not_id', weak_body)
        self.assertIn('c.says_id', weak_body)
        self.assertIn('c.mentioned_id', weak_body)

    def test_reports_include_frozen_eval_timing_and_write_metrics(self):
        source = (ROOT / 'experiments' / 'exp_009_ruler_mutable_kv' / 'frozen_teacher_distill_eval.py').read_text()
        self.assertIn('frozen_eval_metrics', source)
        self.assertIn('mean_write_rate', source)
        self.assertIn('frozen_eval_tokens_per_s', source)
        self.assertIn('route_precision', source)
        self.assertIn('route_exact_event_set_match', source)
        self.assertIn('invalid_prediction_rate', source)
        self.assertIn('__INVALID_TOKEN_', source)
        self.assertIn('evaluation audit', source)
        self.assertIn('not an optimized sparse kernel speed claim', source)
        self.assertIn('refusing to fall back to CPU', source)


if __name__ == '__main__':
    unittest.main()
