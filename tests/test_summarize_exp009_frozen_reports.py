import json
import tempfile
import unittest
from pathlib import Path

from scripts.summarize_exp009_frozen_reports import summarize, markdown_table


class SummarizeExp009FrozenReportsTests(unittest.TestCase):
    def test_summarize_flags_student_breakthrough_against_controls(self):
        baseline = {
            'baselines': {
                'latest_true': {'accuracy': 1.0, 'exact_match': 1.0},
                'latest_any_key_value': {'accuracy': 0.7, 'exact_match': 0.01},
                'budget_matched_random_sparse': {'accuracy': 0.3, 'exact_match': 0.0},
            }
        }
        student = {
            'model_score': {'accuracy': 0.8, 'exact_match': 0.5},
            'neural_run': {
                'name': 'student_teacher_distilled_frozen',
                'student_uses_parser_route_target': False,
                'teacher_label_source': 'weak_candidates',
                'frozen_eval_metrics': {
                    'mean_write_rate': 0.003,
                    'ideal_write_rate': 0.0028,
                    'route_f1': 0.9,
                    'route_exact_event_set_match': 0.75,
                    'frozen_eval_ms_per_row': 12.0,
                },
            },
        }
        with tempfile.TemporaryDirectory() as td:
            base_path = Path(td) / 'baseline.json'
            report_path = Path(td) / 'student_report.json'
            base_path.write_text(json.dumps(baseline))
            report_path.write_text(json.dumps(student))
            summary = summarize([report_path], base_path)
        self.assertTrue(summary['student_breakthrough'])
        self.assertIn('PROMISING', summary['decision'])
        self.assertIn('route_f1', markdown_table(summary['rows']))

    def test_summarize_rejects_student_below_control(self):
        baseline = {'baselines': {'latest_true': {'accuracy': 1.0, 'exact_match': 1.0}, 'x': {'accuracy': 0.7, 'exact_match': 0.2}}}
        student = {'model_score': {'accuracy': 0.6, 'exact_match': 0.3}, 'neural_run': {'name': 'student_teacher_distilled_frozen', 'frozen_eval_metrics': {}}}
        with tempfile.TemporaryDirectory() as td:
            base_path = Path(td) / 'baseline.json'
            report_path = Path(td) / 'student_report.json'
            base_path.write_text(json.dumps(baseline))
            report_path.write_text(json.dumps(student))
            summary = summarize([report_path], base_path)
        self.assertFalse(summary['student_breakthrough'])
        self.assertIn('NO_BREAKTHROUGH', summary['decision'])


if __name__ == '__main__':
    unittest.main()
