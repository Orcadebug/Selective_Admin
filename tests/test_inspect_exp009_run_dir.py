import json
import tempfile
import unittest
from pathlib import Path

from scripts.inspect_exp009_run_dir import emit_markdown, inspect_run_dir


class InspectExp009RunDirTests(unittest.TestCase):
    def test_recommends_gate_only_when_reports_and_summary_exist(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / 'student_teacher_distilled_frozen_report.json').write_text(json.dumps({
                'model_score': {'accuracy': 0.9, 'exact_match': 0.8},
                'neural_run': {'name': 'student_teacher_distilled_frozen', 'frozen_eval_metrics': {'route_f1': 0.95}},
            }))
            (d / 'proof_summary.json').write_text(json.dumps({'rows': []}))
            result = inspect_run_dir(d)
        self.assertEqual(result['recommendation'], 'RUN_BREAKTHROUGH_GATE_ONLY: reports and proof_summary exist; run check_exp009_breakthrough.py locally before any relaunch.')
        self.assertEqual(result['reports'][0]['accuracy'], 0.9)

    def test_recommends_stop_when_decision_exists(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / 'breakthrough_decision.json').write_text(json.dumps({'ok': False, 'status': 'NO_BREAKTHROUGH'}))
            result = inspect_run_dir(d)
        self.assertTrue(result['recommendation'].startswith('STOP_NO_BREAKTHROUGH_RECORDED'))

    def test_markdown_mentions_recommendation(self):
        with tempfile.TemporaryDirectory() as td:
            md = emit_markdown(inspect_run_dir(Path(td)))
        self.assertIn('Recommendation', md)
        self.assertIn('NO_RECOVERABLE_ARTIFACTS', md)


if __name__ == '__main__':
    unittest.main()
