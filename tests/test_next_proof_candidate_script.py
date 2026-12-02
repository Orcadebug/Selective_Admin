import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class NextProofCandidateScriptTests(unittest.TestCase):
    def test_script_runs_primary_weak_candidate_and_summary_only(self):
        script = (ROOT / 'scripts' / 'run_exp009_next_proof_candidate.sh').read_text()
        self.assertIn('frozen_teacher_distill_eval', script)
        self.assertIn('--teacher-label-source weak_candidates', script)
        self.assertIn('SKIP_TEACHER_SCORE', script)
        self.assertIn('ONLY_TASK_WRITE', script)
        self.assertIn('SOFT_EVAL', script)
        self.assertIn('INCLUDE_TASK_WRITE', script)
        self.assertIn('PROOF_SMOKE', script)
        self.assertIn('--max-eval-rows', script)
        self.assertIn('PyTorch is not installed', script)
        self.assertIn('torch.cuda.is_available()', script)
        self.assertIn('refusing to run EXP-009 proof candidate on CPU', script)
        self.assertIn('summarize_exp009_frozen_reports.py', script)
        self.assertIn('check_exp009_breakthrough.py', script)
        self.assertIn('breakthrough_decision.json', script)
        self.assertIn('env_probe.json', script)
        self.assertIn('torch.__version__', script)
        self.assertIn('exp009_frozen_eval_protocol_report_multiquery.json', script)
        self.assertNotIn('--teacher-label-source parser', script)


if __name__ == '__main__':
    unittest.main()
