import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class RecoverySafeCandidateScriptTests(unittest.TestCase):
    def test_wrapper_uses_inspector_before_launching_gpu_runner(self):
        script = (ROOT / 'scripts' / 'run_exp009_recovery_safe_candidate.sh').read_text()
        self.assertIn('inspect_exp009_run_dir.py', script)
        self.assertIn('NO_RECOVERABLE_ARTIFACTS', script)
        self.assertIn('run_exp009_next_proof_candidate.sh', script)
        self.assertIn('bash scripts/run_exp009_next_proof_candidate.sh', script)
        self.assertIn('Refusing duplicate GPU training', script)


if __name__ == '__main__':
    unittest.main()
