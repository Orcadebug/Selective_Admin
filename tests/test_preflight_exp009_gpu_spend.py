import unittest

from scripts.preflight_exp009_gpu_spend import decide, emit_markdown


class PreflightExp009GpuSpendTests(unittest.TestCase):
    def test_allows_only_when_blocked_and_no_artifacts(self):
        result = decide('BLOCKED_ON_DECISIVE_FROZEN_GPU_RESULT', 'NO_RECOVERABLE_ARTIFACTS: fresh run may be needed')
        self.assertTrue(result['allow_fresh_gpu'])
        self.assertEqual(result['decision'], 'ALLOW_ONE_FRESH_RECOVERY_SAFE_GPU_RUN')

    def test_blocks_when_checkpoint_recovery_possible(self):
        result = decide('BLOCKED_ON_DECISIVE_FROZEN_GPU_RESULT', 'RECOVERY_POSSIBLE: checkpoints exist')
        self.assertFalse(result['allow_fresh_gpu'])
        self.assertEqual(result['decision'], 'DO_NOT_START_FRESH_GPU')

    def test_markdown_includes_next_command_when_allowed(self):
        md = emit_markdown({
            'decision': 'ALLOW_ONE_FRESH_RECOVERY_SAFE_GPU_RUN',
            'allow_fresh_gpu': True,
            'objective_status': 'BLOCKED_ON_DECISIVE_FROZEN_GPU_RESULT',
            'inspection_recommendation': 'NO_RECOVERABLE_ARTIFACTS',
            'colab': {'checked': False},
            'reasons': ['ok'],
            'next_command_if_allowed': 'scripts/run_exp009_recovery_safe_candidate.sh x',
        })
        self.assertIn('Next command', md)
        self.assertIn('recovery_safe', md)


if __name__ == '__main__':
    unittest.main()
