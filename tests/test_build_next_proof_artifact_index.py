import unittest

from scripts.build_next_proof_artifact_index import build_index, emit_markdown


class BuildNextProofArtifactIndexTests(unittest.TestCase):
    def test_index_has_required_artifacts_and_honest_status(self):
        index = build_index()
        self.assertGreaterEqual(index['artifact_count'], 20)
        self.assertEqual(index['missing_required'], [])
        self.assertEqual(index['overall_status'], 'BREAKTHROUGH_ARTIFACT_PRESENT')
        self.assertIn('gpu/results/EXP-009-frozen-weak-kaggle-regen-003/breakthrough_decision.json', index['decisive_ok_decisions'])

    def test_markdown_lists_claim_boundaries(self):
        md = emit_markdown(build_index())
        self.assertIn('Artifact Index', md)
        self.assertIn('supporting_kaggle_teacher_distill_16k_result', md)
        self.assertIn('not decisive frozen JSONL proof', md)
        self.assertIn('decisive_4k_frozen_weak_candidate_breakthrough_gate', md)


if __name__ == '__main__':
    unittest.main()
