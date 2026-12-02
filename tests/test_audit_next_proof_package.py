import unittest

from scripts.audit_next_proof_package import audit, emit_markdown


class AuditNextProofPackageTests(unittest.TestCase):
    def test_audit_reports_breakthrough_and_control_bar(self):
        result = audit()
        self.assertEqual(result['overall_status'], 'BREAKTHROUGH_READY')
        self.assertTrue(result['breakthrough_state']['ok'])
        self.assertEqual(result['primary_4k_control_bar']['name'], 'latest_any_key_value')
        self.assertGreater(result['primary_4k_control_bar']['accuracy'], 0.7)
        self.assertGreaterEqual(len(result['requirements']), 5)

    def test_markdown_contains_requirement_matrix(self):
        md = emit_markdown(audit())
        self.assertIn('Requirement matrix', md)
        self.assertIn('frozen benchmark-style JSONL', md)
        self.assertIn('Current control bars', md)


if __name__ == '__main__':
    unittest.main()
