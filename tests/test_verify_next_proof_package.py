import unittest

from scripts.verify_next_proof_package import verify


class VerifyNextProofPackageTests(unittest.TestCase):
    def test_current_next_proof_package_artifacts_verify(self):
        result = verify()
        self.assertTrue(result['ok'], result['errors'])
        self.assertEqual(result['datasets_checked'], 4)
        self.assertEqual(result['reports_checked'], 4)
        self.assertGreaterEqual(result['required_files_checked'], 15)


if __name__ == '__main__':
    unittest.main()
