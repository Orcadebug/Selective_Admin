import py_compile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'experiments' / 'exp_009_ruler_mutable_kv' / 'train_eval.py'


class Exp009TrainEvalSurfaceGeneralizationScaffoldTests(unittest.TestCase):
    def test_train_eval_source_compiles(self):
        py_compile.compile(str(SOURCE), doraise=True)

    def test_source_contains_surface_family_flags_and_ids(self):
        source = SOURCE.read_text()
        self.assertIn('surface_family', source)
        self.assertIn('train-surface-family', source)
        self.assertIn('eval-surface-family', source)
        for token_name in [
            'remember_id', 'update_id', 'assign_id', 'means_id',
            'claim_id', 'maybe_id', 'rumor_id', 'deny_id',
        ]:
            self.assertIn(token_name, source)

    def test_source_mentions_heldout_eval_family(self):
        source = SOURCE.read_text()
        self.assertIn("surface_family == 'heldout_eval'", source)
        self.assertIn('eval_surface_family', source)

    def test_true_fact_source_marks_key_and_value_token_types(self):
        source = SOURCE.read_text()
        self.assertIn("types[i] = int(TokenType.key)", source)
        self.assertIn("types[i] = int(TokenType.value)", source)

if __name__ == '__main__':
    unittest.main()
