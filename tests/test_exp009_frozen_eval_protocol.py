import json
import tempfile
import unittest
from pathlib import Path

from experiments.exp_009_ruler_mutable_kv.frozen_eval_protocol import evaluate_protocol, validate_rows


class Exp009FrozenEvalProtocolTests(unittest.TestCase):
    def test_validate_rows_requires_fixed_qa_schema(self):
        rows = [
            {
                'id': 'a',
                'input': 'THE VALUE OF KEY K0 IS V1 . WHAT IS VALUE OF KEY K0 ?',
                'question': 'WHAT IS VALUE OF KEY K0 ?',
                'outputs': ['V1'],
                'answers': ['V1'],
            }
        ]
        report = validate_rows(rows)
        self.assertTrue(report['valid'])
        self.assertTrue(report['is_single_query_file'])
        self.assertEqual(report['num_outputs'], 1)

    def test_evaluate_protocol_scores_predictions_and_hashes_dataset(self):
        row = {
            'id': '0-0',
            'input': 'THE VALUE OF KEY K0 IS V1 . WHAT IS VALUE OF KEY K0 ?',
            'question': 'WHAT IS VALUE OF KEY K0 ?',
            'outputs': ['V1'],
            'answers': ['V1'],
        }
        pred = {'id': '0-0', 'prediction': 'V1'}
        with tempfile.TemporaryDirectory() as td:
            dataset = Path(td) / 'heldout.jsonl'
            predictions = Path(td) / 'predictions.jsonl'
            dataset.write_text(json.dumps(row) + '\n')
            predictions.write_text(json.dumps(pred) + '\n')
            report = evaluate_protocol(dataset, predictions)
        self.assertEqual(report['protocol'], 'exp009_ruler_style_frozen_v1')
        self.assertEqual(len(report['dataset_sha256']), 64)
        self.assertTrue(report['validation']['valid'])
        self.assertEqual(report['model_score']['exact_match'], 1.0)
        self.assertIn('budget_matched_random_sparse', report['baselines'])


if __name__ == '__main__':
    unittest.main()
