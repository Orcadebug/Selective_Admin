import json
import tempfile
import unittest
from pathlib import Path

from experiments.exp_009_ruler_mutable_kv.evaluate_jsonl_baselines import (
    evaluate,
    predict_first_true,
    predict_latest_any_key_value,
    predict_latest_global_value,
    predict_latest_true,
    predict_latest_true_ignore_key,
    predict_majority_true,
    predict_budget_matched_random_sparse,
    predict_budget_matched_first_candidate_sparse,
    predict_budget_matched_last_candidate_sparse,
    predict_budget_matched_evenly_spaced_sparse,
    predict_budget_matched_query_key_last_sparse,
    predict_chunk_memory_64,
    predict_chunk_memory_256,
)


class Exp009JsonlBaselineTests(unittest.TestCase):
    def test_symbolic_readers_distinguish_overwrite_and_decoy(self):
        text = ' . '.join([
            'THE VALUE OF KEY K0 IS V1',
            'THE VALUE OF KEY K0 MIGHT V9',
            'WHAT IS VALUE OF KEY K0 ?',
            'THE VALUE OF KEY K0 IS V2',
            'WHAT IS VALUE OF KEY K0 ?',
        ])
        self.assertEqual(predict_latest_true(text), ['V1', 'V2'])
        self.assertEqual(predict_first_true(text), ['V1', 'V1'])
        self.assertEqual(predict_majority_true(text), ['V1', 'V1'])
        self.assertEqual(predict_latest_any_key_value(text), ['V9', 'V2'])
        self.assertEqual(predict_latest_global_value(text), ['V9', 'V2'])
        self.assertEqual(predict_latest_true_ignore_key(text), ['V1', 'V2'])
        # Budget-matched sparse controllers return one answer per query but are
        # not privileged to choose the true write rather than decoy mentions.
        self.assertEqual(len(predict_budget_matched_random_sparse(text)), 2)
        self.assertEqual(len(predict_budget_matched_first_candidate_sparse(text)), 2)
        self.assertEqual(len(predict_budget_matched_last_candidate_sparse(text)), 2)
        self.assertEqual(len(predict_budget_matched_evenly_spaced_sparse(text)), 2)
        self.assertEqual(len(predict_budget_matched_query_key_last_sparse(text)), 2)
        self.assertEqual(predict_chunk_memory_64(text), ['V9', 'V2'])
        self.assertEqual(predict_chunk_memory_256(text), ['V9', 'V2'])

    def test_symbolic_readers_support_paraphrase_surfaces(self):
        text = ' . '.join([
            'REMEMBER KEY K0 AS V1',
            'SOMEONE CLAIMED KEY K0 AS V9',
            'WHAT IS VALUE OF KEY K0 ?',
            'UPDATE KEY K0 TO V2',
            'WHAT IS VALUE OF KEY K0 ?',
        ])
        self.assertEqual(predict_latest_true(text), ['V1', 'V2'])
        self.assertEqual(predict_first_true(text), ['V1', 'V1'])
        self.assertEqual(predict_latest_any_key_value(text), ['V9', 'V2'])

    def test_evaluate_single_query_rows_scores_current_query_only(self):
        row = {
            'input': ' . '.join([
                'THE VALUE OF KEY K0 IS V1',
                'WHAT IS VALUE OF KEY K0 ?',
                'THE VALUE OF KEY K0 IS V2',
                'WHAT IS VALUE OF KEY K0 ?',
            ]),
            'question': 'WHAT IS VALUE OF KEY K0 ?',
            'outputs': ['V2'],
        }
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'single.jsonl'
            path.write_text(json.dumps(row) + '\n')
            res = evaluate(path)
        self.assertEqual(res['baselines']['latest_true']['exact_match'], 1.0)
        self.assertEqual(res['baselines']['latest_true']['pred_len_mismatch'], 0)
        self.assertLess(res['baselines']['first_true']['accuracy'], 1.0)
        self.assertIn('budget_matched_random_sparse', res['baselines'])

    def test_evaluate_jsonl_reports_shortcut_failures(self):
        rows = [
            {
                'input': ' . '.join([
                    'THE VALUE OF KEY K0 IS V1',
                    'THE VALUE OF KEY K0 MIGHT V9',
                    'WHAT IS VALUE OF KEY K0 ?',
                    'THE VALUE OF KEY K0 IS V2',
                    'WHAT IS VALUE OF KEY K0 ?',
                ]),
                'outputs': ['V1', 'V2'],
            }
        ]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'x.jsonl'
            path.write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
            res = evaluate(path)
        self.assertEqual(res['baselines']['latest_true']['exact_match'], 1.0)
        self.assertLess(res['baselines']['first_true']['accuracy'], 1.0)
        self.assertLess(res['baselines']['majority_true']['accuracy'], 1.0)
        self.assertIn('budget_matched_random_sparse', res['baselines'])
        self.assertIn('budget_matched_first_candidate_sparse', res['baselines'])
        self.assertIn('budget_matched_last_candidate_sparse', res['baselines'])
        self.assertIn('budget_matched_evenly_spaced_sparse', res['baselines'])
        self.assertIn('budget_matched_query_key_last_sparse', res['baselines'])
        self.assertIn('chunk_memory_64', res['baselines'])
        self.assertIn('chunk_memory_256', res['baselines'])
        self.assertLess(res['baselines']['latest_any_key_value']['accuracy'], 1.0)
        self.assertLess(res['baselines']['latest_global_value']['accuracy'], 1.0)


if __name__ == '__main__':
    unittest.main()
