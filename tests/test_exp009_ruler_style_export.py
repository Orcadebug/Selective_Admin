import json
import tempfile
import unittest
from pathlib import Path

from experiments.exp_009_ruler_mutable_kv.export_ruler_style import TextConfig, make_example, make_single_query_examples, main


class Exp009RulerStyleExportTests(unittest.TestCase):
    def test_make_example_outputs_latest_overwrite_values(self):
        cfg = TextConfig(num_keys=4, num_queries=2, decoy_count=3, overwrite_count=2, distractor_count=8, value_vocab=16, hard_decoy_templates=True)
        ex = make_example(cfg, seed=123, example_id=0)
        self.assertEqual(ex['id'], 0)
        self.assertEqual(ex['index'], 0)
        self.assertEqual(ex['answer_prefix'], ' Answer:')
        self.assertEqual(ex['length_w_model_temp'], ex['length'] + 1)
        self.assertEqual(ex['length_unit'], 'whitespace_tokens')
        self.assertGreaterEqual(ex['length'], ex['segment_length'])
        self.assertEqual(len(ex['outputs']), cfg.num_queries + cfg.overwrite_count)
        self.assertEqual(len(ex['query_keys']), cfg.num_queries + cfg.overwrite_count)
        self.assertEqual(len(ex['overwrite_trace']), cfg.overwrite_count)
        for item in ex['overwrite_trace']:
            self.assertIn(item['value'], ex['outputs'])
        self.assertIn('THE VALUE OF KEY', ex['input'])
        self.assertIn('WHAT IS VALUE OF KEY', ex['input'])
        self.assertIn('not official RULER', ex['claim_boundary'])


    def test_single_query_export_rows_are_truncated_and_officialish(self):
        cfg = TextConfig(num_keys=4, num_queries=2, decoy_count=2, overwrite_count=2, distractor_count=8, value_vocab=16, hard_decoy_templates=True)
        rows = make_single_query_examples(cfg, seed=321, example_id=5)
        self.assertEqual(len(rows), cfg.num_queries + cfg.overwrite_count)
        for idx, row in enumerate(rows):
            self.assertEqual(row['source_example_id'], 5)
            self.assertEqual(row['query_index'], idx)
            self.assertEqual(row['outputs'], row['answers'])
            self.assertEqual(row['answer_prefix'], ' Answer:')
            self.assertEqual(row['length_w_model_temp'], row['length'] + 1)
            self.assertEqual(row['length_unit'], 'whitespace_tokens')
            self.assertGreaterEqual(row['length'], row['segment_length'])
            self.assertIsInstance(row['index'], int)
            self.assertEqual(len(row['outputs']), 1)
            self.assertIn('context', row)
            self.assertIn('question', row)
            self.assertTrue(row['input'].endswith(row['question']))
            self.assertIn('not official RULER', row['claim_boundary'])

    def test_make_example_supports_paraphrase_surface_families(self):
        cfg = TextConfig(
            num_keys=4,
            num_queries=2,
            decoy_count=3,
            overwrite_count=2,
            distractor_count=8,
            value_vocab=16,
            hard_decoy_templates=True,
            surface_family='mixed_train',
        )
        ex = make_example(cfg, seed=123, example_id=0)
        self.assertEqual(ex['config']['surface_family'], 'mixed_train')
        self.assertIn('WHAT IS VALUE OF KEY', ex['input'])
        self.assertTrue(any(phrase in ex['input'] for phrase in ['REMEMBER KEY', 'SOMEONE CLAIMED KEY', 'DO NOT STORE KEY']))

    def test_main_writes_jsonl(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / 'examples.jsonl'
            main(['--out', str(out), '--num-examples', '2', '--seed', '7', '--distractor-count', '4', '--hard-decoy-templates'])
            lines = out.read_text().splitlines()
            self.assertEqual(len(lines), 2)
            parsed = [json.loads(line) for line in lines]
            self.assertEqual([p['id'] for p in parsed], [0, 1])
            self.assertTrue(all('input' in p and 'outputs' in p for p in parsed))

    def test_main_accepts_surface_family_flag(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / 'examples.jsonl'
            main([
                '--out', str(out), '--num-examples', '1', '--seed', '9', '--distractor-count', '4',
                '--surface-family', 'heldout_eval', '--hard-decoy-templates'
            ])
            row = json.loads(out.read_text().splitlines()[0])
            self.assertEqual(row['config']['surface_family'], 'heldout_eval')
            self.assertTrue(any(phrase in row['input'] for phrase in ['HAS NOW BEEN ASSIGNED', 'UPDATE KEY', 'FROM THIS POINT ONWARD KEY', 'MAY LATER BECOME', 'RUMOR KEY']))


if __name__ == '__main__':
    unittest.main()
