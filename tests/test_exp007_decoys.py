import unittest

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover - local lightweight env may lack torch
    torch = None


@unittest.skipIf(torch is None, "torch not installed")
class Exp007DecoyTests(unittest.TestCase):
    def test_full_remember_slot_is_value_mask_excludes_decoys(self):
        from experiments.exp_001_sparse_write_router.data import TokenType
        from experiments.exp_007_sparse_kda_transformer.train_eval import Config, masks

        c = Config(num_slots=2, num_queries=1, num_distractors=0, filler_vocab=32, value_vocab=4)
        slot0 = c.slot_offset
        value0 = c.value_offset
        toks = torch.tensor([
            [c.remember_id, slot0, c.is_id, value0, c.mention_id, slot0, c.is_id, value0, c.remember_id, slot0, c.maybe_id, value0, c.what_id, slot0]
        ])
        is_key, is_value, is_query = masks(toks, c)
        self.assertEqual(is_value.nonzero(as_tuple=False).tolist(), [[0, 3]])
        self.assertEqual(is_key.nonzero(as_tuple=False).tolist(), [[0, 1], [0, 9]])
        self.assertEqual(is_query.nonzero(as_tuple=False).tolist(), [[0, 13]])

    def test_generator_seq_len_with_decoys(self):
        from experiments.exp_007_sparse_kda_transformer.train_eval import Config, Gen, masks

        c = Config(num_slots=3, num_queries=2, num_distractors=5, decoy_count=4, filler_vocab=64, value_vocab=8)
        b = Gen(c, seed=1, value_distractor_frac=0.5).sample_batch(2, torch.device('cpu'))
        self.assertEqual(tuple(b['token_ids'].shape), (2, c.seq_len))
        self.assertEqual(c.seq_len, 4 * 3 + 4 * 4 + 5 + 2 * 2)
        self.assertTrue((masks(b['token_ids'], c)[1].sum(1) == c.num_slots).all().item())


if __name__ == '__main__':
    unittest.main()

@unittest.skipIf(torch is None, "torch not installed")
class Exp007OverwriteTests(unittest.TestCase):
    def test_generator_overwrite_count_adds_true_value_events(self):
        from experiments.exp_007_sparse_kda_transformer.train_eval import Config, Gen, masks

        c = Config(num_slots=3, num_queries=2, num_distractors=5, decoy_count=2, overwrite_count=2, filler_vocab=64, value_vocab=8)
        b = Gen(c, seed=7, value_distractor_frac=0.25).sample_batch(2, torch.device('cpu'))
        self.assertEqual(tuple(b['token_ids'].shape), (2, c.seq_len))
        self.assertEqual(c.seq_len, 4 * 3 + 4 * 2 + 4 * 2 + 5 + 2 * 2)
        # Initial facts plus true overwrites should be value-route targets.
        self.assertTrue((masks(b['token_ids'], c)[1].sum(1) == c.num_slots + c.overwrite_count).all().item())
