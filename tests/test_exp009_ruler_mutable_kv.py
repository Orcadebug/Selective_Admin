import unittest

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover - local lightweight env may lack torch
    torch = None


@unittest.skipIf(torch is None, "torch not installed")
class Exp009RulerMutableKvTests(unittest.TestCase):
    def test_true_write_mask_excludes_ruler_style_decoys(self):
        from experiments.exp_009_ruler_mutable_kv.train_eval import Config, masks

        c = Config(num_keys=2, num_queries=1, num_distractors=0, filler_vocab=64, value_vocab=4, hard_decoy_templates=True)
        k0 = c.key_offset
        v0 = c.value_offset
        toks = torch.tensor([
            [
                # true write: THE VALUE OF KEY K IS V
                c.the_id, c.value_word_id, c.of_id, c.key_word_id, k0, c.is_id, v0,
                # decoy: THE VALUE OF KEY K MIGHT V
                c.the_id, c.value_word_id, c.of_id, c.key_word_id, k0, c.might_id, v0,
                # hard decoy: THE VALUE OF KEY K NOT V
                c.the_id, c.value_word_id, c.of_id, c.key_word_id, k0, c.not_id, v0,
                # query: WHAT IS VALUE OF KEY K ?
                c.what_id, c.is_id, c.value_word_id, c.of_id, c.key_word_id, k0, c.qmark_id,
            ]
        ])
        is_key, is_value, is_query = masks(toks, c)
        self.assertEqual(is_value.nonzero(as_tuple=False).tolist(), [[0, 6]])
        self.assertEqual(is_query.nonzero(as_tuple=False).tolist(), [[0, 25]])
        # Keys inside decoys are syntactically key-like for pending-key state, but only IS value writes route.
        self.assertEqual(is_key.nonzero(as_tuple=False).tolist(), [[0, 4], [0, 11], [0, 18]])

    def test_generator_seq_len_and_event_count_with_hard_decoys(self):
        from experiments.exp_009_ruler_mutable_kv.train_eval import Config, Gen, masks

        c = Config(
            num_keys=4,
            num_queries=2,
            num_distractors=11,
            decoy_count=5,
            overwrite_count=3,
            query_after_overwrites=True,
            filler_vocab=128,
            value_vocab=16,
            hard_decoy_templates=True,
        )
        b = Gen(c, seed=3, value_distractor_frac=0.5).sample_batch(2, torch.device('cpu'))
        self.assertEqual(tuple(b['token_ids'].shape), (2, c.seq_len))
        expected_len = c.num_keys * 7 + c.overwrite_count * 7 + c.decoy_count * 7 + c.num_distractors + c.total_queries * 7
        self.assertEqual(c.seq_len, expected_len)
        self.assertTrue((masks(b['token_ids'], c)[1].sum(1) == c.num_keys + c.overwrite_count).all().item())
        self.assertEqual(tuple(b['target_ids'].shape), (2, c.total_queries))


if __name__ == '__main__':
    unittest.main()
