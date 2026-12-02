import unittest

from experiments.exp_009_ruler_mutable_kv.text_tokenizer import segment_to_ids, text_to_token_ids, output_surface
from types import SimpleNamespace


def make_cfg(num_keys=2, filler_vocab=64, value_vocab=4):
    return SimpleNamespace(
        filler_vocab=filler_vocab, num_keys=num_keys, value_vocab=value_vocab,
        the_id=filler_vocab, value_word_id=filler_vocab + 1, of_id=filler_vocab + 2, key_word_id=filler_vocab + 3,
        is_id=filler_vocab + 4, might_id=filler_vocab + 5, mentioned_id=filler_vocab + 7, with_id=filler_vocab + 8,
        what_id=filler_vocab + 9, qmark_id=filler_vocab + 10, not_id=filler_vocab + 11, says_id=filler_vocab + 12,
        key_offset=filler_vocab + 13, value_offset=filler_vocab + 13 + num_keys,
    )


class Exp009TextTokenizerTests(unittest.TestCase):
    def test_segment_to_ids_matches_train_eval_config(self):
        cfg = make_cfg(num_keys=2, filler_vocab=64, value_vocab=4)
        k0 = cfg.key_offset
        v1 = cfg.value_offset + 1
        self.assertEqual(
            segment_to_ids('THE VALUE OF KEY K0 IS V1', cfg),
            [cfg.the_id, cfg.value_word_id, cfg.of_id, cfg.key_word_id, k0, cfg.is_id, v1],
        )
        self.assertEqual(
            segment_to_ids('THE VALUE OF KEY K0 NOT V1', cfg),
            [cfg.the_id, cfg.value_word_id, cfg.of_id, cfg.key_word_id, k0, cfg.not_id, v1],
        )
        self.assertEqual(
            segment_to_ids('WHAT IS VALUE OF KEY K0 ?', cfg),
            [cfg.what_id, cfg.is_id, cfg.value_word_id, cfg.of_id, cfg.key_word_id, k0, cfg.qmark_id],
        )

    def test_text_to_token_ids_folds_large_fillers_and_roundtrips_values(self):
        cfg = make_cfg(num_keys=2, filler_vocab=64, value_vocab=4)
        ids = text_to_token_ids('F130 . V2 . THE VALUE OF KEY K1 IS V3', cfg)
        self.assertEqual(ids[0], 130 % cfg.filler_vocab)
        self.assertEqual(ids[1], cfg.value_offset + 2)
        self.assertEqual(output_surface(cfg.value_offset + 3, cfg), 'V3')

    def test_paraphrase_surfaces_collapse_to_semantic_ids(self):
        cfg = make_cfg(num_keys=2, filler_vocab=64, value_vocab=4)
        k0 = cfg.key_offset
        v1 = cfg.value_offset + 1
        self.assertEqual(
            segment_to_ids('REMEMBER KEY K0 AS V1', cfg),
            [cfg.the_id, cfg.value_word_id, cfg.of_id, cfg.key_word_id, k0, cfg.is_id, v1],
        )
        self.assertEqual(
            segment_to_ids('KEY K0 HAS NOW BEEN ASSIGNED V1', cfg),
            [cfg.the_id, cfg.value_word_id, cfg.of_id, cfg.key_word_id, k0, cfg.is_id, v1],
        )
        self.assertEqual(
            segment_to_ids('KEY K0 MAY LATER BECOME V1', cfg),
            [cfg.the_id, cfg.value_word_id, cfg.of_id, cfg.key_word_id, k0, cfg.might_id, v1],
        )
        self.assertEqual(
            segment_to_ids('DO NOT STORE KEY K0 AS V1', cfg),
            [cfg.the_id, cfg.value_word_id, cfg.of_id, cfg.key_word_id, k0, cfg.not_id, v1],
        )
        self.assertEqual(
            segment_to_ids('KEY K0 WAS ONLY MENTIONED WITH V1', cfg),
            [cfg.mentioned_id, cfg.key_word_id, k0, cfg.with_id, cfg.value_word_id, cfg.of_id, v1],
        )


if __name__ == '__main__':
    unittest.main()
