import argparse
import math
import unittest

try:
    import torch
except ModuleNotFoundError:  # Local Mac may not have torch; Colab GPU is authoritative.
    torch = None

if torch is not None:
    from experiments.exp_001_sparse_write_router.data import (
        SyntheticAssociativeRecallGenerator,
        SyntheticRecallConfig,
        TokenType,
    )
    from experiments.exp_001_sparse_write_router.models import (
        AlwaysUpdateDeltaMemory,
        ModelConfig,
        RoutedWriteDeltaMemory,
    )
    from experiments.exp_001_sparse_write_router.smoke import run_smoke
    from experiments.exp_001_sparse_write_router.train_eval import run_experiment

@unittest.skipIf(torch is None, "torch is not installed in local environment")
class Exp001SparseWriteRouterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.data_config = SyntheticRecallConfig(
            seq_len=18,
            num_facts=4,
            num_distractors=9,
            num_key_tokens=16,
            num_value_tokens=16,
        )
        self.generator = SyntheticAssociativeRecallGenerator(self.data_config, seed=123)
        self.model_config = ModelConfig(vocab_size=self.data_config.vocab_size, d_model=32, d_key=16, d_value=16)

    def test_generator_produces_expected_shapes_and_token_types(self) -> None:
        batch = self.generator.sample_batch(batch_size=3, device="cpu")
        self.assertEqual(batch["token_ids"].shape, (3, self.data_config.seq_len))
        self.assertEqual(batch["token_type_ids"].shape, (3, self.data_config.seq_len))
        self.assertEqual(batch["target_ids"].shape, (3,))
        self.assertTrue(torch.all(batch["token_type_ids"][:, -1] == int(TokenType.query)))

        query_ids = batch["token_ids"][:, -1]
        self.assertTrue(torch.all(query_ids >= self.data_config.key_offset))
        self.assertTrue(torch.all(query_ids < self.data_config.key_offset + self.data_config.num_key_tokens))


    def test_token_id_ranges_are_disjoint_with_fixed_distractor_vocab(self) -> None:
        cfg = SyntheticRecallConfig(
            seq_len=64,
            num_facts=8,
            num_distractors=47,
            num_distractor_tokens=512,
            num_key_tokens=64,
            num_value_tokens=64,
        )
        self.assertEqual(cfg.distractor_offset, 0)
        self.assertEqual(cfg.key_offset, cfg.distractor_vocab_size)
        self.assertEqual(cfg.value_offset, cfg.distractor_vocab_size + cfg.num_key_tokens)
        distractor_ids = set(range(cfg.distractor_offset, cfg.distractor_offset + cfg.distractor_vocab_size))
        key_ids = set(range(cfg.key_offset, cfg.key_offset + cfg.num_key_tokens))
        value_ids = set(range(cfg.value_offset, cfg.value_offset + cfg.num_value_tokens))
        self.assertFalse(distractor_ids & key_ids)
        self.assertFalse(distractor_ids & value_ids)
        self.assertFalse(key_ids & value_ids)


    def test_token_type_gate_means_reports_key_and_value_separately(self) -> None:
        token_types = torch.tensor([[
            int(TokenType.distractor),
            int(TokenType.key),
            int(TokenType.value),
            int(TokenType.query),
        ]])
        gates = torch.tensor([[0.1, 0.2, 0.8, 0.0]])
        from experiments.exp_001_sparse_write_router.data import token_type_gate_means
        metrics = token_type_gate_means(gates, token_types)
        self.assertAlmostEqual(metrics["gate_on_distractor"], 0.1, places=6)
        self.assertAlmostEqual(metrics["gate_on_key"], 0.2, places=6)
        self.assertAlmostEqual(metrics["gate_on_value"], 0.8, places=6)
        self.assertAlmostEqual(metrics["gate_on_fact"], 0.5, places=6)
        self.assertAlmostEqual(metrics["gate_on_query"], 0.0, places=6)

    def test_models_forward_backward_without_nans(self) -> None:
        batch = self.generator.sample_batch(batch_size=4, device="cpu")
        for model_cls in (AlwaysUpdateDeltaMemory, RoutedWriteDeltaMemory):
            model = model_cls(self.model_config)
            outputs = model(batch["token_ids"], batch["token_type_ids"])
            self.assertEqual(outputs["logits"].shape, (4, self.data_config.vocab_size))
            self.assertEqual(outputs["write_gate"].shape, (4, self.data_config.seq_len))
            self.assertTrue(torch.isfinite(outputs["logits"]).all())
            self.assertTrue(torch.isfinite(outputs["write_gate"]).all())

            loss = torch.nn.functional.cross_entropy(outputs["logits"], batch["target_ids"])
            loss = loss + outputs["write_gate"].mean()
            loss.backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            self.assertTrue(grads)
            self.assertTrue(all(torch.isfinite(grad).all() for grad in grads))

    def test_smoke_script_runs(self) -> None:
        results = run_smoke(device="cpu", seed=7)
        self.assertEqual(results["device"], "cpu")
        for model_name in ("baseline", "routed"):
            with self.subTest(model_name=model_name):
                model_results = results[model_name]
                self.assertIn("loss", model_results)
                self.assertIn("logits_shape", model_results)
                self.assertIn("gate_shape", model_results)
                self.assertGreater(model_results["loss"], 0.0)

    def test_train_eval_returns_json_ready_metrics(self) -> None:
        args = argparse.Namespace(
            steps=2,
            batch_size=4,
            seq_len=self.data_config.seq_len,
            num_facts=self.data_config.num_facts,
            num_distractors=self.data_config.num_distractors,
            num_key_tokens=self.data_config.num_key_tokens,
            num_value_tokens=self.data_config.num_value_tokens,
            lambda_write=0.05,
            eval_steps=2,
            device="cpu",
            seed=5,
        )
        metrics = run_experiment(args)
        self.assertIn("baseline", metrics)
        self.assertIn("routed", metrics)

        for model_name, model_metrics in metrics.items():
            with self.subTest(model_name=model_name):
                for key in (
                    "accuracy",
                    "loss",
                    "write_rate",
                    "gate_on_fact",
                    "gate_on_distractor",
                    "gate_on_query",
                    "latency_ms_per_step",
                ):
                    self.assertIn(key, model_metrics)
                    self.assertTrue(math.isfinite(float(model_metrics[key])))
                self.assertGreater(model_metrics["latency_ms_per_step"], 0.0)


if __name__ == "__main__":
    unittest.main()
