import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ScaffoldTests(unittest.TestCase):
    def test_required_directories_exist(self):
        for relative in [
            "docs",
            "gpu/missions/pending",
            "gpu/missions/running",
            "gpu/missions/done",
            "gpu/results",
            "gpu/status",
            "gpu/runner",
            "scripts",
            "src/architectures",
            "src/kernels",
            "src/utils",
            "experiments",
            "tests",
            "colab",
        ]:
            with self.subTest(relative=relative):
                self.assertTrue((ROOT / relative).is_dir(), relative)

    def test_protocol_documents_exist(self):
        for relative in [
            "README.md",
            "docs/experiment_protocol.md",
            "docs/agent_contract.md",
            "gpu/runner/smoke_cuda.py",
            "scripts/create_gpu_mission.py",
            "scripts/run_codex_task.py",
        ]:
            with self.subTest(relative=relative):
                self.assertTrue((ROOT / relative).is_file(), relative)

    def test_kaggle_runner_excludes_large_local_artifacts(self):
        script = (ROOT / "scripts" / "run_gpu_mission_kaggle.py").read_text()
        for excluded in ["'docs'", "'paper'", "'paper_ingredients'", "'papers'", "'data'", "'codex_outputs'"]:
            with self.subTest(excluded=excluded):
                self.assertIn(excluded, script)

    def test_exp009_eval_reports_failure_counts(self):
        script = (ROOT / "experiments" / "exp_009_ruler_mutable_kv" / "train_eval.py").read_text()
        for field in ["'n_sequences'", "'sequence_failures'", "'n_queries'", "'query_failures'", "'ideal_write_rate'"]:
            with self.subTest(field=field):
                self.assertIn(field, script)

    def test_exp009_frozen_distill_has_disconnect_recovery_hooks(self):
        script = (ROOT / "experiments" / "exp_009_ruler_mutable_kv" / "frozen_teacher_distill_eval.py").read_text()
        for token in ["write_run_state", "save_checkpoint", "--eval-flush-every", "--save-checkpoints", "--score-checkpoint", "load_checkpoint_model"]:
            with self.subTest(token=token):
                self.assertIn(token, script)

    def test_exp009_learned_dense_baseline_has_recovery_hooks(self):
        script = (ROOT / "experiments" / "exp_009_ruler_mutable_kv" / "neural_frozen_eval.py").read_text()
        for token in ["--mode", "dense", "write_run_state", "save_checkpoint", "invalid_prediction_rate", "--eval-flush-every"]:
            with self.subTest(token=token):
                self.assertIn(token, script)


if __name__ == "__main__":
    unittest.main()
