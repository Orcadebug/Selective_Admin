import json
import tempfile
import unittest
from pathlib import Path

from scripts.summarize_kaggle_json_results import extract_metric_blocks, summarize


class SummarizeKaggleJsonResultsTests(unittest.TestCase):
    def test_extracts_metric_json_from_kaggle_log_array(self):
        metric = {
            "dense": {
                "evals": [
                    {"seq_len": 10, "exact_match": 0.0, "query_accuracy": 0.5, "write_rate": 0.9, "gate_on_value": 1.0, "gate_on_distractor": 1.0}
                ],
                "train_ms_per_step": 12.3,
            }
        }
        logs = [
            {"stream_name": "stdout", "data": "----- stdout -----\n" + json.dumps(metric, indent=2) + "\n----- returncode: 0 -----\n"}
        ]
        md = "## Kaggle logs\n\n```text\n" + json.dumps(logs) + "\n```\n"
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "result.md"
            path.write_text(md)
            blocks = extract_metric_blocks(path)
            rows = summarize([path])
        self.assertEqual(len(blocks), 1)
        self.assertEqual(rows[0]["model"], "dense")
        self.assertEqual(rows[0]["seq_len"], 10)
        self.assertEqual(rows[0]["train_ms_per_step"], 12.3)


if __name__ == "__main__":
    unittest.main()
