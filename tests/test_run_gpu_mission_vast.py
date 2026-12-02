import ast
import unittest

from scripts.run_gpu_mission_vast import (
    DONE_MARKER,
    REMOTE_RUNNER_SRC,
    build_offer_query,
    parse_commands,
)


class RunGpuMissionVastTests(unittest.TestCase):
    def test_build_offer_query_is_cheapest_first_with_floors(self):
        query = build_offer_query(min_gpu_ram=12, disk_gb=20, max_dph=0.15, min_dlperf=10.0)
        self.assertIn("order=dph_total", query)
        self.assertIn("gpu_ram>=12", query)
        self.assertIn("dph_total<=0.15", query)
        self.assertIn("dlperf>=10.0", query)
        self.assertIn("disk_space>=25", query)

    def test_remote_runner_source_is_valid_python_and_writes_marker(self):
        tree = ast.parse(REMOTE_RUNNER_SRC)
        self.assertTrue(any(isinstance(node, ast.FunctionDef) and node.name == "main" for node in tree.body))
        self.assertIn("DONE_MARKER", REMOTE_RUNNER_SRC)
        self.assertIn("done_rc.txt", REMOTE_RUNNER_SRC)

    def test_parse_commands_reads_numbered_backtick_commands(self):
        md = (
            "# GPU Mission X\n\n## Commands\n\n"
            "1. `python smoke.py`\n"
            "2. `python train_eval.py --fast`\n\n## Notes\n"
        )
        self.assertEqual(parse_commands(md), ["python smoke.py", "python train_eval.py --fast"])

    def test_done_marker_constant_matches_protocol(self):
        self.assertTrue(DONE_MARKER.startswith("MISSION_DONE rc="))


if __name__ == "__main__":
    unittest.main()
