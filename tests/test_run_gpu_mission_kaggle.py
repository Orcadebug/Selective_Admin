import unittest
from pathlib import Path

from scripts.run_gpu_mission_kaggle import ROOT, iter_files, make_kernel_script


class RunGpuMissionKaggleTests(unittest.TestCase):
    def test_iter_files_excludes_tmp_directory(self):
        rels = [rel for _, rel in iter_files(ROOT)]
        self.assertTrue(rels)
        self.assertFalse(any(rel == Path('tmp') or Path('tmp') in rel.parents for rel in rels))

    def test_kernel_script_creates_gpu_results_directory(self):
        script = make_kernel_script('', ['echo ok'])
        self.assertIn("(ROOT / 'gpu' / 'results').mkdir(parents=True, exist_ok=True)", script)


if __name__ == '__main__':
    unittest.main()
