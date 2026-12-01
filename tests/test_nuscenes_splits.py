"""Scene split checks without importing nuScenes, PyTorch or the CUDA stack."""

import importlib.util
from pathlib import Path
import unittest

path = Path(__file__).resolve().parents[1] / "src/dataset/nuscenes_splits.py"
spec = importlib.util.spec_from_file_location("nuscenes_split_test", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
select = module.select_nuscenes_scene_names


class NuScenesSplitTests(unittest.TestCase):
    splits = {"mini_train": ["mini_a"], "mini_val": ["mini_b"],
              "train": ["train_a", "train_b"], "val": ["val_a"], "test": ["test_a"]}

    def test_mini_evaluation_remains_mini_val(self):
        self.assertEqual(select("v1.0-mini", "train", self.splits), {"mini_a"})
        for stage in ["val", "test"]:
            self.assertEqual(select("v1.0-mini", stage, self.splits), {"mini_b"})

    def test_trainval_local_test_uses_annotated_val(self):
        self.assertEqual(select("v1.0-trainval", "test", self.splits), {"val_a"})
        self.assertEqual(select("v1.0-trainval", "val", self.splits), {"val_a"})

    def test_train_and_local_test_are_disjoint(self):
        train = select("v1.0-trainval", "train", self.splits)
        test = select("v1.0-trainval", "test", self.splits)
        self.assertEqual(train, {"train_a", "train_b"})
        self.assertFalse(train & test)

    def test_official_test_is_not_silently_treated_as_trainval(self):
        self.assertEqual(select("v1.0-test", "test", self.splits), {"test_a"})
        with self.assertRaises(ValueError):
            select("v1.0-test", "train", self.splits)

    def test_invalid_version_or_stage_is_rejected(self):
        with self.assertRaises(ValueError):
            select("v1.0-typo", "test", self.splits)
        with self.assertRaises(ValueError):
            select("v1.0-trainval", "testing", self.splits)


if __name__ == "__main__":
    unittest.main()
