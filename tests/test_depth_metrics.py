"""Depth evaluation regressions; no CUDA renderer or dataset dependency."""

import importlib.util
from pathlib import Path
import unittest

import torch

path = Path(__file__).resolve().parents[1] / "src/evaluation/depth_metrics.py"
spec = importlib.util.spec_from_file_location("depth_metrics_test", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
statistics = module.sparse_depth_statistics


class DepthMetricsTests(unittest.TestCase):
    def evaluate(self, raw, target):
        return statistics(raw, target, torch.ones(raw.shape[:2]), torch.full(raw.shape[:2], 80.0))

    def test_absrel_rmse_and_sums(self):
        # Predicted depths 10m/20m against 5m/40m => AbsRel=.75, RMSE=sqrt(212.5).
        raw = torch.tensor([[[[[0.1], [0.05]]]]], requires_grad=True)
        target = torch.tensor([[[[5.0, 40.0]]]])
        stats = self.evaluate(raw, target)
        self.assertEqual(stats["valid_points"], 2)
        self.assertAlmostEqual(stats["absrel"], 0.75, places=6)
        self.assertAlmostEqual(stats["rmse_m"], 212.5 ** 0.5, places=6)
        self.assertAlmostEqual(stats["squared_error_sum_m2"], 425.0, places=5)
        self.assertIsNone(raw.grad)

    def test_clamp_and_invalid_ground_truth(self):
        raw = torch.tensor([[[[[-0.2], [1.4], [float("nan")], [0.1], [0.1], [0.1]]]]])
        target = torch.tensor([[[[80.0, 1.0, 0.0, float("nan"), 0.5, 90.0]]]])
        stats = self.evaluate(raw, target)
        self.assertEqual(stats["valid_points"], 2)
        self.assertEqual(stats["absrel"], 0.0)
        self.assertEqual(stats["rmse_m"], 0.0)

    def test_empty_map_is_not_reported_as_perfect_depth(self):
        raw = torch.ones(1, 2, 2, 2, 1)
        stats = self.evaluate(raw, torch.zeros(1, 2, 2, 2))
        self.assertEqual(stats["valid_points"], 0)
        self.assertIsNone(stats["absrel"])
        self.assertIsNone(stats["rmse_m"])

    def test_nonfinite_valid_prediction_fails_instead_of_silently_dropping_point(self):
        for value in [float("nan"), float("inf"), -float("inf")]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.evaluate(torch.full((1, 1, 1, 1, 1), value), torch.ones(1, 1, 1, 1))

    def test_bounds_are_applied_per_batch_and_view(self):
        raw = torch.zeros(2, 2, 1, 1, 1)
        far = torch.tensor([[10.0, 20.0], [40.0, 80.0]])
        stats = statistics(raw, far[..., None, None], torch.ones(2, 2), far)
        self.assertEqual(stats["valid_points"], 4)
        self.assertAlmostEqual(stats["absrel"], 0.0, places=6)

    def test_shape_bounds_and_multi_depth_errors(self):
        with self.assertRaises(ValueError):
            self.evaluate(torch.ones(1, 1, 1, 1, 2), torch.ones(1, 1, 1, 1))
        with self.assertRaises(ValueError):
            self.evaluate(torch.ones(1, 1, 1, 1, 1), torch.ones(1, 1, 2, 1))
        with self.assertRaises(ValueError):
            statistics(torch.ones(1, 1, 1, 1, 1), torch.ones(1, 1, 1, 1),
                       torch.zeros(1, 1), torch.ones(1, 1))


if __name__ == "__main__":
    unittest.main()
