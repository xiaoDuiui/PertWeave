from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from benchmark import EffectDataset  # noqa: E402
from innovation2_double_unseen_matched import response_ridge, select_context_alpha  # noqa: E402


class JointOODContractTests(unittest.TestCase):
    def test_repeated_source_ridge_equals_mean_with_scaled_penalty(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(12, 5))
        test = rng.normal(size=(4, 5))
        y = rng.normal(size=(3, 12, 7))
        repeated = response_ridge(np.tile(x, (3, 1)), y.reshape(-1, 7), test, 10.0)
        collapsed = response_ridge(x, y.mean(axis=0), test, 10.0 / 3.0)
        np.testing.assert_allclose(repeated, collapsed, atol=1e-10, rtol=1e-10)

    def test_context_alpha_selection_does_not_read_outer_target_response(self):
        rng = np.random.default_rng(7)
        contexts = ["A", "B", "C", "TARGET"]
        perturbations = [f"P{i}" for i in range(8)]
        tensor = rng.normal(size=(4, 8, 6))
        effects = tensor.reshape(-1, 6)
        dataset = EffectDataset(
            effects=effects,
            contexts=np.repeat(contexts, len(perturbations)),
            perturbations=np.tile(perturbations, len(contexts)),
            genes=np.asarray([f"G{i}" for i in range(6)]),
            controls=rng.normal(size=(4, 6)),
            control_contexts=np.asarray(contexts),
        )
        first, scores_first = select_context_alpha(
            dataset, contexts, tensor, [0, 1, 2], np.arange(6), [0.001, 1.0, 100.0]
        )
        modified = tensor.copy()
        modified[3] = 1e6
        second, scores_second = select_context_alpha(
            dataset, contexts, modified, [0, 1, 2], np.arange(6), [0.001, 1.0, 100.0]
        )
        self.assertEqual(first, second)
        self.assertEqual(scores_first, scores_second)


if __name__ == "__main__":
    unittest.main()
