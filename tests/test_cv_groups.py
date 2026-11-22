"""The 5-fold cross-validation in notebook 04 must keep every duplicate_group inside one fold.

Run from the repository root with:  py -m pytest tests -q
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from modelling import OBSERVED_DIR, TARGET, cv_splitter, group_folds  # noqa: E402


def groups_in_more_than_one_fold(groups: np.ndarray, folds) -> set:
    fold_of = {}
    shared = set()
    for k, (_, held_out) in enumerate(folds):
        for g in np.unique(groups[held_out]):
            if g in fold_of and fold_of[g] != k:
                shared.add(g)
            fold_of[g] = k
    return shared


class GroupAwareFoldTests(unittest.TestCase):
    def test_settings_match_notebook_04(self):
        cv = cv_splitter()
        self.assertEqual((cv.n_splits, cv.shuffle, cv.random_state), (5, True, 42))

    def test_synthetic_duplicate_groups_stay_together(self):
        rng = np.random.default_rng(0)
        groups = np.repeat(np.arange(400), rng.integers(1, 4, size=400))
        frame = pd.DataFrame({"duplicate_group": groups, TARGET: rng.integers(0, 2, size=len(groups))})
        folds = group_folds(frame)
        self.assertEqual(len(folds), 5)
        self.assertEqual(groups_in_more_than_one_fold(groups, folds), set())
        held_out = np.concatenate([te for _, te in folds])
        self.assertEqual(sorted(held_out.tolist()), list(range(len(frame))))

    @unittest.skipUnless((OBSERVED_DIR / "training.csv").exists(), "training split not generated")
    def test_training_split_duplicate_groups_stay_together(self):
        """The exact folds used in notebook 04 (training split only; test is never read)."""
        frame = pd.read_csv(OBSERVED_DIR / "training.csv", usecols=["duplicate_group", TARGET])
        groups = frame["duplicate_group"].to_numpy()
        folds = group_folds(frame)
        self.assertEqual(groups_in_more_than_one_fold(groups, folds), set())
        for train_idx, held_out in folds:
            self.assertFalse(set(groups[train_idx]) & set(groups[held_out]))
        self.assertGreater(len(np.unique(groups)), len(frame) - 200)   # some real multi-row groups exist
        self.assertLess(len(np.unique(groups)), len(frame))


if __name__ == "__main__":
    unittest.main()
