"""Offline checks for pairing, future agreement and short-horizon learning."""
import unittest

import numpy as np

import futures as f


class FuturesTest(unittest.TestCase):
    def test_agreement_requires_three_wins_and_positive_mean(self):
        scores = np.array([[100, 200, 101, 120, 0, 200],
                           [100, 200, 101, 120, 0, 200],
                           [100, 100, 101, 120, 0, 200],
                           [100, 100, 0, 110, 100, 0],
                           [100, 100, 0, 100, 100, 0]])
        avg, stable, support = f.targets(scores, 0)
        np.testing.assert_array_equal(support, [0, 2, 2, 4, 3, 3])
        np.testing.assert_array_equal(stable, [100, 100, 100, 114, 40, 120])
        self.assertEqual(avg[1], 140)

    def test_recovery_windows_respect_game_end_and_missing_cues(self):
        counts = f.empty_counts()
        f.observe(counts, [[-.2, 50, 2], [None, 45, 0], [.15, 60, 1],
                           [.2, 60, 3], [.9, 50, 2]], horizon=2)
        self.assertEqual(counts["left"][2], [1, 1])
        self.assertEqual(counts["center"][1], [0, 1])
        self.assertEqual(counts["right"][3], [0, 0])
        self.assertEqual(sum(n for sides in counts.values() for _, n in sides), 2)

    def test_recovery_table_follows_data_even_when_moves_are_reversed(self):
        counts = {side: [[0, 5] for _ in range(6)] for side in f.SIDES}
        expected = {"left": 5, "center": 0, "right": 1}
        for side, action in expected.items():
            counts[side][action] = [5, 6]
        table, _ = f.skill(counts)
        self.assertEqual(table, expected)
        counts["left"][0] = [0, 0]
        with self.assertRaises(ValueError):
            f.skill(counts)


if __name__ == "__main__":
    unittest.main()
