"""Offline checks for the alternative histories experiment."""
from copy import deepcopy
import unittest

import numpy as np

import histories as h


def example(scores):
    state = {"bits": [0, 627], "action": 0}
    return {"states": [state], "steps": 1, "choices": {"random": 0, "learned": 0},
            "branches": [dict(state, at=0, outcomes=[{"score": x} for x in scores])]}


class TrainingTest(unittest.TestCase):
    def test_estimates_spread_and_relative_scores(self):
        game = example([100, 0, 0, 0, 0, 0])
        shifted = example([150, 50, 50, 50, 50, 50])
        self.assertEqual(h.fit([game]), h.fit([shifted]))
        selector = h.fit([game])
        self.assertGreater(selector["weights"][0][0], 0)
        model = h.fit([game], "random")
        np.testing.assert_allclose(model["weights"], h.fit([shifted], "random")["weights"])
        self.assertEqual(np.argmax(model["weights"][0]), 0)
        self.assertEqual(model["threshold"], 0.0)

    def test_selector_has_no_access_to_story_or_future_outcomes_at_inference(self):
        game = example([0, 1, 2, 3, 4, 5])
        selector = h.fit([game])
        review = deepcopy(game)
        review.update(steps=2, states=game["states"] + [{"bits": [1], "action": 1}])
        review["branches"][0].update(story=[0, 0, 4], outcomes=[{"score": 500}] * 6)
        h.check_review([review], selector)
        review["choices"]["learned"] = 1
        with self.assertRaises(ValueError):
            h.check_review([review], selector)

    def test_reject_unexplained_score_change(self):
        row = dict(score=400, hit=False, steps=125, places=10, pickups=1, bonus=0, assisted=0)
        g = dict(seed=1, episode=0, spawn=1, base=row,
                 variants={k: dict(row, change=None) for k in h.SELECTORS})
        self.assertEqual(len(list(h.tests([g]))), 4)
        g["variants"]["story"]["score"] += 1
        with self.assertRaises(ValueError):
            list(h.tests([g]))


if __name__ == "__main__":
    unittest.main()
