"""Lightweight unit tests. No inference or dataset access."""
import unittest

import cv2
import numpy as np
from probe import choose, decode, metrics, partition, tune, variants, GROUPS

cv2.setNumThreads(1)


class OrientationTests(unittest.TestCase):
    def test_tall_candidates(self):
        image = np.zeros((60, 20, 3), dtype=np.uint8)
        image[:20] = [1, 2, 3]
        image[20:40] = [4, 5, 6]
        image[40:] = [7, 8, 9]
        options = dict(variants(image))
        np.testing.assert_array_equal(options["ccw"], np.rot90(image))
        np.testing.assert_array_equal(options["cw"], np.rot90(image, -1))
        np.testing.assert_array_equal(options["stack"], np.concatenate(np.split(image, 3), axis=1))

    def test_skew(self):
        tilted = np.zeros((80, 160, 3), dtype=np.uint8)
        cv2.line(tilted, (12, 15), (146, 65), (255, 255, 255), 9)
        result = dict(variants(tilted))
        self.assertEqual(set(result), {"deskew"})
        y, x = np.nonzero(result["deskew"][:, :, 0] > 100)
        self.assertGreater(np.ptp(x), 8 * np.ptp(y))

    def test_small_and_uniform(self):
        self.assertFalse(dict(variants(np.zeros((16, 3, 3), dtype=np.uint8))))
        self.assertFalse(dict(variants(np.zeros((16, 70, 3), dtype=np.uint8))))

    def test_low_confidence_route(self):
        policy = (.7, .55, .02)
        alt = {"ccw": ("AB", .91), "cw": ("z", .99), "stack": ("abc", .99)}
        self.assertEqual(choose(("AB", .7), alt, GROUPS["rotate"], policy), ("original", 0))
        self.assertEqual(choose(("", 0.), alt, GROUPS["rotate"], policy), ("ccw", 2))
        self.assertEqual(choose(("ABCD", .4), alt, GROUPS["rotate"], policy), ("original", 2))
        self.assertEqual(decode({"text": "", "confidence": None}), ("", 0.))

    def test_tie_and_gain(self):
        policy = (.7, .55, .02)
        alt = {"ccw": ("AB", .61), "cw": ("BA", .61)}
        self.assertEqual(choose(("AB", .6), alt, GROUPS["rotate"], policy), ("original", 2))
        self.assertEqual(choose(("AB", .45), alt, GROUPS["rotate"], policy), ("ccw", 2))

    def test_no_improvement_disables_route(self):
        dev = [("u", ("AB", .3), {"ccw": ("BA", .95)},
                {"original": (2, 0, True, False), "ccw": (2, 2, False, False)})]
        policy, trials = tune(dev, GROUPS["rotate"])
        self.assertEqual(len(trials), 27)
        self.assertEqual(policy[0], 0)
        self.assertEqual(metrics(dev, GROUPS["rotate"], policy)["extra_calls"], 0)

    def test_split_key(self):
        a = [partition("rctw", f"page-{i}") for i in range(60)]
        b = [partition("rctw", f"page-{i}") for i in range(60)]
        self.assertEqual(a, b)
        self.assertEqual(set(a), {"dev", "holdout"})


if __name__ == "__main__":
    unittest.main()
