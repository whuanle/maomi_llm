"""Deterministic boundary checks for the trace auditor. No weights required."""

import copy
import json
import unittest

from replay import HERE, replay, verify_trace
from screen import combined, results


class CacheTests(unittest.TestCase):
    def test_full_three_sequences_then_one(self):
        for exact in (False, True):
            events, windows = replay([(512, 160)] * 3 + [(1, 1)], exact=exact)
            self.assertEqual(events, [(0, 0), (0, 1), (0, 2), (1, 0)])
            self.assertEqual(windows[0]["cache"], 2013)
            self.assertEqual(windows[0]["width3"], 159)
            self.assertEqual(windows[1]["cache"], 1)
            self.assertEqual(windows[1]["steps"], 0)

    def test_one_token_short_and_exact_fit(self):
        # With only a first output, no decoder inputs are appended.
        base = [(512, 1)] * 3
        for last, expected in ((318, 1), (319, 2)):
            events, windows = replay(base + [(last, 1)], exact=True)
            self.assertEqual(len(windows), expected)
            self.assertEqual(events[-1], (expected - 1, 0))

    def test_bad_lengths(self):
        for case in ((0, 1), (513, 1), (1, 0), (1, 161)):
            with self.assertRaises(ValueError):
                replay([case], exact=True)

    def test_paired_archive(self):
        folder = HERE / "results"
        stats, windows = results(folder)
        self.assertEqual([s["count"] for s in stats], [40] * 5)
        self.assertEqual([s["count"] for s in combined(folder, stats)], [80, 80])
        self.assertEqual(
            sum(w["steps"] for w in windows),
            sum(s["steps"] for s in stats if s["policy"] != "fifo"),
        )
        compact = json.loads((folder / "20261228.compact.json").read_bytes())
        compact["policy"] = "rolling"
        with self.assertRaisesRegex(ValueError, "admission trace"):
            verify_trace(compact)

    def test_trace_corruption(self):
        path = HERE / "results/20261227.rolling.json"
        data = json.loads(path.read_bytes())
        trace = verify_trace(data)
        self.assertEqual(len(trace), 3)
        for field in ("window", "neighbours", "admitted", "steps"):
            with self.subTest(field=field):
                changed = copy.deepcopy(data)
                row = changed["results"][trace[0]["last"]]
                if field == "steps":
                    changed["steps"] -= 1
                elif field == "admitted":
                    row["admitted"] = 0
                else:
                    row[field] += 1
                with self.assertRaises(ValueError):
                    verify_trace(changed)


if __name__ == "__main__":
    unittest.main()
