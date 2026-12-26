"""No model needed. Check that the verifier rejects corrupted pilot data."""

import json
import unittest

from audit import GOLD, HERE, manifest, summarize, validate


class AuditTests(unittest.TestCase):
    def test_deliveries(self):
        fifo, rolling = validate(HERE / "pilot")
        self.assertEqual(fifo["refills"], 0)
        self.assertEqual(fifo["early"], 0)
        self.assertGreater(rolling["refills"], 0)
        self.assertGreater(rolling["early"], 0)

    def test_mutations(self):
        path = HERE / "pilot/20261223.rolling.json"
        cases = [json.loads(row) for row in manifest("dev", 3, 20261223).splitlines()]
        reference = json.loads(GOLD.read_bytes())
        gold = {r["id"]: r["output"] for r in reference["results"]}
        for change in (
            "token",
            "prompt",
            "arrival",
            "slot",
            "refill",
            "cache",
            "limit",
        ):
            with self.subTest(change=change):
                report = json.loads(path.read_bytes())
                row = report["results"][0]
                if change == "token":
                    row["ids"][-2] += 1
                elif change == "prompt":
                    row["ids"][0] += 1
                elif change == "arrival":
                    latest = next(
                        r for r in report["results"][1:] if r["client"] == row["client"]
                    )
                    latest["sent"] = row["received"] - 1
                elif change == "slot":
                    row["neighbours"] = 3
                elif change == "refill":
                    report["refills"] += 1
                elif change == "cache":
                    row["cache"] += 1
                elif change == "limit":
                    row["limit"] = True
                with self.assertRaises(ValueError):
                    summarize(report, cases, gold, "rolling", 8)


if __name__ == "__main__":
    unittest.main()
