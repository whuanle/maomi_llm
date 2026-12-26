"""Exercise checks beyond the file digests, using an archived single run."""

from copy import deepcopy
import json
import unittest

from verify import GOLD, HERE, SEEDS, select, validate, verify_report


class AblationTests(unittest.TestCase):
    def setUp(self):
        seed = SEEDS[0]
        self.report = json.loads((HERE / f"results/{seed}.rolling.json").read_bytes())
        self.cases = [json.loads(line) for line in select(seed)[0].splitlines()]
        self.gold = {
            r["id"]: r["output"] for r in json.loads(GOLD.read_bytes())["results"]
        }

    def test_mutations(self):
        verify_report(self.report, self.cases, self.gold, "rolling")
        for field in ("exact", "pool", "steps", "neighbours", "text", "token", "time"):
            with self.subTest(field=field):
                report = deepcopy(self.report)
                row = report["results"][1]
                if field in ("exact", "pool"):
                    report[field] = True
                elif field == "steps":
                    report["steps"] += 1
                elif field == "neighbours":
                    row[field] = 0
                elif field == "text":
                    row[field] += "?"
                elif field == "token":
                    row["ids"][-2] += 1
                else:
                    row["sent"] = row["admitted"] + 1
                with self.assertRaises(ValueError):
                    verify_report(report, self.cases, self.gold, "rolling")

    def test_archive(self):
        rows = validate(HERE / "results")
        merged = {r["policy"]: r for r in rows if r["seed"] == "all"}
        for policy, total in merged.items():
            runs = [r for r in rows if r["seed"] != "all" and r["policy"] == policy]
            self.assertEqual(len(runs), 2)
            self.assertAlmostEqual(
                total["rps"],
                sum(r["count"] for r in runs) / sum(r["seconds"] for r in runs),
            )
            self.assertAlmostEqual(total["cpuMs"], sum(r["cpuMs"] for r in runs) / 2)
        self.assertEqual(merged["rolling"]["steps"], merged["pool"]["steps"])
        self.assertEqual(merged["exact"]["steps"], merged["compact"]["steps"])


if __name__ == "__main__":
    unittest.main()
