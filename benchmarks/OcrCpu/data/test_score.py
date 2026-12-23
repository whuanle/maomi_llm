import unittest

from score import compare, edits, iou, match, score, score_text


def box(x, text):
    return dict(x=x, y=0, width=10, height=10, text=text, score=0.8, confidence=0.7)


class AccuracyTests(unittest.TestCase):
    def test_unicode_and_spaces(self):
        self.assertEqual(edits("A ¥42.00", "a¥42.00"), (2, 1, 1, 0))
        self.assertEqual(edits("中文", "中英文"), (1, 0, 0, 1))
        self.assertEqual(edits("", "！"), (1, 0, 0, 1))
        self.assertEqual(edits("abc", ""), (3, 0, 3, 0))
        c = score_text("19.25 19.25 2020/08/22", "19.25 2020/08/22")
        self.assertEqual((c["amountHits"], c["amount"], c["dateHits"]), (1, 2, 1))

    def test_greedy_matching_ties_and_threshold(self):
        rect = (0, 0, 20, 20)
        half = (0, 0, 10, 20)
        self.assertEqual(iou(rect, half), 0.5)
        self.assertEqual(match([rect, rect], [half]), ({0: 0}, 0.5))
        self.assertEqual(match([rect, rect], [half, rect]), ({0: 1, 1: 0}, 1.5))
        self.assertEqual(match([rect], [(0, 0, 9, 20)]), ({}, 0))

    def test_missing_rows_and_failed_requests_count_as_misses(self):
        labels = {str(i): dict(text="ABC", source="sroie", group="w192") for i in range(3)}
        scored, _ = score(labels, {"0": dict(text="ABC"), "1": dict(error="timeout")}, "line")
        self.assertEqual(scored["failed"], 2)
        self.assertEqual(scored["primary"]["cer"], 2 / 3)
        self.assertEqual(scored["primary"]["exactRate"], 1 / 3)
        with self.assertRaises(ValueError):
            score(labels, {"unknown": dict(text="ABC")}, "line")

    def test_http_source_and_errors(self):
        labels = dict(
            r=dict(source="sroie", group="scans", sha256="abc", boxes=[dict(box=[0, 0, 10, 10], text="A")])
        )
        records = dict(
            r=dict(
                id="r",
                status=200,
                sha256="abc",
                boxes=1,
                output=[dict(box=box(0, "A"), text="A", confidence=0.9)],
            )
        )
        result, _ = score(labels, records, "page")
        self.assertEqual(result["primary"]["exactRate"], 1.0)
        records["r"]["status"] = 504
        result, _ = score(labels, records, "page")
        self.assertEqual(result["primary"]["missed"], 1)
        records["r"]["sha256"] = "def"
        with self.assertRaises(ValueError):
            score(labels, records, "page")

    def test_order_and_region_differences(self):
        old = dict(boxes=[box(0, "A"), box(20, "B")])
        new = dict(boxes=[box(20, "B"), box(0, "A")])
        new["boxes"][0]["confidence"] = 0.6
        changed = compare(old, new, "page")
        self.assertEqual((changed["reordered"], changed["textChanged"]), (1, 1))
        self.assertAlmostEqual(changed["confidenceDelta"], 0.1)
        self.assertEqual(changed["iouSum"], 2.0)
        fields = [dict(box=[0, 0, 10, 10], text="A"), dict(box=[20, 0, 30, 10], text="B")]
        labels = dict(
            receipt=dict(source="sroie", group="scans", boxes=fields),
            form=dict(source="xfund", group="forms", boxes=fields),
        )
        rows = dict(receipt=new, form=dict(boxes=[]))
        result, _ = score(labels, rows, "page")
        c = result["primary"]
        self.assertEqual((c["inversions"], c["samples"], c["cer"], c["f1"]), (1, 1, 0, 1))
        self.assertEqual(result["groups"]["source:xfund"]["missed"], 2)
        self.assertEqual(result["groups"]["source:xfund"]["cer"], 1)


if __name__ == "__main__":
    unittest.main()
