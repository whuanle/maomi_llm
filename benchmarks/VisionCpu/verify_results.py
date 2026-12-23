"""Cross-check the archived HTTP, SDK, image, video and full-set runs."""
from collections import Counter
import csv
import json
from pathlib import Path

root = Path("artifacts")
csv.field_size_limit(16 << 20)


def check(condition, context):
    if not condition:
        raise ValueError(context)


def boxes(path, count):
    output = {}
    with (path / "boxes.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            name = item["File"]
            check(name not in output, (path, name))
            output[name] = item["Boxes"]
    check(len(output) == count, (path, len(output)))
    return output


def check_adapter(suite):
    total = 0
    for turn in range(3):
        reference = None
        for workers in [1, 4]:
            suffix = f"-c4-w{workers}-r{turn}"
            original = boxes(root / suite / ("managed" + suffix), 500)
            pooled = boxes(root / suite / ("adapter" + suffix), 500)
            check(original == pooled, (suite, suffix, "adapter"))
            if reference is not None:
                check(reference == pooled, (suite, suffix, "concurrency"))
            reference = original
            total += len(original)
    return total


def check_http(suite, expected_cells, reference, *, videos=0):
    counts = Counter()
    files = sorted((root / suite).glob("s*-r*/c*.json"))
    check(len(files) == expected_cells, (suite, len(files)))
    for path in files:
        cell = json.loads(path.read_bytes())
        with path.with_suffix(".csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        n = cell["images"]
        check(len(rows) == n + videos, path)
        status = Counter(row["status"] for row in rows[:n])
        check(status == cell["status"] and status["200"] == cell["success"], path)
        check(set(status) <= {"200", "429"}, (path, status))
        check(len({row["name"] for row in rows[:n]}) == n, path)
        counts.update(status)
        for row in rows[:n]:
            if row["status"] != "200" or cell["slots"] == 0:
                continue
            actual = json.loads(row["body"])["boxes"]
            expected = reference[row["name"]]
            check(actual == expected, (path, row["name"], actual[:1], expected[:1]))
            counts["verified"] += 1
        for video in rows[n:]:
            events = [json.loads(line) for line in video["body"].splitlines()]
            check(video["status"] == "200" and events[-1]["kind"] == "complete", path)
            check([event["sequenceNumber"] for event in events[:-1]] == list(range(1, 85)), path)
            stats = events[-1]["statistics"]
            check(stats["framesRead"] == stats["framesProcessed"] == len(events) - 1 == 84, path)
            check(stats["currentOwnedBytes"] == stats["currentOwnedFrames"] == stats["decodeFailures"] == 0, path)
            counts["videos"] += 1
    return dict(counts)


def check_scores():
    results = {}
    for name in ["baseline/full", "ort-full", "final-full", "accept-full", "win-check/adapter-c4-w4-r0"]:
        score = json.loads((root / name / "accuracy.json").read_bytes())
        check(score["images"] == 5000, name)
        results[name] = score["AP"]
    check(max(results.values()) - min(results.values()) < 0.00001, results)
    for name in ["diff-accept-full", "diff-win-check"]:
        drift = json.loads((root / name / "summary.json").read_bytes())["0.25"]
        check(drift["matched"] == 26841 and drift["min_iou"] > .9999, name)
        check(drift["unmatched_old"] == drift["unmatched_new"] == 0, name)
    return results


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_images():
    def fingerprints(name):
        rows = read_rows(root / "image" / name)
        fields = ("width", "height", "rgba_sha256", "nchw_sha256", "yolo_sha256")
        values = {row["sha256"]: tuple(row[key] for key in fields) for row in rows}
        check(len(values) == len(rows) == 3859, name)
        return values

    final = fingerprints("final.csv")
    check(fingerprints("base-verification.csv") == final, "Pixel or tensor mismatch")
    tested = sum(len(values[-1]) == 64 for values in final.values())
    check(tested == 3827, tested)
    return {"images": len(final), "yolo_inputs": tested}


def check_video():
    folder = Path(__file__).parents[1] / "VisionVideo" / "results"
    totals = {}
    for label, count in [("cameras", 975), ("sustained-cameras", 192),
                         ("cpu-sweep-cameras", 681), ("multi-soak-cameras", 12)]:
        records = read_rows(folder / (label + ".csv"))
        check(len(records) == count, (label, len(records)))
        for row in records:
            context = (row["suite"], row["run"], row["camera"])
            check(not row["error"], context)
            check(int(row["CurrentOwnedBytes"] or 0) == int(row["CurrentOwnedFrames"] or 0) == 0, context)
            if row["input_fps"]:
                check(int(row["sent_matches"]) == int(row["output"]), context)
        totals[label] = len(records)
    tests = read_rows(folder / "tests.csv")
    check(len(tests) == 32 and all(row["exit_code"] == "0" for row in tests), "Video tests")
    matched = read_rows(folder / "parity.csv")
    check(sum(int(row["boxes"]) for row in matched) == 2257, "Video box count")
    check(min(float(row["min_iou"]) for row in matched) > 0.995, "Video box IoU")
    return totals


if __name__ == "__main__":
    runs = {"http-verified": 54, "http-verified-mixed": 12, "http-overload": 6,
            "http-win": 72, "http-win-mixed": 12, "http-multi": 6, "http-pair": 6,
            "http-web-aot3": 1, "http-linux-aot": 1}
    report = {"adapter": {}, "http": {}}
    for platform, suite in [("win", "win-adapter"), ("amd", "amd-adapter")]:
        report["adapter"][platform] = check_adapter(suite)
        source = "windows-1000" if platform == "win" else "amd-final"
        for turn in range(3):
            batch = f"managed-c4-w1-r{turn}"
            raw = boxes(root / f"{platform}-release" / batch, 1000)
            check(raw == boxes(root / source / batch, 1000), (platform, batch))
        report[platform + "_release_matches"] = 3000
        expected = {name: [{key[0].lower() + key[1:]: value for key, value in box.items()}
                           for box in items] for name, items in raw.items()}
        for name, cells in runs.items():
            is_amd = name.startswith("http-verified") or name in {"http-overload", "http-linux-aot"}
            if is_amd == (platform == "amd"):
                video_count = 2 if name == "http-pair" else int(name.endswith(("mixed", "aot", "aot3")))
                report["http"][name] = check_http(name, cells, expected, videos=video_count)
    report["AP"] = check_scores()
    report["image"] = check_images()
    report["video"] = check_video()
    output = Path(__file__).parent / "results" / "verification.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(output)
