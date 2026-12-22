"""Recompute reference-engine tuning, held-out throughput and separate FP32 checks."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from run import decode

root = Path(__file__).resolve().parents[3] / "artifacts/ocr-cpu"
here = Path(__file__).resolve().parent


def records(folder):
    s = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (folder / "rows.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(rows) != s["count"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Wrong sample count {folder}")
    if s["success"] != len(rows) or any(r["error"] is not None for r in rows):
        raise ValueError(f"Failed samples {folder}")
    return s, rows


def write(name, rows):
    with (here / name).open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def tensor(folder, row, shape, index):
    path = row.get("path", f"output/{index:06d}.bin")
    values = np.fromfile(folder / path, dtype="<f4")
    digest = hashlib.sha256(values).hexdigest()
    if digest != row.get("output_sha256", digest) or not np.isfinite(values).all():
        raise ValueError(row["id"])
    if row.get("shape", shape) != shape:
        raise ValueError("Output shape mismatch")
    return values.reshape(shape), digest


def numerics(task):
    from pathlib import PureWindowsPath
    engines = ["ort", "ov", "paddle"] + (["base-net", "compact-net"] if task == "rec" else ["base"])
    dirs = [root / "numerics" / f"{task}-net-{engine}-w1t1b1-r0" for engine in engines]
    data = [records(d) for d in dirs]
    manifest = root / task / "manifest-r0.jsonl"
    manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    samples = [json.loads(line) for line in manifest.read_text(encoding="utf-8-sig").splitlines()]
    cases = [s for s in samples if s["split"] == "tune"]
    for d, (info, _) in zip(dirs, data, strict=True):
        command = json.loads((d / "command.json").read_text(encoding="utf-8"))
        if info["split"] != "tune" or info.get("reuse"):
            raise ValueError(f"Expected a separate output-validation run: {d}")
        if command["args"][0] == "dotnet":
            if command["env"]["OCR_DUMP"] != "1" or PureWindowsPath(command["args"][3]).name != manifest.name:
                raise ValueError(f"Expected C# dump of the paired tensor manifest: {d}")
        elif info["manifest_sha256"] != manifest_hash:
            raise ValueError(f"Manifest changed: {d}")
    if task == "rec":
        args = json.loads((dirs[0] / "command.json").read_text(encoding="utf-8"))["args"]
        dictionary = root.parents[1] / PureWindowsPath(args[args.index("--dictionary") + 1]).as_posix()
        if hashlib.sha256(dictionary.read_bytes()).hexdigest() != data[0][0]["dictionary_sha256"]:
            raise ValueError("Dictionary changed")
        chars = json.loads(dictionary.read_text(encoding="utf-8-sig"))
    result = []
    for index, (sample, *group) in enumerate(zip(cases, *(pair[1] for pair in data), strict=True)):
        digest = sample["sha256"].lower()
        if any(r["id"] != sample["id"] or r.get("input_sha256", digest) != digest for r in group):
            raise ValueError("Unpaired sample")
        shape = group[0]["shape"]
        tensors = [tensor(d, r, shape, index) for d, r in zip(dirs, group, strict=True)]
        pairs = [(0, j) for j in range(1, len(dirs))]
        if task == "rec":
            pairs.append((3, 4))  # Native optimized versus native baseline.
        for i, j in pairs:
            (x, hx), (y, hy) = tensors[i], tensors[j]
            delta = np.abs(x-y)
            pos = np.unravel_index(delta.argmax(), shape)
            row = dict(task=task, reference=engines[i], engine=engines[j], id=sample["id"], elements=x.size,
                       changed=int(np.count_nonzero(x != y)), max_abs=float(delta[pos]),
                       mean_abs=float(delta.mean(dtype=np.float64)), max_index="/".join(map(str, pos)),
                       reference_value=float(x[pos]), actual_value=float(y[pos]), above_threshold_changed="",
                       argmax_changed="", text_changed="", ids_changed="", confidence_delta="",
                       input_sha256=digest, reference_sha256=hx, output_sha256=hy)
            if task == "det":
                row["above_threshold_changed"] = int(np.count_nonzero((x > .2) != (y > .2)))
            else:
                a, b = decode(x[0], chars, np), decode(y[0], chars, np)
                row["argmax_changed"] = int(np.count_nonzero(x.argmax(-1) != y.argmax(-1)))
                row["text_changed"] = int(a["text"] != b["text"])
                row["ids_changed"] = int(a["ids"] != b["ids"])
                row["confidence_delta"] = abs(a["confidence"] - b["confidence"])
            result.append(row)
    return result


def rates():
    ids, rows = {}, []
    for group in ("tune-ref", "ref"):
        for file in sorted((root / group).glob("*-net-*/summary.json")):
            s, samples = records(file.parent)
            key = file.parent.name.split("-")[0], s["split"], s["round"]
            series = [(row["id"], row["input_sha256"]) for row in samples]
            if ids.setdefault(key, series) != series:
                raise ValueError(f"Input order mismatch {file}")
            if s["cpus"] != [2, 4, 6, 8] or not s["reuse"] or s["workers"] * s["threads"] != 4:
                raise ValueError(f"Budget mismatch {file}")
            rows.append(dict(task=key[0], run=file.parent.name, version=s["details"]["version"],
                            **{k: s[k] for k in ["split", "round", "engine", "workers", "threads", "batch",
                                                "success", "failed", "wall_ms", "throughput", "cpu_per_success_ms",
                                                "cores", "p50", "p95", "p99", "ready_rss", "peak_rss",
                                                "first_ms", "load_with_import_ms", "manifest_sha256"]}))
    return rows


if __name__ == "__main__":
    values = numerics("det") + numerics("rec")
    write("numerics.csv", values)
    write("reference-runs.csv", rates())
    for key in sorted(set((r["task"], r["reference"], r["engine"]) for r in values)):
        rows = [r for r in values if (r["task"], r["reference"], r["engine"]) == key]
        print(*key, len(rows), max(r["max_abs"] for r in rows),
              sum(r["above_threshold_changed"] or 0 for r in rows),
              sum(r["argmax_changed"] or 0 for r in rows), sum(r["text_changed"] or 0 for r in rows),
              max(r["confidence_delta"] or 0 for r in rows))
