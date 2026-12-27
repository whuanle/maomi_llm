"""Measure the Tiny FP32 probability map. Validate full dumps outside the timer."""
import json
import os
from pathlib import Path
import subprocess
import sys

from linux import ROOT

sys.path.insert(0, str(ROOT / "env"))
import numpy as np


def measure(label, turn, engine):
    dump = label == "check"
    dest = Path("detected") / label / f"{engine}-{turn}"
    if (dest / "done").is_file():
        return
    dest.mkdir(parents=True, exist_ok=True)
    manifest = f"det/det-{turn}.jsonl"
    env = dict(os.environ, DOTNET_TieredCompilation=str(int(label == "default")),
               DOTNET_ReadyToRun=str(int(label == "default")), OCR_MIN_WORKERS="1", OCR_DET_PERMITS="4",
               OCR_DUMP=str(int(dump)))
    if engine == "ort":
        cmd = [sys.executable, "-B", "det/ort.py", "--engine", "ort", "--out", dest,
               "--manifest", manifest, "--model", "det/det.onnx", "--workers", "4", "--threads", "1",
               "--cpus", "0,2,4,6", "--round", str(turn), "--split", "test", "--dump" if dump else "--reuse"]
    else:
        exe = Path(engine) / "ocr/Runner"
        exe.chmod(0o700)
        cmd = [exe, "det-net", manifest, "test", dest, "unused", "det/det.onnx", "4", "True", "v4"]
    with (dest / "run.log").open("w") as log:
        subprocess.run(cmd, check=True, stdout=log, env=env)
    s = json.loads((dest / "summary.json").read_bytes())
    rows = [json.loads(row) for row in (dest / "rows.jsonl").read_bytes().splitlines()]
    expected = [json.loads(row) for row in Path(manifest).read_bytes().splitlines()]
    if (s["success"] != 100 or s.get("remaining", 0) or any(r["error"] for r in rows)
            or [r["id"] for r in rows] != [r["id"] for r in expected if r["split"] == "test"]):
        raise ValueError(dest)
    print(label, turn, engine, s.get("rate", s.get("throughput")), flush=True)
    (dest / "done").touch()


for turn in range(3):
    for label, engines in [("jit", ["base", "ort", "candidate"]), ("default", ["candidate", "base"])]:
        offset = turn % len(engines)
        for engine in engines[offset:] + engines[:offset]:
            measure(label, turn, engine)
for engine in ["base", "candidate", "ort"]:
    measure("check", 3, engine)
for engine in ["candidate", "ort"]:
    errors = []
    for page in range(100):
        def values(version):
            data = np.fromfile(f"detected/check/{version}-3/output/{page:06d}.bin", "<f4")
            if data.size != 640*640 or not np.isfinite(data).all():
                raise ValueError((version, page))
            return data
        a, b = values("base"), values(engine)
        errors.append(dict(page=page, max_abs=float(np.abs(a-b).max()),
                           bit_differences=int((a.view("u4") != b.view("u4")).sum()),
                           threshold_changes=int(((a >= .2) != (b >= .2)).sum())))
    Path(f"detected/{engine}.json").write_text(json.dumps(errors))
    print(engine, max(r["max_abs"] for r in errors), sum(r["bit_differences"] for r in errors),
          sum(r["threshold_changes"] for r in errors))
