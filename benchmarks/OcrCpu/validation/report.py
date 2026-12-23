"""Audit the validation run by reading command exit codes, matrix and per-model records."""

import argparse
from collections import Counter
import csv
import json

from assets import ART
from validate import FAMILIES, PACKAGES, TFMS, digest


def audit(run):
    def load(name):
        return json.loads((run / name).read_bytes())

    commands = [json.loads(row) for row in (run / "commands.jsonl").read_bytes().splitlines()]
    latest = {record["label"]: record for record in commands}
    matrix = load("build.json")
    expected = {
        (package, config, tfm) for package in PACKAGES for config in ("Debug", "Release") for tfm in TFMS
    }
    actual = {(r["package"], r["configuration"], r["tfm"]) for r in matrix}
    if actual != expected or len(actual) != len(matrix):
        raise ValueError("Build coverage mismatch")
    for row in matrix:
        package, config, tfm = row["package"], row["configuration"].lower(), row["tfm"]
        dll = run / "lib/bin" / package / f"{config}_{tfm}" / f"{package}.dll"
        if row["sha256"] != digest(dll):
            raise ValueError(f"Changed build artifact {dll}")
    packed = load("packages.json")
    if {row["package"] for row in packed} != set(PACKAGES):
        raise ValueError("Pack coverage mismatch")
    if {digest(path) for path in (run / "feed").glob("*.nupkg")} != {row["sha256"] for row in packed}:
        raise ValueError("Changed NuGet assets")

    tests = {
        "Runtime.Tests": 1,
        "RealModel.Tests": 3,
        "Ocr.PublicConsumer": 1,
        "Ocr.QuickStart.Tests": 2,
        "Ocr.PpOcrV4.Fp32.Consumer": 1,
        "Indra.Tests": 1,
        **({"Pleias.Tests": 1} if "Pleias" in FAMILIES else {}),
        "Ocr.Web.Tests": 1,
    }
    required = {"info", "build-Debug", "build-Release", "publish-aot"}
    required.update("pack-" + package for package in PACKAGES)
    required.update("consumer-" + package for package in FAMILIES)
    required.update("build-" + target for target in tests)
    required.update(f"test-{target}-{i}" for target, count in tests.items() for i in range(count))

    cases = []
    models = json.loads((ART / "models.json").read_bytes())["models"]
    for name in models.values():
        if name["package"] == "Pleias" and "Pleias" not in FAMILIES:
            continue
        if name["package"] and name["package"] not in FAMILIES:
            raise ValueError(f"Unexpected model package: {name['package']}")
    models["v4-fp32"] = models["v4"]
    for family in FAMILIES:
        names = [name for name, data in models.items() if data["package"] == family]
        for target in TFMS:
            active = names if target == "net11.0" or family == "PpOcrV4" else names[:1]
            cases.extend((family, target, "default", name) for name in active)
    for name in ["v3-zh", "v4", "v4-fp32", "v5", "pp-ocrv6-tiny-rec-gguf-f32"]:
        cases.extend((models[name]["package"], "net11.0", isa, name) for isa in ["noavx2", "nofma", "scalar"])
    cases.extend(("PpOcrV4", "net11.0", "aot", name) for name in ["v4", "v4-fp32"])
    required.update(f"{mode}-{tfm}-{name}" for _, tfm, mode, name in cases)
    failed = [name for name in required if name not in latest or latest[name]["returncode"] != 0]
    if failed:
        raise ValueError(f"Missing or failed commands: {sorted(failed)}")

    rows = []
    for family, tfm, mode, name in cases:
        rec = load(f"{mode}-{tfm}-{name}.json")
        if (
            rec["mode"] != mode
            or rec["name"] != name
            or rec["version"].split(".")[0] != tfm[3:].split(".")[0]
        ):
            raise ValueError(f"Unexpected runtime or model identity: {tfm} {mode} {name}")
        if (
            not rec.get("sameText", True)
            or not rec.get("sameIdsAsLoad", True)
            or rec.get("maxAbsVsLoad", 0) > 1e-4
        ):
            raise ValueError(f"Output mismatch: {tfm} {mode} {name}")
        rows.append(
            dict(
                family=family,
                tfm=tfm,
                **{k: v for k, v in rec.items() if k not in ("ids", "probabilities", "text")},
            )
        )
    with (run / "consumers.csv").open("w", encoding="utf8", newline="") as stream:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    report = dict(
        built=len(matrix),
        packed=len(packed),
        consumerChecks=len(cases),
        consumerModes=Counter(row["mode"] for row in rows),
        loads=sum(row["repeats"] for row in rows),
        v4MaxAbsLoadVsFp32=max(row.get("maxAbsVsLoad", 0) for row in rows),
        tests={
            label: (run / (label + ".log"))
            .read_text(encoding="utf8", errors="replace")
            .strip()
            .splitlines()[-1]
            for label in sorted(required)
            if label.startswith("test-")
        },
        failedAttempts=[row["label"] for row in commands if row["returncode"] != 0],
        finalCommands=len(required),
    )
    (run / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="check1")
    options = parser.parse_args()
    if not options.name.isalnum():
        parser.error("Use an alphanumeric name")
    audit(ART / options.name)
