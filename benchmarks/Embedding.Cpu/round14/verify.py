"""Verify the checked-in, text-free JevEmbed round 14 reports with the standard library."""
import json
from zipfile import ZipFile

# Load the local quality module before measure adds the parent benchmark path.
import quality
import measure
import extra
from measure import HERE, DLL, r10
from round12.verify import SUITES as PREVIOUS

SUITES = {
    **PREVIOUS,
    "kernels": ("packed", "kernels", 6),
    "models": ("packed", "models", 52),
    "batch-int8": ("packed", "batch-int8", 16),
    "batch-int8-gguf": ("packed", "batch-int8-gguf", 16),
    "reject": ("fma", "batch-int8", 2),
}


def regression():
    with ZipFile(HERE / "records.zip") as z:
        first = next(measure.schedule())[-1]
        dll = json.loads(z.read(first + ".json"))["sha256"][DLL]
        outputs = {(x["model"], x["key"]): x for x in r10.rows(z.read("vectors.csv"))
                   if x["mode"] == "doc" and x["run"] == "0"}
        with ZipFile(HERE / "retrieval/quality.zip") as q:
            docs = json.loads(q.read("labels.json"))["docs"]
            for model in r10.REFERENCE:
                info = json.loads(q.read(model + ".json"))
                for version in ("base", "new"):
                    if info["launch"][version] != json.loads(z.read(f"{version}/{model}-doc-b1-r0.json")):
                        raise ValueError("Retrieval run mismatch")
                for i, key in enumerate(docs):
                    row = outputs[model, key]
                    if (float(row["maxAbs"]) != info["doc"]["maxAbs"][i]
                            or (row["newSha256"] == row["baseSha256"]) != info["doc"]["byteExact"][i]):
                        raise ValueError("Retrieval document mismatch")
                if not all(info["query"]["byteExact"]):
                    raise ValueError("Retrieval query drift")
    if json.loads((HERE / "extra.json").read_bytes())["assembly"] != dll:
        raise ValueError("Long document assembly mismatch")
    with ZipFile(HERE.parent / "round13/regression.zip") as previous:
        baseline = [json.loads(x) for x in previous.read("package-check.log").splitlines()]
    with ZipFile(HERE / "regression.zip") as z:
        expected_files = {f"jev-{key}.json" for key in SUITES} | {
            "consumer-final.log", "web-real.log", "assemblies.json", "int-final.log", "novnni.log"}
        if sorted(z.namelist()) != sorted(expected_files) or z.testzip():
            raise ValueError("Invalid regression archive")
        hashes = json.loads(z.read("assemblies.json"))
        if (hashes["lib"]["11"] != dll or set(hashes["lib"]) != {"8", "9", "10", "11"}
                or not all(measure.valid_digest(x) for x in [*hashes["lib"].values(), hashes["libPackage"]])):
            raise ValueError("Unexpected package contents")
        for name, expected in SUITES.items():
            report = json.loads(z.read(f"jev-{name}.json"))
            if ((report["RequestedMode"], report["Suite"], report["Passed"]) != expected or report["Failed"]
                    or report["PackageHash"] != "dll:" + dll or len(report["Results"]) != expected[2]
                    or not all(x["Passed"] for x in report["Results"])):
                raise ValueError(name)
        web = z.read("web-real.log").decode().splitlines()
        default = z.read("consumer-final.log").decode().splitlines()
        checks = [line.split() for line in z.read("int-final.log").decode().splitlines()]
        disabled = [line.split() for line in z.read("novnni.log").decode().splitlines()]
        for model in r10.REFERENCE:
            for packed in (True, False):
                if not any(x.startswith(f"PASS {model} packed={packed} ") for x in web):
                    raise ValueError(f"Web {model} packed={packed}")
            row, = [x for x in r10.reference()[model, "doc", 0] if x["tokens"] == "262"]
            for v in range(8, 12):
                if not any(x.startswith(f"PASS {v}.") and f" {model} fp32=True rows=4" in x for x in default):
                    raise ValueError(f"Package {model} .NET {v}")
                old, = [x["output"] for x in baseline if x["version"] == v and x["model"] == model]
                test, = [x for x in checks if x[1:3] == [str(v), model]]
                rejected = ["REJECT", str(v), model, "UnsupportedInstructionSet", old]
                if v < 10:
                    if test != rejected:
                        raise ValueError(test)
                elif (test[0] != "PASS" or test[4] != old or not .995 <= float(test[3]) < 1
                      or not measure.valid_digest(test[5]) or test[4] == test[5]):
                    raise ValueError(test)
                if v == 11 and (test[5] != outputs[model, row["key"]]["newSha256"] or rejected not in disabled):
                    raise ValueError(f"Unexpected .NET 11 package output for {model}")
    print(f"PASS {sum(x[2] for x in SUITES.values())} JevEmbed checks, Web and package consumers")


if __name__ == "__main__":
    measure.verify(HERE)
    quality.verify(HERE / "retrieval")
    rows = r10.rows((HERE / "retrieval/summary.csv").read_bytes())
    if any(x["retrievalPass"] != "True" or int(x["top1Changes"]) != 0 for x in rows):
        raise ValueError("Retrieval drift")
    extra.verify(HERE)
    regression()
