"""Recompute round 12 comparisons and check the archived .NET 11 regression results."""
import json
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
SUITES = {
    "kernels": ("packed", "kernels", 3),
    "documents": ("packed", "documents", 8),
    "models": ("packed", "models", 49),
    "long": ("packed", "long", 4),
    "fma": ("fma", "documents", 8),
    "nofma": ("parallel", "smoke", 27),
    "fallback": ("auto", "kernels", 1),
    "batch-gguf": ("packed", "batch-gguf", 14),
    "batch-packed": ("packed", "batch", 14),
}


def regression(folder, r10, tokens):
    with ZipFile(folder / "regression.zip") as z:
        files = {f"jev-{key}.json" for key in SUITES} | {
            "consumer-final.log", "web-real.log", "assemblies.json", "package-check.log"}
        if sorted(z.namelist()) != sorted(files) or z.testzip():
            raise ValueError("Incorrect regression archive")
        hashes = json.loads(z.read("assemblies.json"))
        for label, expected in SUITES.items():
            record = json.loads(z.read(f"jev-{label}.json"))
            if ((record["RequestedMode"], record["Suite"], record["Passed"]) != expected or record["Failed"]
                    or len(record["Results"]) != expected[2] or not all(x["Passed"] for x in record["Results"])
                    or record["PackageHash"] != "dll:" + hashes["new"]):
                raise ValueError(label)
        consumer = z.read("consumer-final.log").decode().splitlines()
        web = z.read("web-real.log").decode().splitlines()
        checks = [json.loads(line) for line in z.read("package-check.log").splitlines()]
        ref = r10.reference()
        if len(checks) != 8 or hashes["new"] != hashes["lib"]["11"]:
            raise ValueError("Missing package checks or unexpected assembly")
        for model in r10.REFERENCE:
            row, = [x for x in ref[model, "doc", 0] if int(x["tokens"]) == tokens]
            digest = row[r10.REFERENCE[model][0]]
            for version in range(8, 12):
                check, = [x for x in checks if x["version"] == version and x["model"] == model]
                if (check["new"] != hashes["lib"][str(version)] or check["base"] != hashes["oldLib"][str(version)]
                        or (check["output"] == digest) != (check["maxAbsVs11"] == 0)
                        or not 0 <= check["maxAbsVs11"] < 0.00001 or (version == 11 and check["output"] != digest)):
                    raise ValueError(f"{model} package comparison .NET {version}")
                if not any(x.startswith(f"PASS {version}.") and f" {model} fp32=True rows=4" in x for x in consumer):
                    raise ValueError(f"{model} .NET {version}")
            for packed in (True, False):
                if not any(x.startswith(f"PASS {model} packed={packed} ") for x in web):
                    raise ValueError(f"Web {model} packed={packed}")
        print(f"PASS {sum(item[2] for item in SUITES.values())} JevEmbed tests, package consumers and Web")
        return hashes


if __name__ == "__main__":
    import screen
    import longdocs
    import micro
    import repeat
    import results

    screen.verify()
    results.verify(HERE, False)
    repeat.verify(HERE)
    longdocs.verify(HERE / "longdocs")
    micro.verify(HERE)
    regression(HERE, results.r10, 645)
