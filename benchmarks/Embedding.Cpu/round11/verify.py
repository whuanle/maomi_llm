"""Verify both paired trials, screening outputs, regression reports and per-shape measurements."""
import json
from zipfile import ZipFile

import projections
import results
import screen

HERE = results.HERE


def check_kernels():
    with ZipFile(HERE / "candidates.zip") as archive:
        if archive.testzip() or set(archive.namelist()) != {"initial.patch", "narrow.patch", "assemblies.json"}:
            raise ValueError("Invalid candidate archive")
        hashes = json.loads(archive.read("assemblies.json"))
    if hashes["base"] != json.loads((HERE.parent / "round10/selected.json").read_bytes())["assembly"]:
        raise ValueError("Baseline differs from the selected round 10 package")
    with ZipFile(HERE / "kernels.zip") as z:
        for label, version, mode in (("base", "base", "packed"), ("new", "initial", "packed"),
                                     ("ka", "narrow", "packed"), ("auto", "base", "auto"),
                                     ("parallel", "base", "parallel")):
            report = json.loads(z.read(f"test-{label}.json"))
            expected = {"folded-projection"}
            if mode == "packed":
                expected.update(["packed-gqa", "wide-projection"])
            if (report["Suite"] != "kernels" or report["RequestedMode"] != mode
                    or report["PackageHash"] != "dll:" + hashes[version]
                    or report["Failed"] or report["Passed"] != len(expected)
                    or len(report["Results"]) != len(expected)
                    or {x["Name"] for x in report["Results"] if x["Passed"]} != expected):
                raise ValueError(f"{label} regression mismatch")
    print("PASS kernel checks for both candidates and the retained baseline")


if __name__ == "__main__":
    screen.verify(False)
    for folder in (HERE / "initial", HERE):
        print("initial" if folder != HERE else "narrow")
        results.verify(folder, False)
        projections.check(folder, False)
    check_kernels()
