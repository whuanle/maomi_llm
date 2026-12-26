"""Compare the selected document with a single session in four package consumers."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "round11"))
from results import r10

DLL = "Maomi.LLM.Runtime.Embedding.JevEmbed.dll"


def check(source, models, baseline, medium=False):
    ref = r10.reference()
    if medium:
        with ZipFile(HERE / "regression.zip") as z:
            expected = json.loads(z.read("assemblies.json"))["libPackage"]
    else:
        expected = json.loads((HERE.parent / "round10/selected.json").read_bytes())["package"]
    if sha256(baseline.read_bytes()).hexdigest() != expected:
        raise ValueError("Unexpected baseline package")
    with TemporaryDirectory() as folder, ZipFile(baseline) as package:
        work = Path(folder)
        for model in r10.REFERENCE:
            row, = [x for x in ref[model, "doc", 0] if x["tokens"] == ("262" if medium else "645")]
            lines = (source / f"{model}-doc-0.tsv").read_text(encoding="utf8").splitlines()
            selected, = [line for line in lines if line.startswith(row["key"] + "\t")]
            text = work / "sample.tsv"
            text.write_text("\n".join(lines[:2] + [selected]) + "\n", encoding="utf8")
            for ver in (11, 10, 9, 8):
                app = HERE / f"package/bin/Release/net{ver}.0"
                trial = work / f"app-{model}-{ver}"
                shutil.copytree(app, trial)
                old = package.read(f"lib/net{ver}.0/{DLL}")
                new = (app / DLL).read_bytes()
                outputs = []
                for dll in (old, new):
                    (trial / DLL).write_bytes(dll)
                    subprocess.run(["dotnet", trial / "Package.dll", model, models / model / "model.safetensors",
                                    text, "1", "1", work / "sample", "55"], check=True, stdout=subprocess.PIPE,
                                   env=dict(os.environ, DOTNET_TieredCompilation="0", DOTNET_PROCESSOR_COUNT="4"))
                    actual, = r10.rows((work / "sample.csv").read_bytes())
                    if (actual["key"] != row["key"] or actual["tokens"] != row["tokens"]
                            or actual["truncated"] != "False" or actual["dim"] != row["dim"]):
                        raise ValueError(f"{model} .NET {ver} request drift")
                    outputs.append((work / "sample.bin").read_bytes())
                if outputs[0] != outputs[1]:
                    raise ValueError(f"{model} .NET {ver} output changed between packages")
                digest = sha256(outputs[0]).hexdigest()
                values = struct.unpack(f"<{row['dim']}f", outputs[0])
                if not all(map(math.isfinite, values)):
                    raise ValueError("Non-finite output")
                if ver == 11:
                    reference = values
                    if digest != row[r10.REFERENCE[model][0]]:
                        raise ValueError(f"{model} reference mismatch")
                delta = max(abs(a - b) for a, b in zip(values, reference, strict=True))
                print(json.dumps(dict(version=ver, model=model, base=sha256(old).hexdigest(),
                                      new=sha256(new).hexdigest(), output=digest, maxAbsVs11=delta)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--medium", action="store_true", help="262 tokens against the selected round 12 package")
    args = parser.parse_args()
    check(args.source, args.models, args.baseline, args.medium)
