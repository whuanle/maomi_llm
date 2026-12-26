"""Compare two JevEmbed assemblies with the round 10 driver and the same fixed corpus."""
import argparse
import base64
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys

import results

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "artifacts/r11/measure"
ASSEMBLY = "Maomi.LLM.Runtime.Embedding.JevEmbed.dll"


def compare(driver, paths, out):
    sys.path.insert(0, str(HERE.parent / "round7"))
    import run7
    run7.select_inputs()
    run = run7.lab.run
    refs = results.r10.reference()
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, DOTNET_PROCESSOR_COUNT="4", DOTNET_TieredCompilation="0")
    for v, path in paths.items():
        dest = out / v / "app"
        shutil.copytree(driver, dest)
        shutil.copyfile(path, dest / ASSEMBLY)
        print(v, sha256(path.read_bytes()).hexdigest(), flush=True)
    for r in results.RUNS:
        for m, model in enumerate(results.r10.REFERENCE):
            for i, mode in enumerate(("doc", "query")):
                rows = run.read(model, mode, r)
                warm = [("warm", text) for _, text in run.read(model, "warm")[:2]]
                source = out / f"{model}-{mode}-{r}.tsv"
                source.write_text("".join(k + "\t" + base64.b64encode(t.encode()).decode() + "\n"
                                          for k, t in warm + rows), encoding="utf8")
                if any(k != run.key(t) for k, t in rows):
                    raise ValueError("Text key mismatch")
                step = -1 if (r + m + i) % 2 else 1
                for v in results.VERSIONS[::step]:
                    stem = results.r10.prefix(v, model, mode, 1, r)
                    proc = subprocess.run(["dotnet", out / v / "app/Driver.dll", model,
                                           run.root / model / "model.safetensors", source,
                                           "4", "1", out / stem, "55"], check=True, env=env, stdout=subprocess.PIPE)
                    (out / (stem + ".time")).write_bytes(proc.stdout)
                    data = (out / (stem + ".bin")).read_bytes()
                    size = 4 * results.r10.REFERENCE[model][1]
                    if len(data) != size * len(rows):
                        raise ValueError(stem)
                    hashes = [sha256(data[j:j + size]).hexdigest() for j in range(0, len(data), size)]
                    (out / (stem + ".sha256")).write_text("\n".join(hashes) + "\n", encoding="ascii")
                    stats = results.inspect(lambda f: (out / f).read_bytes(), refs, v, model, mode, r)
                    print(stem, round(stats["seconds"], 4), "s P95", round(stats["p95ms"], 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--driver", type=Path, default=HERE.parent / "round10/driver/bin/Release/net11.0")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    compare(args.driver, dict(base=args.base, new=args.new), args.output)
