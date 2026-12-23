"""Load two independent copies in a fresh process, hold both, then release them."""
import json
import os
import subprocess
import tempfile
from pathlib import Path

from run import HERE, LAB, WEIGHTS, exclusive


def build(directory):
    # Reuse the measured Runner's adapters and session ownership exactly.
    source = (HERE / "Runner/Program.cs").read_text(encoding="utf8")
    imports = source[:source.index("if (args.Length")]
    types = source[source.index("record Input("):]
    probe = (HERE / "ConcurrentLoad.cs.in").read_text(encoding="utf8")
    (directory / "Program.cs").write_text(imports + probe + "\n" + types, encoding="utf8")
    project = directory / "ConcurrentLoad.csproj"
    project.write_bytes((HERE / "Runner/Runner.csproj").read_bytes())
    artifacts = directory / "artifacts"
    subprocess.run(["dotnet", "build", project, "-c", "Release", "-m:2", "-v:q", "--artifacts-path", artifacts,
                    "-p:ImplicitUsings=enable", "-p:Nullable=enable", "-p:NuGetAudit=false",
                    "-p:PackedM2M=true", "-p:PackedMarian=true", "-p:BatchedMarian=true",
                    f"-p:SourceRootDir={HERE.parents[1] / 'src'}"], check=True)
    return artifacts / "bin/ConcurrentLoad/release/ConcurrentLoad.dll"


def verify(model, data):
    folder = "quiet" if model == "qingyi" else "matrix" if model in ("plamo", "hunyuan", "index") else "light-final"
    path = next((HERE / folder).glob(f"{model}.en-zh.dev100.b2.c8.*.r0.base.json"))
    original = {r["id"]: r["output"] for r in json.loads(path.read_bytes())["results"]}
    assert len(set(data["inputs"])) == 2
    for key, output in zip(data["inputs"], data["outputs"], strict=True):
        assert original[key] == output and not output["limit"] and output["text"].strip(), (key, output)
    assert data["released"] == [0, 0] and sum(data["peaks"]) <= 4
    assert data["liveOwners"] == 0
    assert all(h >= m > 0 for h, m in zip(data["highWater"], data["controlled"], strict=True))


def main():
    folder = HERE / "concurrent-load"
    folder.mkdir(exist_ok=True)
    models = ["qingyi", "marian-f32", "marian-f16", "marian-q8_0", "small100", "m2m100", "plamo", "hunyuan", "index"]
    with tempfile.TemporaryDirectory(dir=LAB) as tmp:
        driver = build(Path(tmp))
        for model in models:
            target = folder / f"{model}.json"
            if not target.exists():
                temp = target.with_suffix(".tmp")
                with exclusive():
                    subprocess.run(["dotnet", driver, model.split("-")[0], WEIGHTS[model],
                                    HERE / "reference/data/dev.en-zh.jsonl", temp],
                                   env=dict(os.environ, DOTNET_TieredCompilation="0"), check=True)
                verify(model, json.loads(temp.read_bytes()))
                temp.replace(target)
            data = json.loads(target.read_bytes())
            verify(model, data)
            print(model, data["loadMs"], data["peak"], data["released"], flush=True)


if __name__ == "__main__":
    main()
