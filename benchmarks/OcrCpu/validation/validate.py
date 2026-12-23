"""Run serial build, NuGet isolation, ISA fallback and integration checks after benchmarks finish."""

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from assets import ART, FIX, ROOT, prepare

HERE = Path(__file__).resolve().parent
TFMS = ["net8.0", "net9.0", "net10.0", "net11.0"]
PACKAGES = [
    "Maomi.LLM.Runtime",
    "Maomi.LLM.Runtime.Onnx",
    "Maomi.LLM.Image",
    "Maomi.LLM.Image.SkiaSharp",
    *sorted(x.name for x in (ROOT / "src").glob("Maomi.LLM.Runtime.Ocr*") if x.is_dir()),
]
PREFIX = "Maomi.LLM.Runtime.Ocr."
FAMILIES = [f for f in ("PpOcrV3", "PpOcrV4", "PpOcrV5", "PpOcrV6", "Indra", "Pleias")
            if PREFIX + f in PACKAGES]
FLAGS = ["-m:4", "-p:NuGetAudit=false", "-p:RestoreIgnoreFailedSources=true", "--nologo", "-v:q"]


def project(name):
    return ROOT / "src" / name / f"{name}.csproj"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Validation:
    def __init__(self, options):
        self.args = options
        self.out = ART / options.name
        self.out.mkdir(parents=True, exist_ok=True)
        self.data = json.loads((ART / "models.json").read_bytes())
        self.models = self.data["models"]
        self.models["v4-fp32"] = self.models["v4"]
        self.feed = self.out / "feed"
        self.lib = self.out / "lib"
        self.tests = self.out / "tests"
        self.local = self.out / "cache"
        self.sdk = self.out / "sdk-feed"
        self.version = "0.1.5-ocrcheck." + hashlib.sha256(options.name.encode()).hexdigest()[:12]
        self.props = [*FLAGS, f"-p:MaomiPackageVersion={self.version}", f"-p:ArtifactsPath={self.lib}"]

    def run(self, label, *args, env=None, cwd=ROOT):
        command = [str(x) for x in args]
        overrides = dict(DOTNET_CLI_TELEMETRY_OPTOUT="1", MSBUILDDISABLENODEREUSE="1", **(env or {}))
        start = time.monotonic()
        log = self.out / (label + ".log")
        with log.open("wb") as stream:
            completed = subprocess.run(
                command,
                cwd=cwd,
                env={**os.environ, **overrides},
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=1200,
            )
        row = dict(
            label=label,
            args=command,
            cwd=str(cwd),
            env=overrides,
            returncode=completed.returncode,
            seconds=time.monotonic() - start,
        )
        with (self.out / "commands.jsonl").open("a", encoding="utf8") as stream:
            print(json.dumps(row), file=stream)
        text = log.read_text(encoding="utf8", errors="replace")
        print(label, completed.returncode, round(row["seconds"], 2), flush=True)
        if completed.returncode:
            raise RuntimeError(text[-3500:])
        return text

    def build(self):
        # Aggregate project avoids repeatedly traversing the same dependency graph.
        matrix = self.out / "Matrix.csproj"
        refs = "".join(f'<ProjectReference Include="{project(name)}" />' for name in PACKAGES)
        matrix.write_text(
            f"""<Project Sdk="Microsoft.NET.Sdk">
            <PropertyGroup>
                <TargetFrameworks>$(MaomiTargetFrameworks)</TargetFrameworks>
                <EnableDefaultItems>false</EnableDefaultItems>
                <IsPackable>false</IsPackable>
            </PropertyGroup>
            <ItemGroup>{refs}</ItemGroup>
        </Project>""",
            encoding="utf8",
        )
        self.run("info", "dotnet", "--info")
        artifacts = []
        for config in ["Debug", "Release"]:
            self.run(f"build-{config}", "dotnet", "build", matrix, "-c", config, *self.props)
            for package in PACKAGES:
                for tfm in TFMS:
                    dll = self.lib / "bin" / package / f"{config.lower()}_{tfm}" / (package + ".dll")
                    artifacts.append(dict(configuration=config, tfm=tfm, package=package, sha256=digest(dll)))
        (self.out / "build.json").write_text(json.dumps(artifacts, indent=2), encoding="utf8")

    def pack(self):
        self.feed.mkdir(exist_ok=True)
        inventory = []
        for package in PACKAGES:
            self.run(
                "pack-" + package,
                "dotnet",
                "pack",
                project(package),
                "-c",
                "Release",
                "--no-build",
                "-o",
                self.feed,
                *self.props,
            )
            file = self.feed / f"{package}.{self.version}.nupkg"
            with ZipFile(file) as z:
                files = set(z.namelist())
                expected = {f"lib/{tfm}/{package}.dll" for tfm in TFMS}
                if not expected <= files:
                    raise ValueError((package, expected - files))
                spec = ET.fromstring(z.read(package + ".nuspec"))
                deps = sorted(
                    {(d.attrib["id"], d.attrib["version"]) for d in spec.findall(".//{*}dependency")}
                )
                for dep, pin in deps:
                    if dep.startswith("Maomi.") and (dep not in PACKAGES or pin != f"[{self.version}]"):
                        raise ValueError((package, dep, pin))
            inventory.append(dict(package=package, sha256=digest(file), bytes=file.stat().st_size, deps=deps))
        (self.out / "packages.json").write_text(json.dumps(inventory, indent=2), encoding="utf8")

    def sdk_feed(self):
        # SDK 11 requests additional 8/9/10 reference and app-host packs via NuGet.
        # Mirror only SDK packs, never Maomi assemblies from the global cache.
        self.sdk.mkdir(exist_ok=True)
        cache = Path(os.environ.get("NUGET_PACKAGES", Path.home() / ".nuget/packages"))
        for name in (
            "microsoft.netcore.app.ref",
            "microsoft.windowsdesktop.app.ref",
            "microsoft.aspnetcore.app.ref",
            "microsoft.netcore.app.host.win-x64",
            "microsoft.netcore.app.runtime.win-x64",
            "microsoft.windowsdesktop.app.runtime.win-x64",
            "microsoft.netcore.app.runtime.nativeaot.win-x64",
            "microsoft.aspnetcore.app.runtime.win-x64",
            "microsoft.dotnet.ilcompiler",
            "runtime.win-x64.microsoft.dotnet.ilcompiler",
            "microsoft.net.illink.tasks",
        ):
            for package in (cache / name).glob("*/*.nupkg"):
                target = self.sdk / package.name
                if not target.exists():
                    shutil.copyfile(package, target)

    def consumer(self, family):
        path = self.out / "consumers" / family
        path.mkdir(parents=True, exist_ok=True)
        # Simulate an outside caller. No repo props, project references, public package feeds or prior model packages.
        for name in ("Directory.Build.props", "Directory.Build.targets"):
            (path / name).write_text("<Project/>", encoding="utf8")
        shutil.copyfile(HERE / "Consumer.cs", path / "Program.cs")
        proj = path / "Consumer.csproj"
        proj.write_text(
            f"""<Project Sdk="Microsoft.NET.Sdk">
          <PropertyGroup>
            <TargetFrameworks>{';'.join(TFMS)}</TargetFrameworks>
            <DefineConstants>{family}</DefineConstants>
            <OutputType>Exe</OutputType>
            <ImplicitUsings>enable</ImplicitUsings>
            <Nullable>enable</Nullable>
            <LangVersion>14</LangVersion>
            <TreatWarningsAsErrors>true</TreatWarningsAsErrors>
          </PropertyGroup>
          <ItemGroup><PackageReference Include="{PREFIX}{family}" Version="[{self.version}]" /></ItemGroup>
        </Project>""",
            encoding="utf8",
        )
        self.run(
            "consumer-" + family,
            "dotnet",
            "build",
            proj,
            "-c",
            "Release",
            "--source",
            self.feed,
            "--source",
            self.sdk,
            f"-p:RestorePackagesPath={self.local}",
            *FLAGS,
            cwd=path,
        )
        for tfm in TFMS:
            dll = path / "bin/Release" / tfm / (PREFIX + family + ".dll")
            original = self.lib / "bin" / (PREFIX + family) / ("release_" + tfm) / dll.name
            if digest(dll) != digest(original):
                raise ValueError(f"Unexpected package assembly: {dll}")

    def exercise(self, family, tfm, name, mode, exe=None):
        app = self.out / "consumers" / family / "bin/Release" / tfm / "Consumer.dll"
        cmd = [exe] if exe else ["dotnet", app]
        label = f"{mode}-{tfm}-{name}"
        env = {
            "scalar": {"DOTNET_EnableHWIntrinsic": "0"},
            "noavx2": {"DOTNET_EnableAVX2": "0"},
            "nofma": {"DOTNET_EnableFMA": "0", "DOTNET_EnableAVX": "0"},
        }.get(mode, {})
        result = self.run(
            label,
            *cmd,
            name,
            self.models[name]["entry"],
            FIX / "pixels",
            ART / "page.rgb",
            self.data["worker"],
            self.args.repeats,
            mode,
            env=env,
        )
        passed = next(line for line in result.splitlines() if line.startswith("PASS|"))
        _, entry, version, isa, avx2, fma, repeats, score, encoded = passed.split("|")
        row = dict(
            name=entry,
            version=version,
            mode=isa,
            avx2=avx2,
            fma=fma,
            repeats=int(repeats),
            score=float(score),
            text=base64.b64decode(encoded).decode("utf8"),
        )
        if family == "PpOcrV4":
            _, ids, scores = next(line for line in result.splitlines() if line.startswith("CTC|")).split("|")
            row.update(ids=list(map(int, ids.split(","))), probabilities=list(map(float, scores.split(","))))
            if name == "v4-fp32":
                strict = json.loads((self.out / f"{mode}-{tfm}-v4.json").read_bytes())
                row.update(
                    sameIdsAsLoad=row["ids"] == strict["ids"],
                    maxAbsVsLoad=max(
                        abs(x - y) for x, y in zip(row["probabilities"], strict["probabilities"], strict=True)
                    ),
                )
        expected = self.out / f"default-net11.0-{name}.json"
        if mode != "default" or tfm != "net11.0":
            baseline = json.loads(expected.read_bytes())
            row.update(sameText=row["text"] == baseline["text"], delta=abs(row["score"] - baseline["score"]))
        (self.out / (label + ".json")).write_text(
            json.dumps(row, indent=2, ensure_ascii=False), encoding="utf8"
        )
        if (
            not row.get("sameText", True)
            or not row.get("sameIdsAsLoad", True)
            or row.get("maxAbsVsLoad", 0) > 1e-4
            or (family == "PpOcrV4" and row.get("delta", 0) > 1e-4)
        ):
            raise ValueError(label + " changed OCR output")

    def consumers(self):
        self.sdk_feed()
        for family in FAMILIES:
            self.consumer(family)
            names = [name for name, data in self.models.items() if data["package"] == family]
            for name in names:
                self.exercise(family, "net11.0", name, "default")
            for tfm in TFMS[:-1]:
                for name in names if family == "PpOcrV4" else names[:1]:
                    self.exercise(family, tfm, name, "default")

    def fallback(self):
        for family, name in [
            ("PpOcrV3", "v3-zh"),
            ("PpOcrV5", "v5"),
            ("PpOcrV4", "v4"),
            ("PpOcrV4", "v4-fp32"),
            ("PpOcrV6", "pp-ocrv6-tiny-rec-gguf-f32"),
        ]:
            for mode in ("noavx2", "nofma", "scalar"):
                self.exercise(family, "net11.0", name, mode)

    def integration(self):
        quick = self.out / "quick"
        (quick / "images").mkdir(parents=True, exist_ok=True)
        catalog = Path(self.data["catalog"])
        for img in ["agenda.png", "line-0.png"]:
            shutil.copyfile(catalog.parent / img, quick / "images" / img)
        for name, item in self.models.items():
            if name.startswith(("pp-ocrv6-small-", "pp-ocrv6-medium-", "pp-ocrv6-tiny-det-")):
                for info in item["files"]:
                    src = Path(info["path"])
                    dst = quick / src.relative_to(catalog)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if not dst.exists() or digest(dst) != info["sha256"]:
                        shutil.copyfile(src, dst)
        common = ["--fixtures", ROOT / "tests/fixtures"]
        real = ["--assets", self.data["research"], "--models", self.data["modelsRoot"], *common]
        groups = {
            "Runtime.Tests": [["--suite", "all", *common]],
            "RealModel.Tests": [
                ["--suite", suite, *real] for suite in ("ocr-plans", "ocr-graphs", "ocr-rec")
            ],
            "Ocr.PublicConsumer": [["--model", self.models["v4"]["entry"], "--fixtures", FIX]],
            "Ocr.QuickStart.Tests": [["v6-page", quick], ["load-into", quick / "images/agenda.png", quick / "images/line-0.png"]],
            "Ocr.PpOcrV4.Fp32.Consumer": [[self.models["v4"]["entry"], FIX]],
            "Indra.Tests": [[self.models["indra-ocr"]["entry"]]],
            **({"Pleias.Tests": [[]]} if PREFIX + "Pleias" in PACKAGES else {}),
            "Ocr.Web.Tests": [[]],
        }
        for suffix, commands in groups.items():
            name = "Maomi.LLM." + suffix
            proj = ROOT / "tests" / name / (name + ".csproj")
            self.run(
                "build-" + suffix,
                "dotnet",
                "build",
                proj,
                "-c",
                "Release",
                *FLAGS,
                f"-p:ArtifactsPath={self.tests}",
            )
            apps = list((self.tests / "bin" / name).glob("release*/" + name + ".dll"))
            if len(apps) != 1:
                raise ValueError((name, apps))
            for i, command in enumerate(commands):
                self.run(f"test-{suffix}-{i}", "dotnet", apps[0], *command)

    def aot(self):
        # Restricted process environments may omit OS, which NativeAOT uses to recognize Windows.
        if os.name != "nt":
            raise RuntimeError("This NativeAOT consumer targets Windows x64 only.")
        self.sdk_feed()
        path = self.out / "consumers/PpOcrV4"
        self.run(
            "publish-aot",
            "dotnet",
            "publish",
            path / "Consumer.csproj",
            "-c",
            "Release",
            "-f",
            "net11.0",
            "-r",
            "win-x64",
            "-p:PublishAot=true",
            "-p:OS=Windows_NT",
            "-p:IlcInstructionSet=avx2",
            "-p:TargetFrameworks=net11.0",
            "--self-contained",
            "true",
            "--source",
            self.feed,
            "--source",
            self.sdk,
            f"-p:RestorePackagesPath={self.local}",
            "-o",
            self.out / "aot",
            *FLAGS,
            cwd=path,
        )
        for name in ("v4", "v4-fp32"):
            self.exercise("PpOcrV4", "net11.0", name, "aot", self.out / "aot/Consumer.exe")


if __name__ == "__main__":
    stages = ("build", "pack", "consumers", "fallback", "integration", "aot")
    parser = argparse.ArgumentParser()
    parser.add_argument("stages", nargs="+", choices=(*stages, "all"))
    parser.add_argument("--name", default="check1")
    parser.add_argument("--repeats", default=2, type=int)
    args = parser.parse_args()
    if not args.name.isalnum() or args.repeats < 1:
        parser.error("Use an alphanumeric name and positive repeat count")
    if not (ART / "models.json").is_file():
        prepare()
    validation = Validation(args)
    for stage in stages if args.stages == ["all"] else args.stages:
        if stage not in stages:
            parser.error("Use all by itself")
        getattr(validation, stage)()
