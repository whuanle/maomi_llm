"""Validate independent FP32 consumers from the local package feed, including NativeAOT."""
from validate import Validation, PREFIX, FLAGS, TFMS, ROOT, FIX, digest
from argparse import ArgumentParser
import shutil

parser = ArgumentParser()
parser.add_argument("--name", default="dedicated")
parser.add_argument("--aot", action="store_true")
parser.add_argument("--only", choices=["v4","v6"])
v = Validation(parser.parse_args())
v.sdk_feed()
for key, family, args in [
    ("v4", "PpOcrV4.Fp32", [v.models["v4"]["entry"], FIX]),
    ("v6", "PpOcrV6.Tiny.Det.Fp32", [ROOT/"artifacts/ocr-cpu/models/det.onnx"]),
]:
    if v.args.only and key != v.args.only:
        continue
    name = f"Maomi.LLM.Ocr.{family}.Consumer"
    path = v.out/"independent"/key
    path.mkdir(exist_ok=True,parents=True)
    proj = path/(name+".csproj")
    for file in [proj.name,"Program.cs"]:
        shutil.copyfile(ROOT/"tests"/name/file, path/file)
    for file in ["Directory.Build.props","Directory.Build.targets"]:
        (path/file).write_text("<Project/>")
    props = ["--source",v.feed,"--source",v.sdk,f"-p:RestorePackagesPath={v.local}",
             f"-p:MaomiPackageVersion={v.version}","-p:UseOcrPackages=true","-p:LangVersion=14",
             "-p:ImplicitUsings=enable","-p:Nullable=enable","-p:TreatWarningsAsErrors=true",*FLAGS]
    if v.args.aot:
        v.run("aot-build-"+key,"dotnet","publish",proj,"-c","Release","-r","win-x64",
              "-p:MaomiAppFramework=net11.0","-p:PublishAot=true","-p:OS=Windows_NT",
              "-p:IlcInstructionSet=avx2","--self-contained","true","-o",path/"native",*props,cwd=path)
        v.run("aot-test-"+key,path/"native"/(name+".exe"),*args)
        continue
    for tfm in TFMS:
        label = f"{key}-{tfm}"
        v.run("isolated-build-"+label,"dotnet","build",proj,"-c","Release",
              "-p:MaomiAppFramework="+tfm,*props,cwd=path)
        folder = path/"bin/Release"/tfm
        lib = PREFIX+family
        assert digest(folder/(lib+".dll"))==digest(v.lib/"bin"/lib/("release_"+tfm)/(lib+".dll"))
        assert not (folder/(PREFIX+family.split(".")[0]+".dll")).exists()
        cmd = ["dotnet",folder/(name+".dll"),*args]
        v.run("isolated-test-"+label,*cmd)
        if tfm=="net11.0":
            for mode,env in [("noavx2",{"DOTNET_EnableAVX2":"0"}),("scalar",{"DOTNET_EnableHWIntrinsic":"0"})]:
                text=v.run("isolated-"+mode+"-"+key,*cmd,env=env)
                assert "FMA=False" in text
