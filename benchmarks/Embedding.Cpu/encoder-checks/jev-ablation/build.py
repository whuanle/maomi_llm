from pathlib import Path
import subprocess
from xml.etree.ElementTree import parse
root=Path("G:/maomi-embedding")
src=root/"src/Maomi.LLM.Runtime.Embedding.JevEmbed"
dll=Path("G:/embed-lab/fast")
out=Path("generated")
out.mkdir(exist_ok=True)
paths=[*src.glob("*.cs"),*(src/x.attrib["Include"] for x in parse(next(src.glob("*.csproj"))).iter("Compile")), src.parent/"Maomi.LLM.Runtime.Embedding.Shared/PackedProjection.cs"]
for p in paths:
    t=p.read_text(encoding="utf-8-sig")
    if p.name=="JevEmbedProfile.cs":
        t=t.replace("256UL * 1024 * 1024,","(256UL + (Trial.Mode==\"base\" ? 0UL : (spec.IsQwen3 ? 1680UL : 1365UL))) * 1024 * 1024,")
    if p.name=="JevEmbedConstants.cs":
        t=t.replace("internal QwenTokenizer", "internal float[]?[] Panels { get; }\n    internal QwenTokenizer")
        t=t.replace("byte[] bytes;", "Panels = new float[profile.Tensors.Count][]; byte[] bytes;")
    if p.name=="JevEmbedModel.cs":
        t=t.replace("private JevEmbedSpec Spec", "private float[]?[] _panels=[];\n    private JevEmbedSpec Spec")
        t=t.replace("var plan = constants.Buffers;", "_panels=constants.Panels; var plan = constants.Buffers;")
        t=t.replace("s.Model!._projection.Project(bytes,", "s.Model!._projection.Project(s.Model._panels, s.Slot, bytes,")
        t=t.replace("OutputWidth=outputWidth, Ct=ct", "OutputWidth=outputWidth, Slot=slot, Ct=ct")
        t=t.replace("internal int Rows,Width,OutputWidth;","internal int Rows,Width,OutputWidth,Slot;")
    if p.name=="JevEmbedProjection.cs":
        t=t.replace("internal void Project(ReadOnlySpan<byte> weights","internal void Project(float[]?[] panels, int slot, ReadOnlySpan<byte> weights")
        t=t.replace("_fold = fold;", """_fold = fold;
        if (Trial.Mode != "base") {
            var w = panels[slot];
            if (w==null) {
                w=GC.AllocateUninitializedArray<float>(width * columns);
                PackedProjection.Pack(MemoryMarshal.Cast<byte,float>(weights), w, width, ct);
                panels[slot]=w;
            }
            weights=MemoryMarshal.AsBytes(w.AsSpan());
        }""")
        t=t.replace("if (rows == 1", """if (Trial.Mode!="base") {
            PackedProjection.Project(weights,input,output,rows,width,stride,ct);
            return;
        }
        if (rows == 1""")
        t=t.replace("int chunk = rows", "int chunk = Trial.Mode!=\"base\" ? 16 : rows")
    (out/p.name).write_text(t,encoding="utf8")
exec(Path("block.py").read_text())
exec(Path("compact.py").read_text())
exec(Path("simd.py").read_text())
Path("Test.csproj").write_text(f"""<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup>
<TargetFramework>net11.0</TargetFramework><OutputType>Exe</OutputType><AllowUnsafeBlocks>true</AllowUnsafeBlocks>
<Nullable>enable</Nullable><ImplicitUsings>enable</ImplicitUsings><LangVersion>14</LangVersion></PropertyGroup><ItemGroup>
<Reference Include="Maomi.LLM.Runtime" HintPath="{dll}/Maomi.LLM.Runtime.dll" />
<Reference Include="Maomi.LLM.Runtime.Embedding" HintPath="{dll}/Maomi.LLM.Runtime.Embedding.dll" />
<EmbeddedResource Include="{src}/Resources/unicode-categories.json" LogicalName="Maomi.LLM.JevEmbed.UnicodeCategories.json" />
</ItemGroup></Project>""")
subprocess.run(["dotnet","build","-m:1","-p:UseSharedCompilation=false","-p:NuGetAudit=false","-c","Release"],check=True)
