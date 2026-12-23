"""Test non-adjacent exact reuse in a private v4 build. Select only on the tuning split."""
from run import A,B,run
from data.score import load
from pathlib import Path
import subprocess, shutil, sys

def build():
    root=A/"reuse-src"
    root.mkdir(parents=True,exist_ok=True)
    for path in [*Path().glob("Directory.*"),Path("global.json")]:
        if path.is_file():shutil.copy(path,root)
    src=Path("src")
    for path in [B/"Runner",src/"ModelKernels",src/"Maomi.LLM.Runtime",src/"Maomi.LLM.Runtime.Onnx",
                 *src.glob("Maomi.LLM.Runtime.Ocr*"),*src.glob("Maomi.LLM.Image*")]:
        shutil.copytree(path,root/path,dirs_exist_ok=True,ignore=shutil.ignore_patterns("bin","obj"))
    p=root/src/"Maomi.LLM.Runtime.Ocr.PaddleCtc/CompactPointwise.cs"
    text=p.read_text(encoding="utf-8-sig")
    text=text[:text.index("        int kept = 1;")]+"""
        Span<ushort> lookup = stackalloc ushort[512];
        lookup.Clear();
        int kept = 0;
        for (int i = 0; i < sources.Length; i++)
        {
            if ((i & 127) == 0) ct.ThrowIfCancellationRequested();
            var v = bits.Slice(i*stride, stride);
            int bucket = (int)(unchecked((uint)(v[0] ^ v[stride/2] ^ v[^1]) * 2654435761u) >> 23);
            int slot = lookup[bucket] - 1;
            if (slot < 0 || bits[slot*stride] != v[0] || !v.SequenceEqual(bits.Slice(slot*stride, stride)))
            {
                if (kept < i) v.CopyTo(bits[(kept*stride)..]);
                slot = kept++;
                lookup[bucket] = (ushort)kept;
            }
            sources[i] = (ushort)slot;
        }
        return kept;
    }
}
"""
    p.write_text(text,encoding="utf8")
    subprocess.run(["dotnet","build",root/B/"Runner","-c","Release","-o",A/"reuse","-p:NuGetAudit=false"],check=True)

def compare():
    for r in range(3):
        for name in ["dedicated","reuse"][::1 if r!=1 else -1]:
            run("reuse-tune","crop",name,1,cpus=(2,),r=r)
        a,b=[load(A/"reuse-tune"/f"crop-{n}-w1t1b1-r{r}/rows.jsonl") for n in ["dedicated","reuse"]]
        assert a.keys()==b.keys() and all(a[i][k]==b[i][k] for i in a for k in ("text","confidence","ids","scores"))

if __name__=="__main__":
    for stage in sys.argv[1:]:
        {"build":build,"compare":compare}[stage]()
