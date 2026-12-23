"""Private tuning builds of the v4 FP32 recognizer. Do not publish the generated sources."""
import shutil, subprocess, sys
from pathlib import Path as P
from run import A, B, run
from data.score import load

v4=P("src/Maomi.LLM.Runtime.Ocr.PpOcrV4.Fp32")
pc=P("src/Maomi.LLM.Runtime.Ocr.PaddleCtc")

def clone(label):
    root=A/(label+"-src")
    root.mkdir(parents=True,exist_ok=True)
    for path in [*P().glob("Directory.*"),P("global.json")]:
        if path.is_file():shutil.copy(path,root)
    for path in [B/"Runner",P("src/ModelKernels"),P("src/Maomi.LLM.Runtime"),P("src/Maomi.LLM.Runtime.Onnx"),
                 *P("src").glob("Maomi.LLM.Runtime.Ocr*"),*P("src").glob("Maomi.LLM.Image*")]:
        shutil.copytree(path,root/path,dirs_exist_ok=True,ignore=shutil.ignore_patterns("bin","obj"))
    return root

def change(p,old,new):
    s=p.read_text(encoding="utf-8-sig")
    assert s.count(old)==1,(p,old)
    p.write_text(s.replace(old,new),encoding="utf8")

def build(root,label):
    subprocess.run(["dotnet","build",root/B/"Runner","-c","Release","-o",A/label,"-p:NuGetAudit=false"],check=True)

def point():
    root=clone("tile4")
    p=root/v4/"Classifier.cs"
    s=p.read_text(encoding="utf-8-sig")
    tile=s[s.index("    [MethodImpl",s.index("ct.ThrowIfCancellationRequested();\n    }\n",s.index("public void Compute"))):]
    tile=tile.replace("ref float dst)","ref float dst, int Inner, int stride)")
    tile=tile[:tile.index("        // 4 rows")]+"""
        nuint Classes=(nuint)stride;
        var a0 = Vector256.LoadUnsafe(ref bias);
        var b0 = Vector256.LoadUnsafe(ref bias, 8);
        var c0 = Vector256.LoadUnsafe(ref bias, 16);
        var a1=a0; var b1=b0; var c1=c0;
        var a2=a0; var b2=b0; var c2=c0;
        var a3=a0; var b3=b0; var c3=c0;
"""+tile[tile.index("        for (nint k"):]
    tile=tile[:tile.index("        var lo =")]+tile[tile.index("        (a0 + lo)"):]
    for i in range(4):
        for reg,b in zip("abc",["lo","mid","hi"]):
            tile=tile.replace(f"({reg}{i} + {b})",f"{reg}{i}")
    (root/v4/"WidePoint.cs").write_text(s[:s.index("/// <summary>")]+"""
internal sealed class WidePoint
{
    private const int Width=24;
    private readonly float[] _panels, _bias;
    private readonly int _inputs;
    internal WidePoint(int inputs, ReadOnlySpan<float> weights, float[] bias)
    {
        _bias=bias;
        _inputs=inputs;
        _panels=new float[weights.Length];
        for(int j=0;j<bias.Length;j+=24)
        for(int k=0;k<inputs;k++)
        for(int i=0;i<24;i++) _panels[j*inputs+k*24+i]=weights[(j+i)*inputs+k];
    }
    public void Run(ReadOnlySpan<float> x,Span<float> y,CancellationToken ct)
    {
        ref float input=ref MemoryMarshal.GetReference(x);
        ref float dst=ref MemoryMarshal.GetReference(y);
        int n=_bias.Length;
        int m=x.Length/_inputs;
        if(m%4!=0 || y.Length!=m*n)throw new ArgumentException();
        for(int j=0;j<n;j+=24)
        {
            ct.ThrowIfCancellationRequested();
            for(int r=0;r<m;r+=4)
                Tile(ref Unsafe.Add(ref input,r*_inputs),ref _panels[j*_inputs],ref _bias[j],
                    ref Unsafe.Add(ref dst,r*n+j),_inputs,n);
        }
    }
"""+tile,encoding="utf8")
    p=root/pc/"ChannelsLastPlan.cs"
    change(p,"DepthKernel? Depth = null","DepthKernel? Depth = null, PoolKernel? Wide = null")
    change(p,"    internal delegate void PoolKernel","    internal delegate PoolKernel? PackWide(int inputs, ReadOnlySpan<float> weights, float[] bias);\n    internal delegate void PoolKernel")
    change(p,"PackDepth? packDepth = null)","PackDepth? packDepth = null, PackWide? wide = null)")
    change(p,"            DepthKernel? depth = null;","            PoolKernel? point = null;\n            DepthKernel? depth = null;")
    change(p,"                if (depth == null)","                if (w.Shape[2]==1 && wide!=null) point=wide(input[1],values,bias);\n                if (depth == null)")
    change(p,"canCompact, direct, depth);","canCompact, direct, depth, point);")
    change(p,"swish == null ? default : executor.Buffer(arena, g.Nodes[i + skip].Output));","swish == null ? default : executor.Buffer(arena, g.Nodes[i + skip].Output),layer.Wide);")
    p=root/pc/"CompactPointwise.cs"
    change(p,"Span<float> result = default)","Span<float> result = default, ChannelsLastPlan.PoolKernel? wide=null)")
    change(p,"if (count > pixels) count = kept;","""if(wide!=null) count=(kept+3)/4*4;
        if (count > pixels) count = kept;
        if(wide!=null)wide(input[..(count*channels)],output[..(count*stride)],ct);
        else""")
    change(root/v4/"RecognitionPlan.cs","packDepth: PackDepth)","packDepth: PackDepth, wide: static (k,w,b)=> b.Length is 240 or 480 ? new WidePoint(k,w,b).Run : null)")
    build(root,"tile4")

def tune(*names):
    for r in range(3):
        for name in names[::1 if r!=1 else -1]:
            run("v4tune","crop",name,cpus=(2,),r=r)
        groups=[load(A/f"v4tune/crop-{name}-w1t1b1-r{r}/rows.jsonl") for name in names]
        ref=groups[0]
        for group in groups[1:]:
            assert len(group)==len(ref)==95 and all(ref[i][k]==group[i][k] for i in ref for k in ("text","scores","ids","confidence"))

if __name__=="__main__":
    if sys.argv[1]=="point":point()
    elif sys.argv[1]=="tune":tune(*sys.argv[2:])
