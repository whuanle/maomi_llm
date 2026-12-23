"""Private fourth-round pointwise trials. Run from a third-round checkout."""
from recognition_trials import clone, change, build, v4, pc, run, load, A
import sys
from statistics import median
import json

def candidate(name, unroll, slab=0, align=True):
    root=clone(name)
    p=root/pc/"ChannelsLastPlan.cs"
    change(p,"DepthKernel? Depth = null","DepthKernel? Depth = null, PoolKernel? Point = null")
    change(p,"    internal delegate void PoolKernel","    internal delegate PoolKernel? PackWide(int inputs, ReadOnlySpan<float> weights, float[] bias);\n    internal delegate void PoolKernel")
    change(p,"PackDepth? packDepth = null)","PackDepth? packDepth = null, PackWide? wide = null)")
    change(p,"            DepthKernel? depth = null;","            PoolKernel? point = null;\n            DepthKernel? depth = null;")
    change(p,"                if (depth == null)","                if (w.Shape[2]==1 && wide!=null) point=wide(input[1],values,bias);\n                if (depth == null && point==null)")
    change(p,"canCompact, direct, depth);","canCompact, direct, depth, point);")
    change(p,"swish == null ? default : executor.Buffer(arena, g.Nodes[i + skip].Output));","swish == null ? default : executor.Buffer(arena, g.Nodes[i + skip].Output),layer.Point);")
    change(p,"            kernel.Run(executor.Kernels,", """            if (layer.Point != null)
            {
                layer.Point(executor.Buffer(arena,n.Inputs[0]),executor.Buffer(arena,n.Output),ct);
                return true;
            }
            kernel.Run(executor.Kernels,""")
    p=root/pc/"CompactPointwise.cs"
    change(p,"Span<float> result = default)","Span<float> result = default, ChannelsLastPlan.PoolKernel? point=null)")
    change(p,"if (count > pixels) count = kept;","""if (point!=null) count=(kept+5)/6*6;
        if (count > pixels) count = kept;
        if (point!=null) point(input[..(count*channels)],output[..(count*stride)],ct);
        else""")
    change(root/v4/"RecognitionPlan.cs","packDepth: PackDepth)","packDepth: PackDepth, wide: static (k,w,b)=> b.Length is 240 or 480 && k>=128 ? new Point(k,w,b).Run : null)")
    tile="""
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV4.Fp32;
internal sealed class Point
{
    private readonly float[] _w,_bias;
    private readonly int _k,_offset;
    private readonly struct K128 { }
    private readonly struct K240 { }
    private readonly struct K480 { }
    internal Point(int k, ReadOnlySpan<float> weights,float[] bias)
    {
        _k=k;
        _bias=bias;
        _w=GC.AllocateUninitializedArray<float>(weights.Length+16,pinned:true);
        _offset=(int)((64-((nuint)Unsafe.AsPointer(ref _w[0]) & 63)) & 63)/4;
        for(int i=0;i<bias.Length;i+=16)
        for(int j=0;j<k;j++)
        for(int a=0;a<16;a++)
            _w[_offset+i*k+j*16+a]=weights[(i+a)*k+j];
    }
    public void Run(ReadOnlySpan<float> x,Span<float> y,CancellationToken ct)
    {
        int m=x.Length/_k,n=_bias.Length,k=_k;
        if(m%6!=0 || y.Length!=m*n) throw new ArgumentException();
        ref float input=ref MemoryMarshal.GetReference(x);
        ref float dst=ref MemoryMarshal.GetReference(y);
        for(int start=0;start<m;start+=BLOCK)
        for(int j=0;j<n;j+=16)
        {
            ct.ThrowIfCancellationRequested();
            int stop=Math.Min(m,start+BLOCK);
            for(int r=start;r<stop;r+=6)
            {
                ref float xx=ref Unsafe.Add(ref input,r*k);
                ref float yy=ref Unsafe.Add(ref dst,r*n+j);
                ref float ww=ref _w[_offset+j*k];
                ref float b=ref _bias[j];
                if(k==480) Tile<K480>(ref xx,ref ww,ref yy,ref b,n);
                else if(k==240) Tile<K240>(ref xx,ref ww,ref yy,ref b,n);
                else Tile<K128>(ref xx,ref ww,ref yy,ref b,n);
            }
        }
    }
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Tile<T>(ref float x,ref float w,ref float y,ref float b,int n) where T:struct
    {
        int k=typeof(T)==typeof(K480)?480:typeof(T)==typeof(K240)?240:128;
        var a0=Vector256.LoadUnsafe(ref b);var a1=Vector256.LoadUnsafe(ref b,8);
        var a2=a0;var a3=a1;var a4=a0;var a5=a1;var a6=a0;var a7=a1;
        var a8=a0;var a9=a1;var a10=a0;var a11=a1;
        for(nint p=0;p<k;p+=UNROLL)
        {
"""
    for u in range(unroll):
        tile+=f"            {{var lo=Vector256.LoadUnsafe(ref w,{16*u});var hi=Vector256.LoadUnsafe(ref w,{16*u+8});Vector256<float> v;\n"
        for i in range(6):
            tile+=f"            v=Vector256.Create(Unsafe.Add(ref x,p+{i}*k+{u})); a{2*i}=Fma.MultiplyAdd(v,lo,a{2*i}); a{2*i+1}=Fma.MultiplyAdd(v,hi,a{2*i+1});\n"
        tile+="            }\n"
    tile+="            w=ref Unsafe.Add(ref w,16*UNROLL);\n        }\n"
    for i in range(12):tile+=f"        a{i}.StoreUnsafe(ref y,(nuint)({i//2}*n+{i%2*8}));\n"
    tile+="    }\n}\n"
    if not align:
        tile=tile.replace("pinned:true","pinned:false").replace("_offset=(int)((64-((nuint)Unsafe.AsPointer(ref _w[0]) & 63)) & 63)/4;","_offset=0;")
    tile=tile.replace("internal Point(","internal unsafe Point(").replace("BLOCK",str(slab or 1200)).replace("UNROLL",str(unroll))
    (root/v4/"Point.cs").write_text(tile)
    proj=root/v4/(v4.name+".csproj")
    change(proj,"<IsPackable>","<AllowUnsafeBlocks>true</AllowUnsafeBlocks><IsPackable>")
    build(root,name)

def compare(folder,engines,rounds=3,task="crop",workers=1,split="tune"):
    for r in range(rounds):
        for engine in engines[::1 if r%2==0 else -1]:
            run(folder,task,engine,workers,r=r,split=split,cpus=(2,) if workers==1 else (2,4,6,8),minimum=True)
        groups=[load(A/f"{folder}/{task}-{name}-w{workers}t1b1-r{r}/rows.jsonl") for name in engines]
        ref=groups[0]
        for group in groups[1:]:
            assert list(ref)==list(group) and all(ref[i][k]==group[i][k] for i in ref for k in ("text","scores","ids","confidence","boxes"))
    for name in engines:
        stats=[json.loads((A/f"{folder}/{task}-{name}-w{workers}t1b1-r{r}/summary.json").read_bytes()) for r in range(rounds)]
        print(name, *[round(median(s[k] for s in stats),3) for k in ["rate","cpuMs"]],flush=True)

if __name__=="__main__":
    names=["recfinal","p6x1","p6x2","p6x4","p6x2b","p6x2u"]
    if "build" in sys.argv:
        for n,u,b,a in zip(names[1:],[1,2,4,2,2],[0,0,0,48,0],[True]*4+[False]):
            candidate(n,u,b,a)
    if "tune" in sys.argv:compare("point-try",names)
