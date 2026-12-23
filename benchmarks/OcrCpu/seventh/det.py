"""Build private Tiny FP32 candidates. Reconstruct the previous plan only in the private copy."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from recognition_trials import clone, build, change
tiny=Path('src/Maomi.LLM.Runtime.Ocr.PpOcrV6.Tiny.Det.Fp32')

def ring(root):
    # Derive the register tile from Tile24, unroll three adjacent horizontal taps.
    p=root/tiny/'Tile24.cs'
    s=p.read_text(encoding='utf8')
    header=s[:s.index('internal static class')]
    project=s[s.index('    [MethodImpl'):].replace('Project(float* src, float* w, float* dst, int inputs, int outputs, int stride, bool relu = false)',
            'Project(float* top, float* mid, float* low, float* w, float* dst)')
    project=project.replace('float* end = src + Tile * inputs;', 'const int stride = Plane, outputs = 16;')
    inner=project[project.index('                var a ='):project.index('            }\n            if (relu)')]
    start=project.index('            for (float* p =')
    end=project.index('                a0 = Positive')
    body='''            for (int offset = 0; offset < Row; offset += 32)
            {
                for (int ky = 0; ky < 3; ky++, w += 12)
                {
                    float* p = (ky == 0 ? top : ky == 1 ? mid : low) + offset + 3;
'''
    from textwrap import indent
    for k in range(3):
        body+='                    {\n'+indent(inner.replace('Vector256(p','Vector256(p + '+str(k)).replace('Vector256(w','Vector256(w + '+str(k*4)), '        ')+'                    }\n'
    body+='                }\n            }\n            {\n'
    project=project[:start]+body+project[end:]
    (root/tiny/'Sliding.cs').write_text(header+'''internal sealed class Sliding
{
    private const int Side = 160, Plane = Side * Side, Row = 32 * 64;
    private readonly float[] _weights;

    internal Sliding(ReadOnlySpan<float> weights, ReadOnlySpan<float> bias) =>
        _weights = Tile24.Pack(weights, bias, 576, 16);

    [SkipLocalsInit]
    internal unsafe void Run(ReadOnlySpan<float> x, Span<float> y, int start, int end, CancellationToken ct)
    {
        if (x.Length != 64 * Plane || y.Length != 16 * Plane || start < 0 || start >= end || end > Side)
            throw new ArgumentException("Invalid detector head.");
        float* rows = stackalloc float[3 * Row];
        fixed (float* src = x, dst = y, weights = _weights)
        {
            for (int col = 0; col < Side; col += 24)
            {
                int left = Math.Min(col, Side - 24);
                float* a = rows;
                float* b = a + Row;
                float* c = b + Row;
                Pack(a, src, start - 1, left);
                Pack(b, src, start, left);
                for (int r = start; r < end; r++)
                {
                    ct.ThrowIfCancellationRequested();
                    Pack(c, src, r + 1, left);
                    Project(a, b, c, weights, dst + r * Side + left);
                    float* t = a; a = b; b = c; c = t;
                }
            }
        }
    }

    private static unsafe void Pack(float* dst, float* src, int row, int left)
    {
        if ((uint)row >= Side) { new Span<float>(dst, Row).Clear(); return; }
        for (int i = 0; i < 64; i++, dst += 32)
        {
            float* p = src + i * Plane + row * Side + left;
            dst[3] = left == 0 ? 0 : p[-1];
            Avx.Store(dst + 4, Avx.LoadVector256(p));
            Avx.Store(dst + 12, Avx.LoadVector256(p + 8));
            Avx.Store(dst + 20, Avx.LoadVector256(p + 16));
            dst[28] = left == Side - 24 ? 0 : p[24];
        }
    }

'''+project, encoding='utf8')
    change(root/tiny/'TinyDetectorFp32.cs','new Spatial(64, Weight(234)','new Sliding(Weight(234)')

def mean(root,vector):
    code='''using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV6.Tiny.Det.Fp32;

internal static class ChannelMean
{
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static unsafe void Run(ReadOnlySpan<float> x, Span<float> y, int start, int end, CancellationToken ct)
    {
        int area = x.Length / y.Length;
        if (area % 4 != 0 || x.Length != area * y.Length || start < 0 || start >= end || end * 8 > y.Length)
            throw new ArgumentException("Unexpected channel reduction.");
        fixed (float* src = x)
        {
            for (int i = start * 8; i < end * 8; i += 8)
            {
                ct.ThrowIfCancellationRequested();
                float* p = src + i * area;
'''
    if vector:
        code+='''                var a = Vector256<double>.Zero;
                var b = Vector256<double>.Zero;
                for (int j = 0; j < area; j += 4)
                {
                    a = Sum(a, p + j, area);
                    b = Sum(b, p + j + 4 * area, area);
                }
                Avx.ConvertToVector128Single(a / Vector256.Create((double)area)).CopyTo(y.Slice(i, 4));
                Avx.ConvertToVector128Single(b / Vector256.Create((double)area)).CopyTo(y.Slice(i + 4, 4));
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe Vector256<double> Sum(Vector256<double> sum, float* p, int area)
    {
        var a = Sse.LoadVector128(p);
        var b = Sse.LoadVector128(p + area);
        var c = Sse.LoadVector128(p + 2 * area);
        var d = Sse.LoadVector128(p + 3 * area);
        var lo = Sse.UnpackLow(a,b);
        var hi = Sse.UnpackHigh(a,b);
        var l = Sse.UnpackLow(c,d);
        var h = Sse.UnpackHigh(c,d);
        sum += Avx.ConvertToVector256Double(Sse.Shuffle(lo,l,0x44));
        sum += Avx.ConvertToVector256Double(Sse.Shuffle(lo,l,0xee));
        sum += Avx.ConvertToVector256Double(Sse.Shuffle(hi,h,0x44));
        return sum + Avx.ConvertToVector256Double(Sse.Shuffle(hi,h,0xee));
    }
}
'''
    else:
        code+='                double '+', '.join('s%d = 0'%k for k in range(8))+';\n'
        code+='                for (int j = 0; j < area; j++)\n                {\n'
        for k in range(8):code+=f'                    s{k} += p[j + {k} * area];\n'
        code+='                }\n'
        for k in range(8):code+=f'                y[i + {k}] = (float)(s{k} / area);\n'
        code+='            }\n        }\n    }\n}\n'
    (root/tiny/'ChannelMean.cs').write_text(code,encoding='utf8')
    change(root/tiny/'TinyDetectorFp32.cs','        var up =', '''        foreach (int node in new[] { 13, 45, 77, 101, 133 })
            plan.BindRange(node, node, plan.At(node).Shape[1] / 8, ChannelMean.Run);
        var up =''')

if __name__=='__main__':
    for key in sys.argv[1:]:
        assert key in ['ring','mean','vec','mix','base']
        label='f7'+key
        root=clone(label)
        # Use the round-six bindings even after the new kernels are in production.
        path=root/tiny/'TinyDetectorFp32.cs'
        if 'new Sliding(' in path.read_text(encoding='utf8'):
            (root/tiny/'Spatial.cs').write_bytes((Path(__file__).parent/'baseline/Spatial.cs.txt').read_bytes())
            change(path,'new Sliding(Weight(234)','new Spatial(64, Weight(234)')
            change(path, """        foreach (int node in new[] { 13, 45, 77, 101, 133 })
            plan.BindRange(node, node, plan.At(node).Shape[1] / 8, ChannelMean.Run);
""", "")
        if key in ('ring','mix'):ring(root)
        if key in ('mean','vec','mix'):mean(root,key in ('vec','mix'))
        build(root,label)
