using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV6.Tiny.Det.Fp32;

// ReduceMean over H,W uses double accumulation. Each SIMD lane sums a
// different channel in the same pixel order as the scalar ONNX executor.
internal static class ChannelMean
{
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static unsafe void Run(ReadOnlySpan<float> x, Span<float> y, int start, int end, CancellationToken ct)
    {
        if (y.IsEmpty || x.IsEmpty) throw new ArgumentException("Empty channel reduction.");
        int area = x.Length / y.Length;
        if (area % 4 != 0 || x.Length != area * y.Length || start < 0 || start >= end || end > y.Length / 8)
            throw new ArgumentException("Unexpected channel reduction.");
        fixed (float* src = x)
        {
            for (int i = start * 8; i < end * 8; i += 8)
            {
                ct.ThrowIfCancellationRequested();
                float* p = src + i * area;
                var a = Vector256<double>.Zero;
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
        // Transpose four pixels from each of four NCHW planes.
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

    // GlobalAveragePool accumulates in float, unlike the double ReduceMean.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static unsafe void Average(ReadOnlySpan<float> x, Span<float> y, int start, int end, CancellationToken ct)
    {
        if (y.IsEmpty || x.IsEmpty) throw new ArgumentException("Empty channel reduction.");
        int area = x.Length / y.Length;
        if (area % 4 != 0 || x.Length != area * y.Length || start < 0 || start >= end || end > y.Length / 8)
            throw new ArgumentException("Unexpected channel reduction.");
        fixed (float* src = x)
        {
            for (int i = start * 8; i < end * 8; i += 8)
            {
                ct.ThrowIfCancellationRequested();
                float* p = src + i * area;
                var a = Vector128<float>.Zero;
                var b = Vector128<float>.Zero;
                for (int j = 0; j < area; j += 4)
                {
                    a = SumFloat(a, p + j, area);
                    b = SumFloat(b, p + j + 4 * area, area);
                }
                (a / Vector128.Create((float)area)).CopyTo(y.Slice(i, 4));
                (b / Vector128.Create((float)area)).CopyTo(y.Slice(i + 4, 4));
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe Vector128<float> SumFloat(Vector128<float> sum, float* p, int area)
    {
        // Transpose four pixels from each of four NCHW planes.
        var a = Sse.LoadVector128(p);
        var b = Sse.LoadVector128(p + area);
        var c = Sse.LoadVector128(p + 2 * area);
        var d = Sse.LoadVector128(p + 3 * area);
        var lo = Sse.UnpackLow(a,b);
        var hi = Sse.UnpackHigh(a,b);
        var l = Sse.UnpackLow(c,d);
        var h = Sse.UnpackHigh(c,d);
        sum += Sse.Shuffle(lo,l,0x44);
        sum += Sse.Shuffle(lo,l,0xee);
        sum += Sse.Shuffle(hi,h,0x44);
        return sum + Sse.Shuffle(hi,h,0xee);
    }
}
