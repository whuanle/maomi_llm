using System.Numerics;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Kernels.Scalar;

/// <summary>Bidirectional F32 attention; query segment sees only state (0) and itself.
/// Local layers use reset positions and an inclusive radius of 64. O(tokens) caller-owned scratch.</summary>
public static class SegmentAttention
{
    public static void Execute(ReadOnlySpan<float> q, int qStride, ReadOnlySpan<float> k, int kStride, ReadOnlySpan<float> v, int vStride,
        Span<float> output, Span<float> scratch, int tokens, int heads, int headWidth, ReadOnlySpan<int> positions, ReadOnlySpan<int> segments, bool local, CancellationToken token,
        CpuKernelDispatch? kernels = null, int windowRadius = 64)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(tokens);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(heads);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(headWidth);
        ArgumentOutOfRangeException.ThrowIfNegative(windowRadius);
        if (headWidth > 512) throw new ArgumentOutOfRangeException(nameof(headWidth));
        int width = checked(heads * headWidth);
        if (qStride < width || kStride < width || vStride < width || scratch.Length < tokens ||
            q.Length < (tokens == 0 ? 0 : checked((tokens - 1) * qStride + width)) ||
            k.Length < (tokens == 0 ? 0 : checked((tokens - 1) * kStride + width)) ||
            v.Length < (tokens == 0 ? 0 : checked((tokens - 1) * vStride + width)) || output.Length != checked(tokens * width) ||
            (!positions.IsEmpty && positions.Length != tokens) || (!segments.IsEmpty && segments.Length != tokens) || (local && positions.Length != tokens))
            throw new ArgumentException("Invalid attention extent, stride or layout.");
        if (q.Overlaps(output) || k.Overlaps(output) || v.Overlaps(output) || q.Overlaps(scratch) || k.Overlaps(scratch) || v.Overlaps(scratch) || output.Overlaps(scratch))
            throw new ArgumentException("Attention buffers must not alias output or scratch.");
        token.ThrowIfCancellationRequested();
        if (tokens > 8192) throw new ArgumentOutOfRangeException(nameof(tokens), "Attention primitive is bounded to 8192 rows.");
        Span<int> visible = stackalloc int[tokens]; // <=32 KiB, independent of heads and attention matrix size.
        Span<double> accumulation = stackalloc double[headWidth]; // <=4 KiB; same per-component key order.
        kernels ??= CpuKernelDispatch.Prepare();
        float scale = 1 / MathF.Sqrt(headWidth);
        for (int t = 0; t < tokens; t++)
        {
            int count = 0;
            for (int key = 0; key < tokens; key++)
            {
                if ((key & 255) == 0) token.ThrowIfCancellationRequested();
                if (Allowed(t,key,positions,segments,local,windowRadius)) visible[count++] = key;
            }
            for (int h = 0; h < heads; h++)
            {
                token.ThrowIfCancellationRequested(); var query = q.Slice(t*qStride+h*headWidth,headWidth);
                double max = double.NegativeInfinity;
                for (int index = 0; index < count; index++)
                {
                    if ((index & 31) == 0) token.ThrowIfCancellationRequested();
                    int key = visible[index];
                    scratch[index] = kernels.Dot(query,k.Slice(key*kStride+h*headWidth,headWidth))*scale;
                    max = Math.Max(max,scratch[index]);
                }
                double sum = 0;
                for (int index = 0; index < count; index++)
                {
                    if ((index & 31) == 0) token.ThrowIfCancellationRequested();
                    scratch[index] = (float)Math.Exp(scratch[index]-max); sum += scratch[index];
                }
                accumulation.Clear();
                for (int index = 0; index < count; index++)
                {
                    if ((index & 31) == 0) token.ThrowIfCancellationRequested();
                    double weight = scratch[index]/sum;
                    var values = v.Slice(visible[index]*vStride+h*headWidth,headWidth);
                    int d = 0;
                    if (kernels.Mode == CpuKernelMode.Avx2 && Vector.IsHardwareAccelerated)
                    {
                        var factor = new Vector<double>(weight);
                        for (; d <= headWidth-Vector<float>.Count; d += Vector<float>.Count)
                        {
                            Vector.Widen(new Vector<float>(values[d..]),out Vector<double> lower,out Vector<double> upper);
                            (new Vector<double>(accumulation[d..])+lower*factor).CopyTo(accumulation[d..]);
                            int half = d+Vector<double>.Count;
                            (new Vector<double>(accumulation[half..])+upper*factor).CopyTo(accumulation[half..]);
                        }
                    }
                    for (; d < headWidth; d++) accumulation[d] += weight*values[d];
                }
                for (int d = 0; d < headWidth; d++) output[t*heads*headWidth+h*headWidth+d] = (float)accumulation[d];
            }
        }
        for (int i = 0; i < output.Length; i++)
        { if ((i & 255) == 0) token.ThrowIfCancellationRequested(); if (!float.IsFinite(output[i])) throw new EngineException(EngineError.InvalidModelSchema, "Nonfinite attention result.", "attention"); }
    }
    private static bool Allowed(int query, int key, ReadOnlySpan<int> positions, ReadOnlySpan<int> segments, bool local, int radius)
        => (segments.IsEmpty || segments[key] == 0 || segments[query] == segments[key]) && (!local || Math.Abs((long)positions[query] - positions[key]) <= radius);
}
