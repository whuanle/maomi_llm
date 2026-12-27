using System.Runtime.InteropServices;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Kernels.Scalar;
using Maomi.LLM.Runtime.Memory;

namespace Maomi.LLM.Runtime.Models.Embedding;

internal static class BertWorkspace
{
    internal const int Panel = 4;
    internal const int DecodeSlot = 13;

    internal static uint[] ContinuationPairs(IEnumerable<string> vocabulary)
    {
        var pairs = new uint[26];
        foreach (string piece in vocabulary)
        {
            if (piece is ['#', '#', >= 'a' and <= 'z', >= 'a' and <= 'z'])
                pairs[piece[2] - 'a'] |= 1u << (piece[3] - 'a');
        }
        return pairs;
    }

    // Latin through Extended-A, basic Han and common CJK punctuation yield
    // at most one WordPiece per character after lowercasing and accent removal.
    // Include both special tokens and the role prefix in the admission bound.
    // Other scripts may expand during normalization and use the full plan.
    internal static int TokenUpperBound(string input, string prefix, int capacity, uint[]? pairs = null)
    {
        ArgumentNullException.ThrowIfNull(input);
        // A UTF-16 code unit needs at least one UTF-8 byte. Inputs beyond
        // the 64 KiB limit fail validation before any matrix is used.
        if (input.Length > 65536) return 2;
        int count = 2;
        return Count(prefix, pairs, capacity, ref count) && Count(input, pairs, capacity, ref count)
            ? count : int.MaxValue;

        static bool Count(string text, uint[]? pairs, int capacity, ref int count)
        {
            for (int i = 0; i < text.Length; i++)
            {
                char c = text[i];
                // Both tokenizer paths drop ASCII controls and split at whitespace.
                if (c <= ' ') continue;
                if (++count > capacity) return false;
                if (c > '\u017f' && c is not (>= '\u4e00' and <= '\u9fff' or
                    >= '\u3000' and <= '\u303f' or >= '\uff01' and <= '\uff60'))
                    return false;
                // Inside an ASCII word, a known ##xy permits at most one token
                // start across x and y: a greedy match at x must consume both.
                // Charge one for the pair and never use either letter again.
                if (pairs != null && i > 0 && i + 1 < text.Length &&
                    char.IsAsciiLetter(text[i - 1]) && char.IsAsciiLetter(c) && char.IsAsciiLetter(text[i + 1]) &&
                    (pairs[char.ToLowerInvariant(c) - 'a'] & (1u << (char.ToLowerInvariant(text[i + 1]) - 'a'))) != 0)
                    i++;
            }
            return true;
        }
    }

    // Avoid false sharing where adjacent 16-channel tiles are written by
    // different workers. Only use slack within this buffer's own lifetime.
    internal static unsafe Span<float> ProjectionBuffer(Span<byte> arena, ExecutionPlan plan, int slot, int count)
    {
        var buffer = plan.Buffers[slot];
        var bytes = arena.Slice(buffer.Offset, buffer.Lifetime.ByteLength);
        int length = checked(count * sizeof(float));
        fixed (byte* start = bytes)
        {
            int padding = (int)((64 - ((nuint)start & 63)) & 63);
            return MemoryMarshal.Cast<byte, float>(bytes.Slice(bytes.Length - length >= padding ? padding : 0, length));
        }
    }

    internal static ExecutionPlan Plan(int tokens, int width, int intermediate, int tokenCapacity = 0)
    {
        int h = checked(tokens * width), f = checked(tokens * intermediate);
        static BufferLifetime Slot(string name, int elements, int first, int last)
            => new(name, checked(elements * sizeof(float)), 64, first, last);
        // One layer repeats phases 2..8. Embedding borrows Q and K before
        // the first projection. Phases 3..5 run in sentence order: attention
        // and merge may overwrite consumed Q/K rows, including when compacting
        // CLS toward the front. Scores always start at row zero, so keep them
        // outside all sentence slices. Place the projection and decode buffers
        // first to leave a contiguous four-width gap for the FFN.
        return BufferLifetimePlanner.Plan(
            ["tokenize", "embedding", "qkv", "split", "attention", "merge", "output", "norm", "ffn", "pool"],
            [
                Slot("hidden", h, 1, 9), Slot("tmp", h, 6, 8), Slot("residual", h, 7, 8),
                Slot("q", h, 1, 3), Slot("k", h, 1, 3), Slot("v", h, 2, 3),
                Slot("qh", h, 3, 4), Slot("kh", h, 3, 4), Slot("vh", h, 3, 4),
                Slot("ah", h, 4, 5), Slot("merged", h, 5, 6), Slot("projection", h, 0, 8),
                Slot("ff", f, 8, 8), Slot("decode", Panel * intermediate, 0, 8),
                Slot("scores", tokens, 0, 4), Slot("tokens", Math.Max(tokens, tokenCapacity), 0, 1), Slot("pooled", width, 9, 9)
            ]);
    }

    // After the projection releases the decode panel, borrow it for bias
    // addition and put the activated values back into the same FFN rows.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Activate(CpuKernelDispatch cpu, Span<float> ff, ReadOnlySpan<float> bias,
        Span<float> panel, int rows, CancellationToken ct, bool fastGelu = false)
    {
        int width = bias.Length;
        if (width == 0 || rows < 1 || ff.Length != (long)rows * width ||
            panel.Length < (long)Math.Min(rows, Panel) * width ||
            ff.Overlaps(panel) || bias.Overlaps(panel) || bias.Overlaps(ff))
            throw new ArgumentException("Invalid FFN activation storage.");
        if (fastGelu && width % 8 == 0)
        {
            for (int r = 0; r < rows; r++)
            {
                var row = ff.Slice(r * width, width);
                // A non-finite sum must raise the original bias-add diagnostic.
                if (!BertFloatMath.TryActivate(row, bias, ct))
                    TensorOps.AddBiasRows(row, bias, panel[..width], 1, width, ct);
            }
            ct.ThrowIfCancellationRequested();
            return;
        }
        for (int r = 0; r < rows; r += Panel)
        {
            int count = Math.Min(rows - r, Panel);
            var values = ff.Slice(r * width, count * width);
            var tmp = panel[..values.Length];
            AddBias(cpu, values, bias, tmp, count, ct);
            if (fastGelu) BertFloatMath.Gelu(tmp, values, ct);
            else TransformerKernels.GeluErf(tmp, values, ct);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void AddBias(CpuKernelDispatch cpu, ReadOnlySpan<float> input, ReadOnlySpan<float> bias,
        Span<float> output, int rows, CancellationToken ct)
    {
        int width = bias.Length;
        if (cpu.Mode != CpuKernelMode.Avx2 || !Avx2.IsSupported || width % 8 != 0 ||
            input.Length != (long)rows * width || output.Length != input.Length ||
            input.Overlaps(output) || bias.Overlaps(output))
        {
            TensorOps.AddBiasRows(input, bias, output, rows, width, ct);
            return;
        }
        for (int r = 0; r < rows; r++)
        {
            ct.ThrowIfCancellationRequested();
            for (int k = 0; k < width; k += 8)
            {
                int i = r * width + k;
                var sum = Vector256.Create(input.Slice(i, 8)) + Vector256.Create(bias.Slice(k, 8));
                if (Vector256.IsFinite(sum).AsInt32() != Vector256<int>.AllBitsSet)
                {
                    // Replay for the original invalid-input versus overflow diagnostics.
                    TensorOps.AddBiasRows(input, bias, output, rows, width, ct);
                    return;
                }
                sum.CopyTo(output[i..]);
            }
        }
        ct.ThrowIfCancellationRequested();
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Residual(ReadOnlySpan<float> left, ReadOnlySpan<float> right, Span<float> output,
        CancellationToken ct, bool fast)
    {
        if (fast)
        {
            for (int i = 0; i < output.Length; i += 8)
            {
                if ((i & 1023) == 0) ct.ThrowIfCancellationRequested();
                var sum = Vector256.Create(left.Slice(i, 8)) + Vector256.Create(right.Slice(i, 8));
                if (!Vector256.LessThanOrEqualAll(Vector256.Abs(sum), Vector256.Create(float.MaxValue)))
                {
                    TensorOps.AddResidual(left, right, output, ct);
                    return;
                }
                sum.CopyTo(output[i..]);
            }
        }
        else TensorOps.AddResidual(left, right, output, ct);
    }

    // Preserve double reductions even in fast mode. Every approved hidden
    // size is a multiple of 32 and gamma/beta are read-only for the call.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void LayerNorm(bool fast, ReadOnlySpan<float> input, ReadOnlySpan<float> gamma,
        ReadOnlySpan<float> beta, Span<float> output, int rows, int width, float epsilon, CancellationToken ct)
    {
        if (!fast)
        {
            TransformerKernels.LayerNorm(input, gamma, beta, output, rows, width, epsilon, ct);
            return;
        }
        for (int r = 0; r < rows; r++)
        {
            ct.ThrowIfCancellationRequested();
            var row = input.Slice(r * width, width);
            Vector256<double> sum = default, variance = default;
            for (int d = 0; d < width; d += 4)
                sum += Avx.ConvertToVector256Double(Vector128.Create(row.Slice(d, 4)));
            var mean = Vector256.Create(Vector256.Sum(sum) / width);
            for (int d = 0; d < width; d += 4)
            {
                var delta = Avx.ConvertToVector256Double(Vector128.Create(row.Slice(d, 4))) - mean;
                variance = Fma.MultiplyAdd(delta, delta, variance);
            }
            var inverse = Vector256.Create(1 / Math.Sqrt(Vector256.Sum(variance) / width + epsilon));
            for (int d = 0; d < width; d += 4)
            {
                var delta = Avx.ConvertToVector256Double(Vector128.Create(row.Slice(d, 4))) - mean;
                var g = Avx.ConvertToVector256Double(Vector128.Create(gamma.Slice(d, 4)));
                var b = Avx.ConvertToVector256Double(Vector128.Create(beta.Slice(d, 4)));
                var result = Avx.ConvertToVector128Single(Fma.MultiplyAdd(delta * inverse, g, b));
                if (!Vector128.LessThanOrEqualAll(Vector128.Abs(result), Vector128.Create(float.MaxValue)))
                {
                    TransformerKernels.LayerNorm(input, gamma, beta, output, rows, width, epsilon, ct);
                    return;
                }
                result.CopyTo(output[(r * width + d)..]);
            }
        }
    }

    internal static void Project(CpuKernelDispatch cpu, ReadOnlySpan<byte> bytes, WeightEncoding encoding,
        ReadOnlySpan<float> input, Span<float> output, Span<float> tile, int rows, int width,
        int outputs, int rowBytes, CancellationToken ct, int stride = 0)
    {
        if (stride == 0) stride = outputs;
        if (encoding == WeightEncoding.F32)
        {
            EmbeddingProjection.Project(cpu, MemoryMarshal.Cast<byte, float>(bytes), input, output, rows, width, stride, 0, outputs, ct, encoder: true);
            return;
        }
        // Both frozen families guarantee multiples of 32. Decode each learned
        // weight once per call, retaining at most Panel rows in the admitted arena.
        for (int col = 0; col < outputs; col += Panel)
        {
            int count = Math.Min(Panel, outputs - col);
            var decoded = tile[..(count * width)];
            if (encoding == WeightEncoding.Q8_0)
                CpuWeightTiles.DecodeQ8(cpu, bytes.Slice(col * rowBytes, count * rowBytes), decoded, ct);
            else if (encoding == WeightEncoding.F16)
            {
                ct.ThrowIfCancellationRequested();
                ExpandHalf(MemoryMarshal.Cast<byte, ushort>(bytes.Slice(col * rowBytes, count * rowBytes)),
                    decoded, cpu.Mode == CpuKernelMode.Avx2);
            }
            else
            {
                for (int i = 0; i < count; i++)
                {
                    ct.ThrowIfCancellationRequested();
                    var row = bytes.Slice((col + i) * rowBytes, rowBytes);
                    var dst = decoded.Slice(i * width, width);
                    for (int k = 0; k < width; k += 32)
                        QuantizedKernels.Decode(row, encoding, k, dst.Slice(k, 32));
                }
            }
            EmbeddingProjection.Project(cpu, decoded, input, output, rows, width, stride, col, count, ct, encoder: true);
        }
    }

    // Packing FP16 weights expands the entire matrix on the first inference.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void ExpandHalf(ReadOnlySpan<ushort> source, Span<float> destination, bool vectorize)
    {
        if (source.Length != destination.Length) throw new ArgumentException("Inconsistent half row.");
        int k = 0;
        if (vectorize && Avx2.IsSupported)
        {
            for (; k <= source.Length - 8; k += 8)
            {
                var bits = Avx2.ConvertToVector256Int32(Vector128.Create(source.Slice(k, 8)));
                var sign = (bits & Vector256.Create(0x8000)) << 16;
                var magnitude = bits & Vector256.Create(0x7fff);
                var normal = (magnitude << 13) + Vector256.Create(0x38000000);
                // Subnormals (and zero) are unsigned integer multiples of 2^-24.
                var small = Vector256.ConvertToSingle(magnitude) * (1f / 16777216);
                var value = Vector256.ConditionalSelect(Vector256.LessThan(magnitude, Vector256.Create(1024)),
                    small.AsInt32(), normal);
                var special = Vector256.GreaterThan(magnitude, Vector256.Create(0x7bff));
                if (special != Vector256<int>.Zero)
                {
                    // Use the runtime's NaN payload and infinity semantics.
                    for (int i = 0; i < 8; i++) destination[k+i] = (float)BitConverter.UInt16BitsToHalf(source[k+i]);
                }
                else (value | sign).AsSingle().CopyTo(destination[k..]);
            }
        }
        for (; k < source.Length; k++) destination[k] = (float)BitConverter.UInt16BitsToHalf(source[k]);
    }
}
