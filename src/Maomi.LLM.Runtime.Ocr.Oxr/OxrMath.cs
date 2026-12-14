using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Kernels.Scalar;

namespace Maomi.LLM.Runtime.Models.Ocr.Oxr;

internal static class OxrMath
{
    internal static void Embedding(InferenceContext context, OxrConstants constants, string tensorName, int row, Span<float> output)
    {
        int slot = constants.Slot(tensorName), size = ElementBytes(context, slot);
        context.WithTensorBytes(slot, checked((long)row * output.Length * size), checked(output.Length * size),
            static (bytes, state) => Decode(bytes, state.Output, state.Size), new DecodeState(output, size));
    }

    internal static void Vector(InferenceContext context, OxrConstants constants, string name, Span<float> output)
        => Embedding(context, constants, name, 0, output);

    private static int ElementBytes(InferenceContext context, int slot) => context.Profile.Tensors[slot].SourceDtype switch
    {
        "BF16" => 2, "F32" => 4,
        _ => throw new EngineException(EngineError.InvalidModelSchema, "OXR requires BF16 or F32 source tensors.", "oxr.dtype")
    };

    private static void Decode(ReadOnlySpan<byte> bytes, Span<float> output, int elementBytes, bool useAvx2 = false)
    {
        if (elementBytes == 4) { MemoryMarshal.Cast<byte, float>(bytes).CopyTo(output); return; }
        ReadOnlySpan<ushort> bf16 = MemoryMarshal.Cast<byte, ushort>(bytes);
        int offset = 0;
        if (useAvx2 && Avx2.IsSupported)
        {
            for (; offset <= output.Length - Vector256<float>.Count; offset += Vector256<float>.Count)
            {
                var encoded = Vector128.Create(bf16.Slice(offset, Vector128<ushort>.Count));
                var expanded = Avx2.ShiftLeftLogical(Avx2.ConvertToVector256Int32(encoded), 16);
                expanded.AsSingle().CopyTo(output[offset..]);
            }
        }
        for (; offset < output.Length; offset++)
            output[offset] = BitConverter.Int32BitsToSingle(bf16[offset] << 16);
    }

    // Safetensors linear weights are row-major [out,in]. Widen at most 64 output rows.
    internal static void Linear(InferenceContext context, OxrProjection kernels, OxrConstants constants,
        string name, ReadOnlySpan<float> input, Span<float> output, int rows, int width, int outputs,
        ref OxrArena arena, CancellationToken ct, int outputStride = 0)
    {
        if (outputStride == 0) outputStride = outputs;
        int mark = arena.Mark, slot = constants.Slot(name), size = ElementBytes(context, slot);
        Span<float> tile = arena.Floats(checked(Math.Min(64, outputs) * width));
        context.WithTensorBytes(slot, 0, checked(outputs * width * size), static (bytes, state) =>
        {
            // During decode each weight is read once. Skip the expanded tile entirely.
            if (state.Rows == 1 && state.Size == 2 && state.Outputs == state.Stride &&
                Maomi.LLM.Runtime.Kernels.MappedLinear.TryBFloat16(state.Kernels.Cpu, bytes, state.Input,
                    state.Output, 1, segmented: false, state.Ct)) return;
            for (int first = 0; first < state.Outputs; first += 64)
            {
                state.Ct.ThrowIfCancellationRequested(); int count = Math.Min(64, state.Outputs - first);
                Span<float> weights = state.Tile[..(count * state.Width)];
                Decode(bytes.Slice(first * state.Width * state.Size, weights.Length * state.Size), weights, state.Size,
                    state.Kernels.Cpu.Mode == CpuKernelMode.Avx2);
                state.Kernels.Gemm(new ReadOnlyMatrixView(weights, count, state.Width, state.Width),
                    new ReadOnlyMatrixView(state.Input, state.Rows, state.Width, state.Width),
                    new MatrixView(state.Output[first..], state.Rows, count, state.Stride), state.Ct);
            }
        }, new LinearState(kernels, input, output, tile, rows, width, outputs, outputStride, size, ct));
        arena.Reset(mark);
    }

    internal static void Affine(InferenceContext context, OxrProjection kernels, OxrConstants constants,
        string prefix, ReadOnlySpan<float> input, Span<float> output, int rows, int width, int outputs,
        ref OxrArena arena, CancellationToken ct)
    {
        Linear(context, kernels, constants, prefix + ".weight", input, output, rows, width, outputs, ref arena, ct);
        int mark = arena.Mark; Span<float> bias = arena.Floats(outputs); Vector(context, constants, prefix + ".bias", bias);
        for (int row = 0; row < rows; row++)
        {
            ct.ThrowIfCancellationRequested(); for (int d = 0; d < outputs; d++) output[row * outputs + d] += bias[d];
        }
        arena.Reset(mark);
    }

    // Input/output may alias; each row's reduction precedes the elementwise writes.
    internal static void Norm(InferenceContext context, OxrConstants constants, string prefix,
        ReadOnlySpan<float> input, Span<float> output, int rows, int width, float epsilon,
        bool rms, ref OxrArena arena, CancellationToken ct, int stride = 0)
    {
        if (stride == 0) stride = width;
        int mark = arena.Mark; Span<float> scale = arena.Floats(width), bias = rms ? default : arena.Floats(width);
        Vector(context, constants, prefix + ".weight", scale);
        if (!rms) Vector(context, constants, prefix + ".bias", bias);
        for (int row = 0; row < rows; row++)
        {
            ct.ThrowIfCancellationRequested(); ReadOnlySpan<float> x = input.Slice(row * stride, width);
            double sum = 0; for (int d = 0; d < width; d++) sum += rms ? (double)x[d] * x[d] : x[d];
            float mean = rms ? 0 : (float)(sum / width); double squares = rms ? sum : 0;
            if (!rms) for (int d = 0; d < width; d++) { double delta = (double)x[d] - mean; squares += delta * delta; }
            float inverse = 1f / MathF.Sqrt((float)(squares / width) + epsilon);
            for (int d = 0; d < width; d++) output[row * stride + d] = ((x[d] - mean) * inverse) * scale[d] + (rms ? 0 : bias[d]);
        }
        arena.Reset(mark);
    }

    internal static void Add(Span<float> residual, ReadOnlySpan<float> branch, CancellationToken ct)
    {
        for (int i = 0; i < residual.Length; i++) { if ((i & 4095) == 0) ct.ThrowIfCancellationRequested(); residual[i] += branch[i]; }
    }

    internal static void Softmax(Span<float> row)
    {
        float maximum = float.NegativeInfinity; foreach (float value in row) maximum = MathF.Max(maximum, value);
        double sum = 0;
        for (int i = 0; i < row.Length; i++) { row[i] = MathF.Exp(row[i] - maximum); sum += row[i]; }
        float denominator = (float)sum; for (int i = 0; i < row.Length; i++) row[i] /= denominator;
    }

    internal static void Attention(OxrProjection kernels, ReadOnlySpan<float> q, ReadOnlySpan<float> k,
        ReadOnlySpan<float> v, Span<float> output, int queryCount, int keyCount, int queryHeads,
        int kvHeads, int headDim, int baseOffset, bool causal, ref OxrArena arena, CancellationToken ct)
    {
        int mark = arena.Mark, qWidth = queryHeads * headDim, kvWidth = kvHeads * headDim;
        // Use complete three-row AVX tiles for both score and value products.
        int tileRows = kernels.Cpu.UsesFma ? 12 : 8;
        Span<float> scores = arena.Floats(tileRows * keyCount), transposedV = arena.Floats(headDim * keyCount);
        float scale = 1f / MathF.Sqrt(headDim);
        for (int head = 0; head < queryHeads; head++)
        {
            ct.ThrowIfCancellationRequested(); int kvHead = head / (queryHeads / kvHeads);
            for (int d = 0; d < headDim; d++) for (int token = 0; token < keyCount; token++)
                transposedV[d * keyCount + token] = v[token * kvWidth + kvHead * headDim + d];
            for (int first = 0; first < queryCount; first += tileRows)
            {
                ct.ThrowIfCancellationRequested(); int count = Math.Min(tileRows, queryCount - first);
                kernels.Gemm(new ReadOnlyMatrixView(k[(kvHead * headDim)..], keyCount, headDim, kvWidth),
                    new ReadOnlyMatrixView(q[(first * qWidth + head * headDim)..], count, headDim, qWidth),
                    new MatrixView(scores, count, keyCount, keyCount), ct);
                for (int row = 0; row < count; row++)
                {
                    Span<float> s = scores.Slice(row * keyCount, keyCount);
                    for (int token = 0; token < keyCount; token++) s[token] = causal && token > baseOffset + first + row ? float.NegativeInfinity : s[token] * scale;
                    Softmax(s);
                }
                kernels.Gemm(new ReadOnlyMatrixView(transposedV, headDim, keyCount, keyCount),
                    new ReadOnlyMatrixView(scores, count, keyCount, keyCount),
                    new MatrixView(output[(first * qWidth + head * headDim)..], count, headDim, qWidth), ct);
            }
        }
        arena.Reset(mark);
    }

    internal static void SoftVisualEmbeddings(InferenceContext context, OxrProjection kernels, OxrConstants constants,
        ReadOnlySpan<float> probabilities, Span<float> output, int atoms, ref OxrArena arena, CancellationToken ct)
    {
        int mark = arena.Mark, slot = constants.Slot("vte.weight"), size = ElementBytes(context, slot);
        const int tileRows = 1024, width = 1024, vocab = 65536;
        Span<float> transposed = arena.Floats(width * tileRows), partial = arena.Floats(atoms * width);
        output.Clear();
        context.WithTensorBytes(slot, 0, checked(vocab * width * size), static (bytes, state) =>
        {
            for (int first = 0; first < vocab; first += tileRows)
            {
                state.Ct.ThrowIfCancellationRequested();
                ReadOnlySpan<byte> source = bytes.Slice(first * width * state.Size, tileRows * width * state.Size);
                if (state.Size == 2)
                {
                    ReadOnlySpan<ushort> encoded = MemoryMarshal.Cast<byte, ushort>(source);
                    for (int row = 0; row < tileRows; row++) for (int d = 0; d < width; d++)
                        state.Tile[d * tileRows + row] = BitConverter.Int32BitsToSingle(encoded[row * width + d] << 16);
                }
                else
                {
                    ReadOnlySpan<float> encoded = MemoryMarshal.Cast<byte, float>(source);
                    for (int row = 0; row < tileRows; row++) for (int d = 0; d < width; d++) state.Tile[d * tileRows + row] = encoded[row * width + d];
                }
                state.Kernels.Gemm(new ReadOnlyMatrixView(state.Tile, width, tileRows, tileRows),
                    new ReadOnlyMatrixView(state.Input[first..], state.Rows, tileRows, vocab),
                    new MatrixView(state.Partial, state.Rows, width, width), state.Ct);
                Add(state.Output, state.Partial, state.Ct);
            }
        }, new VisualState(kernels, probabilities, output, transposed, partial, atoms, size, ct));
        arena.Reset(mark);
    }

    internal readonly ref struct DecodeState(Span<float> output, int size)
    { internal readonly Span<float> Output = output; internal readonly int Size = size; }
    internal readonly ref struct LinearState(OxrProjection kernels, ReadOnlySpan<float> input, Span<float> output,
        Span<float> tile, int rows, int width, int outputs, int stride, int size, CancellationToken ct)
    {
        internal readonly OxrProjection Kernels = kernels;
        internal readonly ReadOnlySpan<float> Input = input;
        internal readonly Span<float> Output = output, Tile = tile;
        internal readonly int Rows = rows, Width = width, Outputs = outputs, Stride = stride, Size = size;
        internal readonly CancellationToken Ct = ct;
    }
    internal readonly ref struct VisualState(OxrProjection kernels, ReadOnlySpan<float> input, Span<float> output,
        Span<float> tile, Span<float> partial, int rows, int size, CancellationToken ct)
    {
        internal readonly OxrProjection Kernels = kernels;
        internal readonly ReadOnlySpan<float> Input = input;
        internal readonly Span<float> Output = output, Tile = tile, Partial = partial;
        internal readonly int Rows = rows, Size = size;
        internal readonly CancellationToken Ct = ct;
    }
}
