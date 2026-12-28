using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Kernels.Scalar;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Translation.Marian;

internal static class MarianBuffers
{
    // One encoder K/V projection, up to 512 rows. Incremental decoding needs
    // at most 5 + 3 * 160 rows for self-attention or 512 + 65001 floats
    // for logits. The two-token diagnostic path fits both bounds.
    internal const int Bytes = 512 * 512 * sizeof(float);
}

internal readonly ref partial struct MarianModel
{
    private readonly InferenceContext context;
    private readonly CpuKernelDispatch kernels;
    private readonly TranslationKvBuffer cross;
    private readonly MarianParallelProjection? parallel;
    private readonly CompactDecoderProjection? packed;
    private readonly ushort[]?[]? packedWeights;
    internal MarianModel(InferenceContext context, CpuKernelDispatch kernels, TranslationKvBuffer cross, MarianParallelProjection? parallel,
        CompactDecoderProjection? packed = null, ushort[]?[]? packedWeights = null)
    {
        this.context = context;
        this.kernels = kernels;
        this.cross = cross;
        this.parallel = parallel;
        this.packed = packed;
        this.packedWeights = packedWeights;
    }
    internal void Encode(Span<byte> arena, ReadOnlySpan<int> ids, ITranslationTrace? trace, CancellationToken ct)
    {
        int n = ids.Length, count = n * 512;
        var work = MemoryMarshal.Cast<byte, float>(arena);
        // The final V slot is unused until the last cross projection has
        // finished reading hidden. Keep it separate from encoder scratch.
        var hidden = cross.Span.Slice(11 * count, count);
        var scratch = cross.Span.Slice(0, 10 * count);
        Embed(ids, 15, 0, hidden, ct); trace?.Values("encoder-embedding-position", hidden);
        for (int layer = 0; layer < 6; layer++)
        {
            int b = 16 + layer * 16;
            Attention(hidden, scratch, b, n, n, -1, -1, ct);
            FeedForward(hidden, scratch, b + 10, n, ct);
            if (layer == 0) trace?.Values("encoder-layer0", hidden);
        }
        trace?.Values("encoder-final", hidden);
        // From here on cross is read-only after each slice is initialized.
        // Transpose once for all decoding steps, including full-prefix tracing.
        var projected = work[..count];
        for (int slot = 0; slot < 12; slot++)
        {
            int weight = 113 + slot / 2 * 26 + 12 + (slot % 2) * 2;
            Affine(weight, weight + 1, hidden, projected, n, 512, 512, ct);
            Heads(projected, cross.Span.Slice(slot * count, count), n, false, ct);
        }
    }
    internal int Decode(Span<byte> arena, int token, int position, int sourceCount, ITranslationTrace? trace, CancellationToken ct,
        MarianVocabularyBatch.Request? vocabulary = null)
    {
        Span<int> id = stackalloc int[1]; id[0] = token;
        var work = MemoryMarshal.Cast<byte, float>(arena);
        var hidden = work[..512];
        var scratch = work[512..];
        Embed(id, 112, position, hidden, ct);
        for (int layer = 0; layer < 6; layer++)
        {
            int b = 113 + layer * 26;
            Attention(hidden, scratch, b, 1, position + 1, 16 + layer * 4, position, ct);
            Attention(hidden, scratch, b + 10, 1, sourceCount, 18 + layer * 4, -1, ct);
            FeedForward(hidden, scratch, b + 20, 1, ct);
        }
        if (position == 0) trace?.Values("decoder-first-hidden", hidden);
        context.Cache.WriteTokenIds(position, id);
        context.Cache.AdvanceTo(position + 1);
        return SelectToken(hidden, scratch, position, trace, vocabulary, ct);
    }

    private int SelectToken(ReadOnlySpan<float> hidden, Span<float> scratch, int position,
        ITranslationTrace? trace, MarianVocabularyBatch.Request? vocabulary, CancellationToken ct)
    {
        if (vocabulary?.TrySubmit(hidden) == true) return MarianVocabularyBatch.Pending;
        var logits = scratch[..65001];
        Affine(14, 13, hidden, logits, 1, 512, 65001, ct);
        if (position < 2) trace?.Values(position == 0 ? "decoder-first-logits" : "decoder-second-logits", logits);
        return BestToken(logits);
    }

    private static int BestToken(ReadOnlySpan<float> logits)
    {
        int best = 0;
        for (int i = 1; i < 65000; i++) if (logits[i] > logits[best]) best = i;
        return best;
    }

    internal int CompleteVocabulary(Span<byte> arena, MarianVocabularyBatch.Request request, CancellationToken ct)
    {
        var batch = request.Owner;
        if (batch.TryJoin(request))
        {
            bool success = false;
            try
            {
                int start = kernels.UsesFma && batch.TryFilter(context, request.Workers, ct)
                    ? MarianVocabularyBatch.Columns : batch.ClaimColumn();
                for (int col = start; col < MarianVocabularyBatch.Columns; col = batch.ClaimColumn())
                {
                    int width = Math.Min(MarianVocabularyBatch.Chunk, MarianVocabularyBatch.Columns - col);
                    var scores = MemoryMarshal.Cast<byte, float>(arena)[..(width * batch.Rows)];
                    Affine(14, 13, batch.Inputs, scores, batch.Rows, 512, width, ct, col);
                    batch.Reduce(col, width, scores);
                }
                success = true;
            }
            catch (EngineException e) when (e.Code == EngineError.InvalidModelSchema)
            {
                // Replay separately to attribute a nonfinite projection to its own row.
            }
            finally { batch.Leave(success); }
        }
        ct.ThrowIfCancellationRequested();
        int result = request.Result;
        if (result != MarianVocabularyBatch.RetryIndividually) return result;
        var logits = MemoryMarshal.Cast<byte, float>(arena)[..65001];
        Affine(14, 13, request.Hidden, logits, 1, 512, 65001, ct);
        return BestToken(logits);
    }
    // Test-only full-prefix path: recomputes self-attention without reading any self KV.
    internal void TraceFullSecondStep(Span<byte> arena, int firstToken, int sourceCount, ITranslationTrace trace, CancellationToken ct)
    {
        Span<int> ids = stackalloc int[] { 65000, firstToken };
        var work = MemoryMarshal.Cast<byte, float>(arena);
        var hidden = work[..1024];
        var scratch = work[1024..];
        Embed(ids, 112, 0, hidden, ct);
        for (int layer = 0; layer < 6; layer++)
        {
            int b = 113 + layer * 26;
            Attention(hidden, scratch, b, 2, 2, -1, -2, ct);
            Attention(hidden, scratch, b + 10, 2, sourceCount, 18 + layer * 4, -1, ct);
            FeedForward(hidden, scratch, b + 20, 2, ct);
        }
        var logits = scratch[..65001]; Affine(14, 13, hidden[512..], logits, 1, 512, 65001, ct);
        trace.Values("decoder-second-full-logits", logits);
    }
    private void Attention(Span<float> hidden, Span<float> scratch, int b, int queries, int keys, int cache, int position, CancellationToken ct)
    {
        int count = queries * 512, keyCount = keys * 512;
        var q = scratch[..count];
        var qh = scratch.Slice(count, count);
        var attended = scratch.Slice(2 * count, count);
        var merged = scratch.Slice(3 * count, count);
        Affine(b, b + 1, hidden, q, queries, 512, 512, ct);
        Heads(q, qh, queries, false, ct);
        Span<float> scores = stackalloc float[512];
        int layer = (cache - 16) / 4;
        if (cache >= 0 && position < 0)
        {
            var kh = cross.Span.Slice(layer * 2 * keyCount, keyCount);
            var vh = cross.Span.Slice((layer * 2 + 1) * keyCount, keyCount);
            DenseHeadAttention.Run(kernels, qh, kh, vh, attended, scores, 8, queries, keys, 64, false, .125f, ct);
        }
        else
        {
            var kv = scratch[(4 * count)..];
            var projected = kv[..keyCount];
            var kh = kv.Slice(keyCount, keyCount);
            var vh = kv.Slice(2 * keyCount, keyCount);
            Affine(b + 2, b + 3, hidden, projected[..count], queries, 512, 512, ct);
            if (position >= 0)
            {
                context.Cache.WriteKeys(layer, position, MemoryMarshal.AsBytes(projected[..count]));
                context.Cache.ReadKeys(layer, 0, MemoryMarshal.AsBytes(projected));
            }
            Heads(projected, kh, keys, false, ct);
            // Attention only reads the head-major copy. Reuse the native
            // layout for V, keeping the transactional cache layout intact.
            Affine(b + 4, b + 5, hidden, projected[..count], queries, 512, 512, ct);
            if (position >= 0)
            {
                context.Cache.WriteValues(layer, position, MemoryMarshal.AsBytes(projected[..count]));
                context.Cache.ReadValues(layer, 0, MemoryMarshal.AsBytes(projected));
            }
            Heads(projected, vh, keys, false, ct);
            DenseHeadAttention.Run(kernels, qh, kh, vh, attended, scores, 8, queries, keys, 64, position == -2, .125f, ct);
        }
        Heads(attended, merged, queries, true, ct);
        // Neither query buffer is live after attention.
        Affine(b + 6, b + 7, merged, q, queries, 512, 512, ct);
        TensorOps.AddResidual(hidden, q, qh, ct);
        Norm(b + 8, b + 9, qh, hidden, queries, ct);
    }
    private void FeedForward(Span<float> hidden, Span<float> scratch, int b, int rows, CancellationToken ct)
    {
        int count = rows * 512;
        var ff = scratch[..(4 * count)];
        var activated = scratch.Slice(4 * count, 4 * count);
        var tmp = scratch.Slice(8 * count, count);
        var residual = scratch.Slice(9 * count, count);
        Affine(b, b + 1, hidden, ff, rows, 512, 2048, ct);
        TransformerKernels.Swish(ff, activated, ct);
        Affine(b + 2, b + 3, activated, tmp, rows, 2048, 512, ct);
        TensorOps.AddResidual(hidden, tmp, residual, ct);
        Norm(b + 4, b + 5, residual, hidden, rows, ct);
    }
    private void Embed(ReadOnlySpan<int> ids, int positions, int position, Span<float> output, CancellationToken ct)
    {
        State s = new() { Math = this, Ids = ids, Output = output, Ct = ct, RowBytes = ((MarianProfile)context.Profile).RowBytes(14), Encoding = ((MarianProfile)context.Profile).Storage(14) };
        context.WithTensorBytes(14, 0, checked(s.RowBytes * 65001), static (bytes, s) =>
        {
            Span<float> block = stackalloc float[32];
            for (int row = 0; row < s.Ids.Length; row++)
            {
                var selected = bytes.Slice(s.Ids[row] * s.RowBytes, s.RowBytes);
                for (int start = 0; start < 512; start += 32)
                {
                    s.Ct.ThrowIfCancellationRequested(); QuantizedKernels.Decode(selected, s.Encoding, start, block);
                    for (int d = 0; d < 32; d++) s.Output[row * 512 + start + d] = block[d] * MathF.Sqrt(512);
                }
            }
        }, s);
        context.WithTensorBytes(positions, position * 512L * 4, ids.Length * 512 * 4, static (bytes, s) =>
        { var p = MemoryMarshal.Cast<byte, float>(bytes); for (int i = 0; i < p.Length; i++) { s.Ct.ThrowIfCancellationRequested(); s.Output[i] += p[i]; } }, s);
    }
    private void Affine(int weight, int bias, ReadOnlySpan<float> input, Span<float> output, int rows, int width, int outputs, CancellationToken ct,
        int startColumn = 0)
    {
        State s = new() { Math = this, Input = input, Output = output, Rows = rows, Width = width, Outputs = outputs, Ct = ct, Encoding = ((MarianProfile)context.Profile).Storage(weight), RowBytes = ((MarianProfile)context.Profile).RowBytes(weight) };
        s.Compact = rows == 1 ? packedWeights?[weight] : null;
        context.WithTensorBytes(weight, (long)startColumn * s.RowBytes, checked(s.RowBytes * outputs), static (bytes, s) =>
        {
            if (s.Compact is { } compact && s.Math.packed is { } projection)
            {
                projection.Project(compact, s.Input, s.Output[..(s.Outputs & ~3)], s.Ct);
                if (s.Outputs % 4 != 0 && !MarianF16.TryProject(s.Math.Kernels, bytes[^(4 * s.RowBytes)..],
                    s.Input, s.Output[^4..], 1, s.Ct))
                    throw new InvalidOperationException("Invalid compact Marian tail.");
                return;
            }
            if (s.Math.parallel?.TryProject(s.Encoding, bytes, s.Input, s.Output, s.Rows, s.RowBytes, s.Ct) == true) return;
            if (s.Encoding == WeightEncoding.F32 &&
                MarianF32.TryProject(s.Math.Kernels, bytes, s.Input, s.Output, s.Rows, s.Ct)) return;
            if (s.Encoding == WeightEncoding.Q8_0 && (s.Rows == 1
                ? MarianQ8.TryProject(s.Math.Kernels, bytes, s.Input, s.Output, s.Ct)
                : MarianQ8.TryEncode(s.Math.Kernels, bytes, s.Input, s.Output, s.Rows, s.Ct))) return;
            if (s.Encoding == WeightEncoding.F16 &&
                MarianF16.TryProject(s.Math.Kernels, bytes, s.Input, s.Output, s.Rows, s.Ct)) return;
            if (MappedLinear.TryEncoded(s.Math.Kernels, s.Encoding, bytes, s.Input, s.Output, s.Rows, s.Ct)) return;
            // Bounded output tiles keep cancellation responsive for the 65K tied head.
            for (int row = 0; row < s.Rows; row += 4)
            for (int col = 0; col < s.Outputs; col += 64)
            {
                s.Ct.ThrowIfCancellationRequested(); int batch = Math.Min(4, s.Rows - row), n = Math.Min(64, s.Outputs - col);
                s.Math.Kernels.Gemm(new EncodedMatrixView(bytes.Slice(col * s.RowBytes, n * s.RowBytes), s.Encoding, n, s.Width, s.RowBytes),
                    new(s.Input[(row * s.Width)..], batch, s.Width, s.Width), new(s.Output[(row * s.Outputs + col)..], batch, n, s.Outputs), s.Ct);
            }
        }, s);
        context.WithTensorBytes(bias, (long)startColumn * 4, outputs * 4, static (bytes, s) =>
        {
            var bias = MemoryMarshal.Cast<byte, float>(bytes);
            bool avx2 = s.Math.Kernels.Mode == CpuKernelMode.Avx2 && Avx2.IsSupported;
            for (int r = 0; r < s.Rows; r++)
            {
                var row = s.Output.Slice(r * s.Outputs, s.Outputs);
                int d = 0;
                if (avx2)
                {
                    for (; d <= row.Length - 8; d += 8)
                    {
                        if ((d & 255) == 0) s.Ct.ThrowIfCancellationRequested();
                        var sum = Vector256.Create(row.Slice(d, 8)) + Vector256.Create(bias.Slice(d, 8));
                        if (Vector256.IsFinite(sum).AsInt32() != Vector256<int>.AllBitsSet)
                            throw new EngineException(EngineError.InvalidModelSchema, "Nonfinite Marian projection or bias.", "tensor");
                        sum.CopyTo(row[d..]);
                    }
                }
                // Validate the scalar tail as well, including padding logit 65000.
                for (; d < row.Length; d++)
                {
                    if ((d & 255) == 0) s.Ct.ThrowIfCancellationRequested();
                    float value = row[d] + bias[d];
                    if (!float.IsFinite(value)) throw new EngineException(EngineError.InvalidModelSchema, "Nonfinite Marian projection or bias.", "tensor");
                    row[d] = value;
                }
            }
        }, s);
    }
    private Maomi.LLM.Runtime.Execution.CpuKernelDispatch Kernels => kernels;
    private void Norm(int gamma, int beta, ReadOnlySpan<float> input, Span<float> output, int rows, CancellationToken ct)
    {
        State s = new() { Math = this, Input = input, Output = output, Rows = rows, Ct = ct, Bias = beta };
        context.WithTensorBytes(gamma, 0, 512 * 4, static (bytes, s) => { s.Gamma = MemoryMarshal.Cast<byte, float>(bytes); s.Math.NormBeta(s); }, s);
    }
    private void NormBeta(State s) => context.WithTensorBytes(s.Bias, 0, 512 * 4, static (bytes, s) =>
        TransformerKernels.LayerNorm(s.Input, s.Gamma, MemoryMarshal.Cast<byte, float>(bytes), s.Output, s.Rows, 512, 1e-5f, s.Ct), s);
    private static void Heads(ReadOnlySpan<float> input, Span<float> output, int n, bool merge, CancellationToken ct)
    {
        for (int h = 0; h < 8; h++) for (int row = 0; row < n; row++)
        { ct.ThrowIfCancellationRequested(); int native = row * 512 + h * 64, head = (h * n + row) * 64; input.Slice(merge ? head : native, 64).CopyTo(output.Slice(merge ? native : head, 64)); }
    }
    internal ref struct State
    {
        internal MarianModel Math; internal ReadOnlySpan<int> Ids;
        internal ushort[]? Compact;
        internal ReadOnlySpan<float> Input, Gamma; internal Span<float> Output;
        internal int Rows, Width, Outputs, RowBytes, Bias; internal WeightEncoding Encoding; internal CancellationToken Ct;
    }
}
