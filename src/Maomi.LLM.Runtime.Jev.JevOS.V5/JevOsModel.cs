using System.Runtime.CompilerServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Kernels.Scalar;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Inference;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Jev.JevOS.V5;

internal readonly ref struct JevOsModel(InferenceContext scope, CpuKernelDispatch kernels, JevOsParallelProjection? parallel)
{
    private readonly InferenceContext context = scope;
    private const int H = JevOsProfile.Hidden, D = JevOsProfile.HeadWidth;
    internal JevOsResult Forward(JevOsConstants constants, Span<byte> arena, ReadOnlySpan<int> ids, bool diagnostics, JevOsPrefix? prefix, CancellationToken ct,
        ReadOnlySpan<int> lengths = default, Span<JevOsResult> results = default)
    {
        var int8 = constants.Int8;
        var result = ForwardCore(constants, arena, ids, diagnostics, prefix, ct, lengths, results, int8);
        if (int8 == null) return result;

        // Quantization noise can change a binary decision close to the boundary.
        // Replay only the uncertain prompts, without reusing any INT8 prefix state.
        if (lengths.IsEmpty)
        {
            if (!NeedsReplay(result)) return result;
            ct.ThrowIfCancellationRequested();
            return ForwardCore(constants, arena, ids, diagnostics, null, ct, default, default, null);
        }
        int offset = 0;
        for (int i = 0; i < lengths.Length; i++)
        {
            if (NeedsReplay(results[i]))
            {
                ct.ThrowIfCancellationRequested();
                results[i] = ForwardCore(constants, arena, ids.Slice(offset, lengths[i]), false, null, ct,
                    default, default, null);
            }
            offset += lengths[i];
        }
        return results[0];
    }

    private static bool NeedsReplay(JevOsResult result) => result.YesProbability is >= 0.44 and <= 0.56;

    private JevOsResult ForwardCore(JevOsConstants constants, Span<byte> arena, ReadOnlySpan<int> ids, bool diagnostics,
        JevOsPrefix? prefix, CancellationToken ct, ReadOnlySpan<int> lengths, Span<JevOsResult> results,
        JevOsPackedWeights? int8)
    {
        if (ids.Length is < 1 or > JevOsRuntime.MaximumPromptTokens) throw new EngineException(EngineError.InputLimitExceeded, "Prompt must contain 1..512 tokens.", "tokens");
        for (int i = 0; i < ids.Length; i++) if ((uint)ids[i] >= JevOsProfile.Vocab) throw new ArgumentOutOfRangeException(nameof(ids));
        int total = ids.Length, past = prefix is { Ready: true } ? prefix.Count : 0;
        // Cached activations belong to this model's selected precision. A full
        // precision replay must recompute the entire input, including its header.
        int header = ReferenceEquals(int8, constants.Int8) && !diagnostics && prefix == null && lengths.IsEmpty && kernels.Mode == CpuKernelMode.Avx2 && kernels.UsesFma
            ? constants.MatchHeader(ids) : 0;
        float[]? prepared = header == 0 ? null : constants.HeaderInputs;
        float[]? preparing = header > 0 && prepared == null ? new float[JevOsConstants.HeaderFloats] : null;
        int skip = prepared == null ? 0 : header;
        int n = total - past;
        int active = n - skip;
        if (!lengths.IsEmpty)
        {
            int sum = 0;
            foreach (int length in lengths)
            {
                if (length is < 1 or > JevOsRuntime.MaximumPromptTokens) throw new ArgumentOutOfRangeException(nameof(lengths));
                sum += length;
            }
            if (sum != total || lengths.Length > 3 || results.Length != lengths.Length || diagnostics || prefix != null)
                throw new ArgumentException("Invalid packed JevOS layout.");
        }
        using var placement = new PerformanceCoreScope();
        arena = JevOsBuffers.Align(arena, total);
        var hidden = JevOsBuffers.At(arena, 0, total, active);
        var weightTile = JevOsBuffers.WeightTile(arena);
        var profile = (JevOsProfile)context.Profile;
        int embeddingRow = profile.RowBytes(0);
        for (int i = 0; i < active; i++)
        {
            ct.ThrowIfCancellationRequested();
            context.WithTensorBytes(0, (long)ids[past + skip + i] * embeddingRow, embeddingRow, static (data, state) =>
                JevOsQ8.Decode(state.Kernels, data, state.Output, state.Token),
                new Head(kernels, default, hidden.Slice(i * H, H), embeddingRow, ct));
        }
        Dictionary<string, IReadOnlyList<float>>? traces = diagnostics ? new(StringComparer.Ordinal) : null;
        if (traces is not null) { traces.Add("embedding-first", Array.AsReadOnly(hidden[..H].ToArray())); traces.Add("embedding-last", Array.AsReadOnly(hidden[^H..].ToArray())); }
        for (int layer = 0; layer < JevOsProfile.Layers; layer++)
        {
            ct.ThrowIfCancellationRequested();
            int b = 3 + layer * 9;
            // The final layer keeps one query and residual per prompt, plus all K/V rows.
            bool lastLayer = layer == JevOsProfile.Layers - 1;
            int queries = lastLayer ? Math.Max(1, lengths.Length) : active;
            var normalized = JevOsBuffers.At(arena, 1, total, n);
            Rms(hidden, constants.Norms.AsSpan((1 + 2 * layer) * H, H), normalized[(skip * H)..], active, ct);
            // K and V are projected from all rows on every call. Only the
            // fixed header's Q, attention output and FFN can be omitted.
            if (prepared != null) prepared.AsSpan(layer * header * H, header * H).CopyTo(normalized);
            if (preparing != null) normalized[..(header * H)].CopyTo(preparing.AsSpan(layer * header * H));
            var q = JevOsBuffers.At(arena, 2, total, queries);
            var k = JevOsBuffers.At(arena, 3, total, n);
            var v = JevOsBuffers.At(arena, 4, total, n);
            if (lastLayer && !lengths.IsEmpty)
            {
                // The merged attention buffer is unused until Q has been projected.
                var tail = JevOsBuffers.At(arena, 9, total, queries)[..(queries * H)];
                int end = 0;
                for (int i = 0; i < queries; i++)
                {
                    end += lengths[i];
                    normalized.Slice((end - 1) * H, H).CopyTo(tail.Slice(i * H, H));
                    // Destination row i never lies beyond its source row.
                    hidden.Slice((end - 1) * H, H).CopyTo(hidden.Slice(i * H, H));
                }
                Project(b + 1, tail, q, queries, weightTile, ct);
            }
            else if (int8 != null && !lastLayer)
            {
                // K/V still require the original input. Borrow the idle query head buffer.
                var encoded = JevOsActivations.Encode(normalized[^(queries * H)..], JevOsBuffers.At(arena, 5, total, queries), ct);
                ProjectInt8(int8, b + 1, encoded, q, queries, ct);
            }
            else Project(b + 1, normalized[^(queries * H)..], q, queries, weightTile, ct);
            Project(b + 2, normalized, k, n, weightTile, ct);
            Project(b + 3, normalized, v, n, weightTile, ct);
            var qh = JevOsBuffers.At(arena, 5, total, queries);
            var kh = JevOsBuffers.At(arena, 6, total, total);
            var vh = JevOsBuffers.At(arena, 7, total, total);
            var attended = JevOsBuffers.At(arena, 8, total, queries);
            var merged = JevOsBuffers.At(arena, 9, total, queries);
            var scores = JevOsBuffers.Scores(arena, total);
            if (lengths.IsEmpty)
                Attend(q, k, v, qh, kh, vh, attended, merged, scores, queries, n, total, layer, constants, prefix, ct);
            else
            {
                // Shared projections are token-major. Reorder heads independently
                // inside each prompt so RoPE and the causal mask restart at zero.
                int qStart = 0, kvStart = 0;
                foreach (int length in lengths)
                {
                    int count = lastLayer ? 1 : length;
                    int qSize = count * JevOsProfile.Heads * D;
                    int kvSize = length * JevOsProfile.KvHeads * D;
                    Attend(q.Slice(qStart, qSize), k.Slice(kvStart, kvSize), v.Slice(kvStart, kvSize),
                        qh.Slice(qStart, qSize), kh.Slice(kvStart, kvSize), vh.Slice(kvStart, kvSize),
                        attended.Slice(qStart, qSize), merged.Slice(qStart, qSize), scores[..length],
                        count, length, length, layer, constants, null, ct);
                    qStart += qSize;
                    kvStart += kvSize;
                }
            }
            var projected = JevOsBuffers.At(arena, 10, total, queries);
            var residual = lengths.IsEmpty ? hidden[^(queries * H)..] : hidden[..(queries * H)];
            if (int8 != null && !lastLayer)
                ProjectInt8(int8, b + 4, JevOsActivations.Encode(merged, attended, ct), projected, queries, ct);
            else
                Project(b + 4, merged, projected, queries, weightTile, ct);
            Add(residual, projected, ct);
            normalized = normalized[..(queries * H)];
            Rms(residual, constants.Norms.AsSpan((2 + 2 * layer) * H, H), normalized, queries, ct);
            var gate = JevOsBuffers.At(arena, 11, total, queries);
            if (int8 != null && !lastLayer)
            {
                var encoded = JevOsActivations.Encode(normalized, normalized, ct);
                ProjectInt8(int8, b + 6, encoded, gate, queries, ct);
                ProjectInt8(int8, b + 7, encoded, gate, queries, ct, foldGate: true);
                ProjectInt8(int8, b + 8, JevOsActivations.Encode(gate, gate, ct), projected, queries, ct);
            }
            else
            {
                Project(b + 6, normalized, gate, queries, weightTile, ct);
                Project(b + 7, normalized, gate, queries, weightTile, ct, foldGate: true);
                Project(b + 8, gate, projected, queries, weightTile, ct);
            }
            Add(residual, projected, ct);
            if (layer == 0 && traces is not null) { traces.Add("block0-first", Array.AsReadOnly(hidden[..H].ToArray())); traces.Add("block0-last", Array.AsReadOnly(hidden[^H..].ToArray())); }
        }
        if (lengths.IsEmpty)
        {
            var result = Classify(hidden[^H..], total, constants, traces, ct);
            if (preparing != null) constants.PublishHeader(preparing);
            return result;
        }
        for (int i = 0; i < lengths.Length; i++)
            results[i] = Classify(hidden.Slice(i * H, H), lengths[i], constants, null, ct);
        return results[0];
    }

    private void Attend(ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> v,
        Span<float> qh, Span<float> kh, Span<float> vh, Span<float> attended, Span<float> merged, Span<float> scores,
        int queries, int n, int total, int layer, JevOsConstants constants, JevOsPrefix? prefix, CancellationToken ct)
    {
        int past = total - n;
        RopeAndHeads(q, qh, queries, queries, total - queries, JevOsProfile.Heads, constants, true, ct);
        RopeAndHeads(k, kh, n, total, past, JevOsProfile.KvHeads, constants, true, ct);
        RopeAndHeads(v, vh, n, total, past, JevOsProfile.KvHeads, constants, false, ct);
        prefix?.Transfer(layer, total, kh, vh);
        bool packed = queries >= 12 && kernels.Mode == CpuKernelMode.Avx2 && Avx2.IsSupported;
        if (packed)
        {
            Finite(qh, ct); Finite(kh, ct); Finite(vh, ct);
            JevHeadAttention.Pack(kh, total, ct);
        }
        if (packed && queries >= 64 && kernels.UsesFma && Fma.IsSupported)
        {
            if (parallel is null) JevOsAttentionWorkers.RunSerial(qh, kh, vh, attended, queries, total, ct);
            else parallel.Attention.Run(qh, kh, vh, attended, queries, total, ct);
        }
        else if (!packed || parallel?.Work.TryAttention(qh, kh, vh, attended, queries, total, ct) != true)
            JevHeadWork.Attention(kernels, qh, kh, vh, attended, scores, queries, total, 0, JevOsProfile.Heads, packed, ct);
        for (int t = 0; t < queries; t++) for (int head = 0; head < JevOsProfile.Heads; head++)
            attended.Slice((head * queries + t) * D, D).CopyTo(merged.Slice((t * JevOsProfile.Heads + head) * D, D));
    }

    private JevOsResult Classify(ReadOnlySpan<float> row, int tokens, JevOsConstants constants,
        Dictionary<string, IReadOnlyList<float>>? traces, CancellationToken ct)
    {
        Span<float> last = stackalloc float[H];
        Rms(row, constants.Norms.AsSpan(0, H), last, 1, ct);
        traces?.Add("final-norm-last", Array.AsReadOnly(last.ToArray()));
        Span<float> logits = stackalloc float[2]; int stride = ((JevOsProfile)context.Profile).RowBytes(2);
        context.WithTensorBytes(2, 37L * stride, 2 * stride, static (weights, state) =>
            state.Kernels.Gemv(new EncodedMatrixView(weights, WeightEncoding.Q8_0, 2, H, state.Stride), state.Input, state.Output, state.Token),
            new Head(kernels, last, logits, stride, ct));
        Finite(logits, ct); ct.ThrowIfCancellationRequested();
        double delta = (double)logits[1] - logits[0], e = Math.Exp(-Math.Abs(delta));
        return new(logits[0], logits[1], delta >= 0 ? 1 / (1 + e) : e / (1 + e), tokens,
            traces is null ? null : new System.Collections.ObjectModel.ReadOnlyDictionary<string, IReadOnlyList<float>>(traces));
    }
    private void ProjectInt8(JevOsPackedWeights matrices, int slot, ReadOnlySpan<float> input,
        Span<float> output, int rows, CancellationToken ct, bool foldGate = false)
    {
        int columns = output.Length / rows;
        var state = new Projection(kernels, input, output, default, rows, columns, foldGate, ct, parallel);
        if (matrices[slot] is { } packed)
            ApplyInt8(packed, state, true);
        else
            context.WithTensorBytes(slot, 0, checked((int)context.Profile.Tensors[slot].ByteLength!.Value),
                static (weights, args) => ApplyInt8(weights, args, false), state);
        Finite(output, ct);
    }

    private static void ApplyInt8(ReadOnlySpan<byte> weights, Projection state, bool packed)
    {
        if (state.Parallel?.TryProjectInt8(weights, state.Input, state.Output, state.Rows, state.FoldGate, packed, state.Token) == true)
            return;
        JevOsInt8Projection.Run(state.Kernels, weights, state.Input, state.Output, state.Rows,
            state.Outputs, state.Outputs, state.FoldGate, packed, state.Token);
    }

    private void Project(int slot, ReadOnlySpan<float> input, Span<float> output, int rows, Span<float> weightTile,
        CancellationToken ct, bool foldGate = false)
    {
        var profile = (JevOsProfile)context.Profile;
        var t = profile.Tensors[slot];
        int width = (int)t.Dimensions[0], outputs = (int)t.Dimensions[1];
        if (input.Length != (long)rows * width || output.Length != (long)rows * outputs || input.Overlaps(output))
            throw new ArgumentException("Invalid JevOS projection storage.");
        context.WithTensorBytes(slot, 0, checked(outputs * profile.RowBytes(slot)), static (weights, state) =>
        {
            if (state.Parallel?.TryProject(weights, state.Input, state.Output, state.Rows, state.FoldGate, state.Token) == true) return;
            JevOsProjection.Run(state.Kernels, weights, state.Input, state.Output, state.Tile,
                state.Rows, state.Outputs, state.Outputs, state.FoldGate, state.Token);
        }, new Projection(kernels, input, output, weightTile, rows, outputs, foldGate, ct, parallel));
        Finite(output, ct);
    }
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Rms(ReadOnlySpan<float> input, ReadOnlySpan<float> weights, Span<float> output, int rows, CancellationToken ct)
    {
        // Transpose four rows to keep the original FP64 sum order within
        // each token while advancing four independent RMS sums at once.
        int r = 0;
        if (kernels.Mode == CpuKernelMode.Avx2 && Avx2.IsSupported)
        {
            for (; r <= rows - 4; r += 4)
            {
                ct.ThrowIfCancellationRequested();
                var x = input.Slice(r * H, 4 * H);
                Vector256<double> sum = default;
                for (int i = 0; i < H; i += 4)
                {
                    var a = Vector128.Create(x[i..]);
                    var b = Vector128.Create(x[(i + H)..]);
                    var c = Vector128.Create(x[(i + 2 * H)..]);
                    var d = Vector128.Create(x[(i + 3 * H)..]);
                    var ab0 = Sse.UnpackLow(a, b);
                    var ab1 = Sse.UnpackHigh(a, b);
                    var cd0 = Sse.UnpackLow(c, d);
                    var cd1 = Sse.UnpackHigh(c, d);
                    var x0 = Avx.ConvertToVector256Double(Sse.Shuffle(ab0, cd0, 0x44));
                    var x1 = Avx.ConvertToVector256Double(Sse.Shuffle(ab0, cd0, 0xee));
                    var x2 = Avx.ConvertToVector256Double(Sse.Shuffle(ab1, cd1, 0x44));
                    var x3 = Avx.ConvertToVector256Double(Sse.Shuffle(ab1, cd1, 0xee));
                    sum += x0 * x0;
                    sum += x1 * x1;
                    sum += x2 * x2;
                    sum += x3 * x3;
                }
                var factors = Avx.ConvertToVector128Single(Vector256<double>.One /
                    Avx.Sqrt(sum / H + Vector256.Create((double)JevOsProfile.RmsEpsilon)));
                for (int j = 0; j < 4; j++)
                {
                    var factor = Vector256.Create(factors[j]);
                    var row = x.Slice(j * H, H);
                    var dst = output.Slice((r + j) * H, H);
                    for (int i = 0; i < H; i += 8)
                        (Vector256.Create(row[i..]) * factor * Vector256.Create(weights[i..])).CopyTo(dst[i..]);
                }
            }
        }
        for (; r < rows; r++)
        {
            ct.ThrowIfCancellationRequested(); double sum = 0;
            for (int i = 0; i < H; i++) { double x = input[r * H + i]; sum += x * x; }
            float scale = (float)(1 / Math.Sqrt(sum / H + JevOsProfile.RmsEpsilon));
            if (kernels.Mode == CpuKernelMode.Avx2 && Avx2.IsSupported)
            {
                // Keep the scalar double sum in input order. Only scale independent lanes.
                var values = input.Slice(r * H, H);
                var destination = output.Slice(r * H, H);
                for (int i = 0; i < H; i += 8)
                    (Vector256.Create(values[i..]) * scale * Vector256.Create(weights[i..])).CopyTo(destination[i..]);
            }
            else
            {
                for (int i = 0; i < H; i++) output[r * H + i] = (input[r * H + i] * scale) * weights[i];
            }
        }
        Finite(output, ct);
    }
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void RopeAndHeads(ReadOnlySpan<float> input, Span<float> output, int n, int pitch, int position, int heads, JevOsConstants constants, bool rotate, CancellationToken ct)
    {
        int first = pitch - n;
        for (int t = 0; t < n; t++) for (int h = 0; h < heads; h++)
        {
            ct.ThrowIfCancellationRequested();
            var src = input.Slice((t * heads + h) * D, D);
            var dst = output.Slice((h * pitch + first + t) * D, D);
            if (!rotate) { src.CopyTo(dst); continue; }
            // GGUF Llama Q/K rows are already permuted for adjacent-pair GGML RoPE.
            if (kernels.Mode == CpuKernelMode.Avx2 && Avx2.IsSupported)
            {
                int offset = (position + t) * (D / 2);
                for (int i = 0; i < D; i += 8)
                {
                    var values = Vector256.Create(src[i..]);
                    var cos = Vector128.Create(constants.Cos.AsSpan(offset + i / 2, 4));
                    var sin = Vector128.Create(constants.Sin.AsSpan(offset + i / 2, 4));
                    var c = Vector256.Create(Sse.UnpackLow(cos, cos), Sse.UnpackHigh(cos, cos));
                    var s = Vector256.Create(Sse.UnpackLow(sin, sin), Sse.UnpackHigh(sin, sin));
                    Avx.AddSubtract(values * c, Avx.Permute(values, 0xb1) * s).CopyTo(dst[i..]);
                }
                continue;
            }
            for (int i = 0; i < D; i += 2)
            {
                float cos = constants.Cos[(position + t) * 64 + i / 2], sin = constants.Sin[(position + t) * 64 + i / 2];
                dst[i] = src[i] * cos - src[i + 1] * sin; dst[i + 1] = src[i] * sin + src[i + 1] * cos;
            }
        }
    }
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Add(Span<float> destination, ReadOnlySpan<float> source, CancellationToken ct)
    {
        int i = 0;
        if (kernels.Mode == CpuKernelMode.Avx2 && Avx2.IsSupported)
        {
            for (; i <= destination.Length - 8; i += 8)
            {
                if ((i & 255) == 0) ct.ThrowIfCancellationRequested();
                var sum = Vector256.Create(destination.Slice(i, 8)) + Vector256.Create(source.Slice(i, 8));
                if (Vector256.IsFinite(sum).AsInt32() != Vector256<int>.AllBitsSet) throw Nonfinite();
                sum.CopyTo(destination[i..]);
            }
        }
        for (; i < destination.Length; i++)
        {
            if ((i & 255) == 0) ct.ThrowIfCancellationRequested();
            destination[i] += source[i];
            if (!float.IsFinite(destination[i])) throw Nonfinite();
        }
    }
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Finite(ReadOnlySpan<float> values, CancellationToken ct)
    {
        int i = 0;
        if (kernels.Mode == CpuKernelMode.Avx2 && Avx2.IsSupported)
        {
            for (; i <= values.Length - 32; i += 32)
            {
                if ((i & 1023) == 0) ct.ThrowIfCancellationRequested();
                var block = values.Slice(i, 32);
                var a = Vector256.Abs(Vector256.Create(block));
                var b = Vector256.Abs(Vector256.Create(block[8..]));
                var c = Vector256.Abs(Vector256.Create(block[16..]));
                var d = Vector256.Abs(Vector256.Create(block[24..]));
                // Masked sign bits put NaNs and infinities above every finite magnitude.
                var maximum = Avx2.Max(Avx2.Max(a.AsInt32(), b.AsInt32()), Avx2.Max(c.AsInt32(), d.AsInt32()));
                if (Vector256.GreaterThanOrEqualAny(maximum, Vector256.Create(0x7f800000))) throw Nonfinite();
            }
            for (; i <= values.Length - 8; i += 8)
            {
                if ((i & 255) == 0) ct.ThrowIfCancellationRequested();
                if (Vector256.IsFinite(Vector256.Create(values.Slice(i, 8))).AsInt32() != Vector256<int>.AllBitsSet)
                    throw Nonfinite();
            }
        }
        for (; i < values.Length; i++)
        {
            if ((i & 255) == 0) ct.ThrowIfCancellationRequested();
            if (!float.IsFinite(values[i])) throw Nonfinite();
        }
    }
    private static EngineException Nonfinite() => new(EngineError.InvalidModelSchema, "Nonfinite model computation.", "weights");
    internal readonly ref struct Projection(CpuKernelDispatch kernels, ReadOnlySpan<float> input, Span<float> output, Span<float> tile, int rows, int outputs, bool foldGate, CancellationToken token, JevOsParallelProjection? parallel)
    {
        internal readonly JevOsParallelProjection? Parallel = parallel;
        internal readonly CpuKernelDispatch Kernels = kernels; internal readonly ReadOnlySpan<float> Input = input; internal readonly Span<float> Output = output;
        internal readonly Span<float> Tile = tile; internal readonly int Rows = rows, Outputs = outputs; internal readonly bool FoldGate = foldGate; internal readonly CancellationToken Token = token;
    }
    internal readonly ref struct Head(CpuKernelDispatch kernels, ReadOnlySpan<float> input, Span<float> output, int stride, CancellationToken token)
    {
        internal readonly CpuKernelDispatch Kernels = kernels; internal readonly ReadOnlySpan<float> Input = input; internal readonly Span<float> Output = output;
        internal readonly int Stride = stride; internal readonly CancellationToken Token = token;
    }
}
