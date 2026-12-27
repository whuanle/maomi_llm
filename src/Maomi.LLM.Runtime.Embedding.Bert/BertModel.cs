using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Execution;
using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Kernels.Scalar;
using Maomi.LLM.Runtime.Memory;

namespace Maomi.LLM.Runtime.Models.Embedding.Bert;

internal readonly ref struct BertModel
{
    private readonly InferenceContext context;
    private readonly CpuKernelDispatch kernels;
    private readonly BertPackedWeights? packed;
    private readonly BertParallelProjection? parallel;
    internal BertModel(InferenceContext context, CpuKernelDispatch kernels, BertPackedWeights? packed, BertParallelProjection? parallel)
    {
        this.context = context; this.kernels = kernels; this.parallel = parallel;
        this.packed = packed is not null && kernels.UsesFp32Fma ? packed : null;
        Definition = ((BertEmbeddingProfile)context.Profile).Definition;
    }
    private BertEmbeddingDefinition Definition { get; }
    private int Width => Definition.HiddenSize;
    private int Intermediate => Definition.IntermediateSize;
    private int HeadsCount => Definition.Heads;
    private int HeadWidth => Width / HeadsCount;
    internal void Forward(Span<byte> arena, ReadOnlySpan<int> ids, IBertEmbeddingObserver? trace, ExecutionPlan plan, CancellationToken ct,
        ReadOnlySpan<int> lengths = default, ReadOnlySpan<bool> truncated = default, Span<EmbeddingResult> results = default)
    {
        int n = ids.Length, count = checked(n * Width);
        Span<float> hidden = Buffer(arena, plan, 0, count), tmp = Buffer(arena, plan, 1, count), residual = Buffer(arena, plan, 2, count);
        Span<float> q = Buffer(arena, plan, 3, count), k = Buffer(arena, plan, 4, count), v = Buffer(arena, plan, 5, count);
        Span<float> qh = Buffer(arena, plan, 6, count), kh = Buffer(arena, plan, 7, count), vh = Buffer(arena, plan, 8, count);
        Span<float> ah = Buffer(arena, plan, 9, count), merged = Buffer(arena, plan, 10, count), projection = BertWorkspace.ProjectionBuffer(arena, plan, 11, count);
        Span<float> ff = BertWorkspace.ProjectionBuffer(arena, plan, 12, n * Intermediate), scores = Buffer(arena, plan, 14, n);
        var decode = plan.Buffers[BertWorkspace.DecodeSlot];
        var tile = MemoryMarshal.Cast<byte, float>(arena.Slice(decode.Offset, decode.Lifetime.ByteLength));
        Embedding(4, ids, default, hidden, 0, ct);
        int start = 0, sentences = Math.Max(1, lengths.Length);
        for (int i = 0; i < sentences; i++)
        {
            int length = lengths.IsEmpty ? n : lengths[i];
            var segment = new Range(start * Width, (start + length) * Width);
            Embedding(2, ids.Slice(start, length), hidden[segment], tmp[segment], 1, ct);
            start += length;
        }
        Embedding(3, ids, tmp, residual, 2, ct);
        Norm(1, 0, residual, hidden, n, ct);
        trace?.Hidden(-1, hidden, n, Width);
        for (int layer = 0; layer < Definition.Layers; layer++)
        {
            ct.ThrowIfCancellationRequested(); int b = 5 + 16 * layer;
            Affine(tile, b + 5, b + 4, hidden, projection, k, n, Width, Width, ct);
            Affine(tile, b + 9, b + 8, hidden, projection, v, n, Width, Width, ct);
            // Once all K/V have been projected we may compact the final CLS queries.
            // Preserve full hidden states whenever the caller observes a layer.
            bool compact = trace is null && layer == Definition.Layers - 1 && Definition.Pooling == BertEmbeddingPooling.Cls;
            int keys = n;
            if (compact)
            {
                start = 0;
                for (int i = 0; i < lengths.Length; i++)
                {
                    hidden.Slice(start * Width, Width).CopyTo(hidden.Slice(i * Width, Width));
                    start += lengths[i];
                }
                n = sentences;
                int retained = n * Width;
                hidden = hidden[..retained]; tmp = tmp[..retained]; residual = residual[..retained];
                q = q[..retained]; merged = merged[..retained]; projection = projection[..retained]; ff = ff[..(n * Intermediate)];
            }
            Affine(tile, b + 7, b + 6, hidden, projection, q, n, Width, Width, ct);
            // Attention ranges cannot cross sentences. Literal [PAD] is ordinary
            // content and never used to infer segment boundaries.
            start = 0;
            for (int i = 0; i < sentences; i++)
            {
                int length = lengths.IsEmpty ? keys : lengths[i];
                int query = compact ? i : start;
                int queries = compact ? 1 : length;
                var keyRange = new Range(start * Width, (start + length) * Width);
                var queryRange = new Range(query * Width, (query + queries) * Width);
                Heads(q[queryRange], qh[queryRange], queries, false, ct);
                if (packed is not null && HeadWidth is 32 or 64)
                    BertPackedAttention.Run(parallel?.PackedAttention, qh[queryRange], k[keyRange], v[keyRange],
                        kh[keyRange], vh[keyRange], ah[queryRange], HeadsCount, queries, length, HeadWidth, ct);
                else
                {
                    Heads(k[keyRange], kh[keyRange], length, false, ct);
                    Heads(v[keyRange], vh[keyRange], length, false, ct);
                    BertAttention.Run(kernels, parallel?.Attention, qh[queryRange], kh[keyRange], vh[keyRange],
                        ah[queryRange], scores[..length], HeadsCount, queries, length, HeadWidth, ct);
                }
                Heads(ah[queryRange], merged[queryRange], queries, true, ct);
                start += length;
            }
            Affine(tile, b + 3, b + 2, merged, projection, tmp, n, Width, Width, ct);
            BertWorkspace.Residual(hidden, tmp, residual, ct, packed is not null);
            Norm(b + 1, b, residual, hidden, n, ct);
            Affine(tile, b + 11, b + 10, hidden, ff, default, n, Width, Intermediate, ct, activate: true);
            Affine(tile, b + 15, b + 14, ff, projection, tmp, n, Intermediate, Width, ct);
            BertWorkspace.Residual(hidden, tmp, residual, ct, packed is not null);
            Norm(b + 13, b + 12, residual, hidden, n, ct);
            trace?.Hidden(layer, hidden, n, Width);
        }
        Span<float> pooled = Buffer(arena, plan, 16, Width);
        if (lengths.IsEmpty) { Pool(hidden, pooled, n, ct); return; }
        start = 0;
        for (int i = 0; i < lengths.Length; i++)
        {
            int length = Definition.Pooling == BertEmbeddingPooling.Cls ? 1 : lengths[i];
            Pool(hidden.Slice(start * Width, length * Width), pooled, length, ct);
            results[i] = new EmbeddingResult(pooled, lengths[i], truncated[i]);
            start += length;
        }
    }

    private void Pool(ReadOnlySpan<float> hidden, Span<float> pooled, int n, CancellationToken ct)
    {
        double norm = 0;
        bool cls = Definition.Pooling == BertEmbeddingPooling.Cls;
        for (int d = 0; d < Width; d++)
        {
            ct.ThrowIfCancellationRequested();
            if (cls) pooled[d] = hidden[d];
            else
            {
                double sum = 0;
                for (int row = 0; row < n; row++) sum += hidden[row * Width + d];
                pooled[d] = (float)(sum / Math.Max(n, 1e-9));
            }
            norm += (double)pooled[d] * pooled[d];
        }
        double denominator = Math.Max(Math.Sqrt(norm), 1e-12);
        for (int d = 0; d < Width; d++) { ct.ThrowIfCancellationRequested(); pooled[d] = (float)(pooled[d] / denominator); }
        ct.ThrowIfCancellationRequested();
    }
    internal Span<float> Buffer(Span<byte> arena, ExecutionPlan plan, int slot, int elements) => MemoryMarshal.Cast<byte, float>(arena.Slice(plan.Buffers[slot].Offset, checked(elements * 4)));
    private void Embedding(int slot, ReadOnlySpan<int> ids, ReadOnlySpan<float> input, Span<float> output, int kind, CancellationToken ct)
    {
        var profile = ((BertEmbeddingProfile)context.Profile);
        var state = new TensorState { Model = this, Ids = ids, Input = input, Output = output, Kind = kind, Ct = ct, Encoding = profile.SlotEncoding(slot), RowBytes = profile.RowBytes(slot) };
        context.WithTensorBytes(slot, 0, checked((int)profile.Tensors[slot].ByteLength!.Value), static (bytes, s) =>
        {
            int width = s.Model.Width;
            Span<float> decoded = stackalloc float[s.Encoding == WeightEncoding.F16 ? width : 0];
            // All tokens use type zero. Expand that row just once per sentence.
            if (s.Kind == 2 && !decoded.IsEmpty)
                s.Model.DecodeVector(bytes[..s.RowBytes], s.Encoding, decoded);
            for (int row = 0; row < s.Ids.Length; row++)
            {
                s.Ct.ThrowIfCancellationRequested(); int index = s.Kind == 0 ? s.Ids[row] : s.Kind == 1 ? row : 0;
                ReadOnlySpan<byte> selected = bytes.Slice(index * s.RowBytes, s.RowBytes);
                if (s.Kind != 2 && !decoded.IsEmpty)
                    s.Model.DecodeVector(selected, s.Encoding, decoded);
                ReadOnlySpan<float> weights = decoded.IsEmpty ? MemoryMarshal.Cast<byte, float>(selected) : decoded;
                int offset = row * width;
                for (int d = 0; d < width; d++)
                    s.Output[offset + d] = weights[d] + (s.Input.IsEmpty ? 0 : s.Input[offset + d]);
            }
        }, state);
    }
    private void Affine(Span<float> tile, int weight, int bias, ReadOnlySpan<float> input, Span<float> scratch, Span<float> output, int rows, int inputWidth, int outputWidth, CancellationToken ct, bool activate = false)
    {
        var profile = ((BertEmbeddingProfile)context.Profile);
        TensorState state = new() { Model = this, Input = input, Output = scratch, Tile = tile, Kind = weight, Rows = rows, InputWidth = inputWidth, OutputWidth = outputWidth, Ct = ct, Encoding = profile.SlotEncoding(weight), RowBytes = profile.RowBytes(weight) };
        context.WithTensorBytes(weight, 0, checked(state.RowBytes * outputWidth), static (bytes, s) =>
        {
            if (s.Model.packed is { } panels)
            {
                var weights = panels.Get(s.Kind, bytes, s.Encoding, s.InputWidth, s.OutputWidth,
                    s.Model.Kernels, s.Ct, s.Model.parallel?.Packed);
                if (s.Model.parallel?.Packed.TryProject(weights, s.Input, s.Output, s.Rows, s.InputWidth, s.Ct) != true)
                    PackedProjection.Project(weights, s.Input, s.Output, s.Rows, s.InputWidth, s.OutputWidth,
                        s.Ct, s.Model.Kernels);
                return;
            }
            if (s.Model.parallel?.TryProject(s.Encoding, bytes, s.Input, s.Output, s.Rows, s.RowBytes, s.Ct) == true) return;
            BertWorkspace.Project(s.Model.Kernels, bytes, s.Encoding, s.Input, s.Output, s.Tile,
                s.Rows, s.InputWidth, s.OutputWidth, s.RowBytes, s.Ct);
        }, state);
        state.Input = scratch; state.Activate = activate; state.Output = activate ? scratch : output;
        state.Encoding = profile.SlotEncoding(bias);
        context.WithTensorBytes(bias, 0, checked(outputWidth * (state.Encoding == WeightEncoding.F32 ? 4 : 2)), static (bytes, s) =>
        {
            Span<float> decoded = stackalloc float[s.Encoding == WeightEncoding.F32 ? 0 : s.OutputWidth];
            if (!decoded.IsEmpty) BertWorkspace.ExpandHalf(MemoryMarshal.Cast<byte, ushort>(bytes), decoded,
                s.Model.Kernels.Mode == CpuKernelMode.Avx2);
            ReadOnlySpan<float> bias = decoded.IsEmpty ? MemoryMarshal.Cast<byte, float>(bytes) : decoded;
            if (s.Activate && s.Model.parallel?.Activation.TryRun(s.Output, bias, s.Rows, s.Ct, s.Model.packed is not null) == true) return;
            if (s.Activate) BertWorkspace.Activate(s.Model.Kernels, s.Output, bias, s.Tile, s.Rows, s.Ct, s.Model.packed is not null);
            else BertWorkspace.AddBias(s.Model.Kernels, s.Input, bias, s.Output, s.Rows, s.Ct);
        }, state);
    }
    private CpuKernelDispatch Kernels => kernels;
    private void Norm(int gamma, int beta, ReadOnlySpan<float> input, Span<float> output, int rows, CancellationToken ct)
    {
        var profile = (BertEmbeddingProfile)context.Profile;
        TensorState state = new() { Model = this, Input = input, Output = output, Rows = rows, Kind = beta, Ct = ct, Encoding = profile.SlotEncoding(gamma) };
        context.WithTensorBytes(gamma, 0, Width * (state.Encoding == WeightEncoding.F32 ? 4 : 2), static (bytes, s) =>
        {
            Span<float> decoded = stackalloc float[s.Model.Width]; s.Model.DecodeVector(bytes, s.Encoding, decoded);
            TensorState nested = new() { Model = s.Model, Input = s.Input, Output = s.Output, Rows = s.Rows, Kind = s.Kind, Ct = s.Ct, Gamma = decoded };
            nested.Model.WithBeta(nested);
        }, state);
    }
    private void WithBeta(TensorState s)
    {
        s.Encoding = ((BertEmbeddingProfile)context.Profile).SlotEncoding(s.Kind);
        context.WithTensorBytes(s.Kind, 0, Width * (s.Encoding == WeightEncoding.F32 ? 4 : 2), static (bytes, state) =>
        {
            Span<float> decoded = stackalloc float[state.Model.Width]; state.Model.DecodeVector(bytes, state.Encoding, decoded);
            BertWorkspace.LayerNorm(state.Model.packed is not null, state.Input, state.Gamma, decoded, state.Output, state.Rows, state.Model.Width, state.Model.Definition.LayerNormEpsilon, state.Ct);
        }, s);
    }
    private void DecodeVector(ReadOnlySpan<byte> bytes, WeightEncoding encoding, scoped Span<float> output)
    {
        if (encoding == WeightEncoding.F32) MemoryMarshal.Cast<byte, float>(bytes).CopyTo(output);
        else BertWorkspace.ExpandHalf(MemoryMarshal.Cast<byte, ushort>(bytes), output, kernels.Mode == CpuKernelMode.Avx2);
    }
    private void Heads(ReadOnlySpan<float> input, Span<float> output, int n, bool merge, CancellationToken ct)
    {
        int width = Width, heads = HeadsCount, size = HeadWidth;
        for (int h = 0; h < heads; h++) for (int row = 0; row < n; row++)
        {
            ct.ThrowIfCancellationRequested(); int native = row * width + h * size, head = (h * n + row) * size;
            input.Slice(merge ? head : native, size).CopyTo(output.Slice(merge ? native : head, size));
        }
    }
    internal ref struct TensorState
    {
        internal BertModel Model; internal ReadOnlySpan<int> Ids;
        internal ReadOnlySpan<float> Input, Gamma; internal Span<float> Output, Tile;
        internal int Kind, Rows, InputWidth, OutputWidth; internal CancellationToken Ct;
        internal WeightEncoding Encoding; internal int RowBytes;
        internal bool Activate;
    }
}
