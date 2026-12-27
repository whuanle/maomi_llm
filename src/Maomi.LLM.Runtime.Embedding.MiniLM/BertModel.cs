using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Execution;
using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Kernels.Scalar;
using Maomi.LLM.Runtime.Memory;

namespace Maomi.LLM.Runtime.Models.Embedding.MiniLM;

internal readonly ref struct BertModel
{
    private readonly InferenceContext context;
    private readonly CpuKernelDispatch kernels;
    private readonly BertPackedWeights? packed;
    private readonly MiniLmParallelProjection? parallel;
    internal BertModel(InferenceContext context, CpuKernelDispatch kernels, BertPackedWeights? packed, MiniLmParallelProjection? parallel = null)
    {
        this.context = context; this.kernels = kernels; this.parallel = parallel;
        this.packed = packed is not null && kernels.UsesFp32Fma ? packed : null;
    }
    internal void Forward(Span<byte> arena, ReadOnlySpan<int> ids, IEmbeddingTrace? trace, ExecutionPlan plan, CancellationToken ct,
        ReadOnlySpan<int> lengths = default, ReadOnlySpan<bool> truncated = default, Span<EmbeddingResult> results = default)
    {
        int n = ids.Length, count = checked(n * 384);
        Span<float> hidden = Buffer(arena, plan, 0, count), tmp = Buffer(arena, plan, 1, count), residual = Buffer(arena, plan, 2, count);
        Span<float> q = Buffer(arena, plan, 3, count), k = Buffer(arena, plan, 4, count), v = Buffer(arena, plan, 5, count);
        Span<float> qh = Buffer(arena, plan, 6, count), kh = Buffer(arena, plan, 7, count), vh = Buffer(arena, plan, 8, count);
        Span<float> ah = Buffer(arena, plan, 9, count), merged = Buffer(arena, plan, 10, count), projection = BertWorkspace.ProjectionBuffer(arena, plan, 11, count);
        Span<float> ff = BertWorkspace.ProjectionBuffer(arena, plan, 12, n * 1536), scores = Buffer(arena, plan, 14, n);
        var decode = plan.Buffers[BertWorkspace.DecodeSlot];
        var tile = MemoryMarshal.Cast<byte, float>(arena.Slice(decode.Offset, decode.Lifetime.ByteLength));
        Embedding(4, ids, default, hidden, 0, ct);
        // Position indices restart at zero in each sentence. Token IDs never act as a padding mask.
        int start = 0;
        for (int i = 0; i < Math.Max(1, lengths.Length); i++)
        {
            int length = lengths.IsEmpty ? n : lengths[i];
            Embedding(2, ids.Slice(start, length), hidden.Slice(start * 384, length * 384),
                tmp.Slice(start * 384, length * 384), 1, ct);
            start += length;
        }
        Embedding(3, ids, tmp, residual, 2, ct);
        Norm(1, 0, residual, hidden, n, ct);
        trace?.Hidden(-1, hidden);
        for (int layer = 0; layer < 6; layer++)
        {
            ct.ThrowIfCancellationRequested(); int b = 5 + 16 * layer;
            Affine(tile, b + 7, b + 6, hidden, projection, q, n, 384, 384, ct);
            Affine(tile, b + 5, b + 4, hidden, projection, k, n, 384, 384, ct);
            Affine(tile, b + 9, b + 8, hidden, projection, v, n, 384, 384, ct);
            // Each segment uses its own head-major layout and key range.
            start = 0;
            for (int i = 0; i < Math.Max(1, lengths.Length); i++)
            {
                int length = lengths.IsEmpty ? n : lengths[i];
                var segment = new Range(start * 384, (start + length) * 384);
                Heads(q[segment], qh[segment], length, false, ct);
                if (packed is not null)
                    BertPackedAttention.Run(parallel?.PackedAttention, qh[segment], k[segment], v[segment],
                        kh[segment], vh[segment], ah[segment], 12, length, length, 32, ct);
                else
                {
                    Heads(k[segment], kh[segment], length, false, ct);
                    Heads(v[segment], vh[segment], length, false, ct);
                    BertAttention.Run(kernels, parallel?.Attention, qh[segment], kh[segment], vh[segment], ah[segment],
                        scores[..length], 12, length, length, 32, ct);
                }
                Heads(ah[segment], merged[segment], length, true, ct);
                start += length;
            }
            Affine(tile, b + 3, b + 2, merged, projection, tmp, n, 384, 384, ct);
            BertWorkspace.Residual(hidden, tmp, residual, ct, packed is not null);
            Norm(b + 1, b, residual, hidden, n, ct);
            Affine(tile, b + 11, b + 10, hidden, ff, default, n, 384, 1536, ct, activate: true);
            Affine(tile, b + 15, b + 14, ff, projection, tmp, n, 1536, 384, ct);
            BertWorkspace.Residual(hidden, tmp, residual, ct, packed is not null);
            Norm(b + 13, b + 12, residual, hidden, n, ct);
            trace?.Hidden(layer, hidden);
        }
        Span<float> pooled = Buffer(arena, plan, 16, 384);
        if (lengths.IsEmpty) { Pool(hidden, pooled, n, ct); return; }
        start = 0;
        for (int i = 0; i < lengths.Length; i++)
        {
            int length = lengths[i];
            Pool(hidden.Slice(start * 384, length * 384), pooled, length, ct);
            results[i] = new EmbeddingResult(pooled, length, truncated[i]);
            start += length;
        }
    }

    private static void Pool(ReadOnlySpan<float> hidden, Span<float> pooled, int n, CancellationToken ct)
    {
        double norm = 0;
        for (int d = 0; d < 384; d++)
        {
            ct.ThrowIfCancellationRequested(); double sum = 0;
            for (int row = 0; row < n; row++) sum += hidden[row * 384 + d];
            pooled[d] = (float)(sum / Math.Max(n, 1e-9)); norm += (double)pooled[d] * pooled[d];
        }
        double denominator = Math.Max(Math.Sqrt(norm), 1e-12);
        for (int d = 0; d < 384; d++) { ct.ThrowIfCancellationRequested(); pooled[d] = (float)(pooled[d] / denominator); }
        ct.ThrowIfCancellationRequested();
    }
    internal Span<float> Buffer(Span<byte> arena, ExecutionPlan plan, int slot, int elements) => MemoryMarshal.Cast<byte, float>(arena.Slice(plan.Buffers[slot].Offset, checked(elements * 4)));
    private void Embedding(int slot, ReadOnlySpan<int> ids, ReadOnlySpan<float> input, Span<float> output, int kind, CancellationToken ct)
    {
        var profile = ((BertProfile)context.Profile);
        var state = new TensorState { Model = this, Ids = ids, Input = input, Output = output, Kind = kind, Ct = ct, Encoding = profile.SlotEncoding(slot), RowBytes = profile.RowBytes(slot) };
        context.WithTensorBytes(slot, 0, checked((int)((BertProfile)context.Profile).Tensors[slot].ByteLength!.Value), static (bytes, s) =>
        {
            Span<float> decoded = stackalloc float[32];
            for (int row = 0; row < s.Ids.Length; row++)
            {
                s.Ct.ThrowIfCancellationRequested(); int index = s.Kind == 0 ? s.Ids[row] : s.Kind == 1 ? row : 0;
                ReadOnlySpan<byte> selected = bytes.Slice(index * s.RowBytes, s.RowBytes);
                if (s.Encoding == WeightEncoding.F32)
                {
                    var weights = MemoryMarshal.Cast<byte, float>(selected);
                    for (int d = 0; d < 384; d++) s.Output[row * 384 + d] = weights[d] + (s.Input.IsEmpty ? 0 : s.Input[row * 384 + d]);
                }
                else for (int start = 0; start < 384; start += 32)
                {
                    s.Ct.ThrowIfCancellationRequested(); QuantizedKernels.Decode(selected, s.Encoding, start, decoded);
                    for (int d = 0; d < 32; d++) s.Output[row * 384 + start + d] = decoded[d] + (s.Input.IsEmpty ? 0 : s.Input[row * 384 + start + d]);
                }
            }
        }, state);
    }
    private void Affine(Span<float> tile, int weight, int bias, ReadOnlySpan<float> input, Span<float> scratch, Span<float> output, int rows, int inputWidth, int outputWidth, CancellationToken ct, bool activate = false)
    {
        var profile = ((BertProfile)context.Profile);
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
            if (s.Encoding == WeightEncoding.Q8_0 && MiniLmQ8.TryProject(s.Model.Kernels, bytes,
                s.Input, s.Output, s.Tile, s.Rows, s.InputWidth, s.OutputWidth, s.Ct)) return;
            BertWorkspace.Project(s.Model.Kernels, bytes, s.Encoding, s.Input, s.Output, s.Tile,
                s.Rows, s.InputWidth, s.OutputWidth, s.RowBytes, s.Ct);
        }, state);
        state.Input = scratch; state.Activate = activate; state.Output = activate ? scratch : output;
        context.WithTensorBytes(bias, 0, checked(outputWidth * 4), static (bytes, s) =>
        {
            var bias = MemoryMarshal.Cast<byte, float>(bytes);
            if (s.Activate && s.Model.parallel?.Activation.TryRun(s.Output, bias, s.Rows, s.Ct, s.Model.packed is not null) == true) return;
            if (s.Activate) BertWorkspace.Activate(s.Model.Kernels, s.Output, bias, s.Tile, s.Rows, s.Ct, s.Model.packed is not null);
            else BertWorkspace.AddBias(s.Model.Kernels, s.Input, bias, s.Output, s.Rows, s.Ct);
        }, state);
    }
    private CpuKernelDispatch Kernels => kernels;
    private void Norm(int gamma, int beta, ReadOnlySpan<float> input, Span<float> output, int rows, CancellationToken ct)
    {
        TensorState state = new() { Model = this, Input = input, Output = output, Rows = rows, Kind = beta, Ct = ct };
        context.WithTensorBytes(gamma, 0, 384 * 4, static (bytes, s) =>
        {
            s.Gamma = MemoryMarshal.Cast<byte, float>(bytes);
            s.Model.WithBeta(s);
        }, state);
    }
    private void WithBeta(TensorState s) => context.WithTensorBytes(s.Kind, 0, 384 * 4, static (bytes, state) => BertWorkspace.LayerNorm(state.Model.packed is not null, state.Input, state.Gamma, MemoryMarshal.Cast<byte, float>(bytes), state.Output, state.Rows, 384, 1e-12f, state.Ct), s);
    private static void Heads(ReadOnlySpan<float> input, Span<float> output, int n, bool merge, CancellationToken ct)
    {
        for (int h = 0; h < 12; h++) for (int row = 0; row < n; row++)
        {
            ct.ThrowIfCancellationRequested(); int native = row * 384 + h * 32, head = (h * n + row) * 32;
            input.Slice(merge ? head : native, 32).CopyTo(output.Slice(merge ? native : head, 32));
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
