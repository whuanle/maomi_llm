using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Memory;
using static Maomi.LLM.Runtime.Models.Embedding.JevEmbed.JevEmbedBuffers;

namespace Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

internal sealed class JevEmbedModel(LoadedModel model, ModelLease<JevEmbedProfile,JevEmbedConstants> lease)
{
    private readonly JevEmbedProjection _projection = new(model.CpuScheduler, model.Kernels);
    private readonly JevInt8Projection? _int8 = lease.Profile.Int8 ? new(model.CpuScheduler) : null;
    private static JevHeads Shape(JevEmbedSpec spec) => new(spec.QueryHeads, spec.KvHeads, spec.HeadWidth, spec.Causal);
    private readonly JevHeadWork _attention = new(model.CpuScheduler, model.Kernels, Shape(lease.Profile.Spec));
    private readonly JevGqaAttention? _gqa = model.Kernels.UsesFp32Fma
        ? new(model.CpuScheduler, Shape(lease.Profile.Spec)) : null;
    private JevEmbedSpec Spec => lease.Profile.Spec;
    internal void Forward(Span<byte> arena, ReadOnlySpan<int> ids, JevEmbedConstants constants, IJevEmbedTrace? trace, CancellationToken ct)
    {
        Encode(arena, ids, constants, [ids.Length], trace, ct);
        int rows = Spec.Causal && trace is null ? 1 : ids.Length;
        Pool(arena, constants, 0, rows, ct);
    }

    internal void ForwardBatch(Span<byte> arena, ReadOnlySpan<int> ids, JevEmbedConstants constants,
        ReadOnlySpan<int> lengths, ReadOnlySpan<bool> truncated, Span<EmbeddingResult> results, CancellationToken ct)
    {
        Encode(arena, ids, constants, lengths, null, ct);
        int first = 0;
        for (int i = 0; i < lengths.Length; i++)
        {
            int rows = Spec.Causal ? 1 : lengths[i];
            Pool(arena, constants, first, rows, ct);
            // The pooled scratch belongs to this session. Snapshot it before pooling the next text.
            results[i] = new EmbeddingResult(constants.Buffers.Float(arena, Slot.Pooled, Spec.Hidden),
                lengths[i], truncated[i]);
            first += rows;
        }
    }

    private void Pool(Span<byte> arena, JevEmbedConstants constants, int first, int rows, CancellationToken ct)
    {
        int h = Spec.Hidden;
        var plan = constants.Buffers;
        var norm = plan.Float(arena, Slot.Norm, (first + rows) * h)[(first * h)..];
        JevEmbedMath.Pool(norm, plan.Float(arena, Slot.Pooled, h), rows, h, Spec.Causal, ct);
        ct.ThrowIfCancellationRequested();
    }

    private void Encode(Span<byte> arena, ReadOnlySpan<int> ids, JevEmbedConstants constants,
        ReadOnlySpan<int> lengths, IJevEmbedTrace? trace, CancellationToken ct)
    {
        var plan = constants.Buffers;
        var s = Spec; int n = ids.Length, h = s.Hidden;
        bool useInt8 = _int8 is not null && n >= JevEmbedProjection.WideMinRows;
        if (useInt8 && constants.Mapped is null) constants.EnsurePacked(lease, ct);
        using var mapped = new JevInt8File.ReadScope(useInt8 ? constants.Mapped : null);
        Span<float> hidden = plan.Float(arena,Slot.Hidden,n*h), norm = plan.Float(arena,Slot.Norm,n*h), projection = plan.Float(arena,Slot.Projected,n*h);
        Span<float> q = plan.Float(arena,Slot.Q,n*s.QueryWidth), k = plan.Float(arena,Slot.K,n*s.KvWidth), v = plan.Float(arena,Slot.V,n*s.KvWidth);
        Span<float> qh = plan.Float(arena,Slot.QHeads,n*s.QueryWidth), kh = plan.Float(arena,Slot.KHeads,n*s.KvWidth), vh = plan.Float(arena,Slot.VHeads,n*s.KvWidth);
        Span<float> attention = plan.Float(arena,Slot.Attention,n*s.QueryWidth), merged = plan.Float(arena,Slot.Merged,n*s.QueryWidth);
        Span<float> gate = plan.Float(arena,Slot.Gate,n*s.Intermediate), scores = plan.Float(arena,Slot.Scores,n);
        TensorState lookup = new() { Ids = ids, Output = hidden, Width = h, Ct = ct };
        lease.WithTensorBytes(0,0,checked(s.Vocabulary*h*4),static (bytes,state) =>
        {
            var weights = MemoryMarshal.Cast<byte,float>(bytes);
            for (int t = 0; t < state.Ids.Length; t++) { state.Ct.ThrowIfCancellationRequested(); weights.Slice(state.Ids[t]*state.Width,state.Width).CopyTo(state.Output.Slice(t*state.Width,state.Width)); }
        },lookup);
        trace?.Hidden(0, hidden);
        for (int layer = 0; layer < s.Layers; layer++)
        {
            ct.ThrowIfCancellationRequested(); int b = 2 + layer*s.LayerSlots;
            Norm(b,hidden,norm,n,h,ct);
            // A causal last layer needs one query per document and every key.
            bool last = s.Causal && layer == s.Layers - 1 && trace is null;
            int queryRows = last ? lengths.Length : n;
            if (last)
            {
                q = q[..(queryRows * s.QueryWidth)];
                qh = qh[..q.Length];
                attention = attention[..q.Length];
                merged = merged[..q.Length];
            }
            if (last && lengths.Length > 1)
            {
                // K/V still need the entire document. Only then compact the final
                // normalized and residual rows in place, in increasing source order.
                Linear(b+3,norm,k,n,h,s.KvWidth,ct);
                Linear(b+4,norm,v,n,h,s.KvWidth,ct);
                int end = 0;
                for (int i = 0; i < lengths.Length; i++)
                {
                    end += lengths[i];
                    norm.Slice((end - 1) * h, h).CopyTo(norm[(i * h)..]);
                    hidden.Slice((end - 1) * h, h).CopyTo(hidden[(i * h)..]);
                }
                Linear(b+2,norm[..(queryRows * h)],q,queryRows,h,s.QueryWidth,ct);
            }
            else
            {
                Linear(b+2,norm[^(queryRows * h)..],q,queryRows,h,s.QueryWidth,ct);
                Linear(b+3,norm,k,n,h,s.KvWidth,ct);
                Linear(b+4,norm,v,n,h,s.KvWidth,ct);
            }
            if (!s.IsQwen3) { Bias(b+9,q,n,s.QueryWidth,ct); Bias(b+10,k,n,s.KvWidth,ct); Bias(b+11,v,n,s.KvWidth,ct); }
            else
            {
                Norm(b+9,q,qh,queryRows*s.QueryHeads,s.HeadWidth,ct);
                Norm(b+10,k,kh,n*s.KvHeads,s.HeadWidth,ct);
            }

            int kvOffset = 0, qOffset = 0;
            foreach (int length in lengths)
            {
                int kvSize = length * s.KvWidth;
                int rows = last ? 1 : length;
                int qSize = rows * s.QueryWidth;
                Attend(q.Slice(qOffset, qSize), qh.Slice(qOffset, qSize), k.Slice(kvOffset, kvSize),
                    kh.Slice(kvOffset, kvSize), v.Slice(kvOffset, kvSize), vh.Slice(kvOffset, kvSize),
                    attention.Slice(qOffset, qSize), scores[..length], constants, rows, length, ct);
                qOffset += qSize;
                kvOffset += kvSize;
            }
            // Merged may alias the Q/K scratch. Wait until every segment is done.
            qOffset = 0;
            foreach (int length in lengths)
            {
                int rows = last ? 1 : length;
                int size = rows * s.QueryWidth;
                JevEmbedMath.Heads(attention.Slice(qOffset, size), merged.Slice(qOffset, size),
                    rows, s.QueryHeads, s.HeadWidth, true, ct);
                qOffset += size;
            }
            if (last)
            {
                n = queryRows;
                hidden = lengths.Length == 1 ? hidden[^h..] : hidden[..(n*h)];
                norm = norm[..(n*h)];
                projection = projection[..(n*h)];
                gate = gate[..(n*s.Intermediate)];
            }
            Linear(b+5,merged,projection,n,s.QueryWidth,h,ct); JevEmbedMath.AddInPlace(hidden,projection,ct);
            Norm(b+1,hidden,norm,n,h,ct);
            // The final causal layer also stays F32 when a trace retains all its positions.
            if (_int8 is not null && n >= JevEmbedProjection.WideMinRows && !(s.Causal && layer == s.Layers - 1))
            {
                int bytes = s.Int8MatrixBytes;
                int offset = layer * 3 * bytes;
                var panels = constants.Packed;
                ReadOnlySpan<byte> gateWeights = panels is null ? mapped.Bytes.Slice(offset, bytes) : panels[b+6]!;
                ReadOnlySpan<byte> upWeights = panels is null ? mapped.Bytes.Slice(offset + bytes, bytes) : panels[b+7]!;
                ReadOnlySpan<byte> downWeights = panels is null ? mapped.Bytes.Slice(offset + 2 * bytes, bytes) : panels[b+8]!;
                Span<byte> scratch = arena[plan.Int8Offset..];
                _int8.Project(gateWeights, norm, gate, scratch, n, h, s.Intermediate, false, ct, upWeights);
                _int8.Project(downWeights, gate, projection, scratch, n, s.Intermediate, h, false, ct);
            }
            else
            {
                Linear(b+6,norm,gate,n,h,s.Intermediate,ct);
                Linear(b+7,norm,gate,n,h,s.Intermediate,ct,fold:true);
                Linear(b+8,gate,projection,n,s.Intermediate,h,ct);
            }
            JevEmbedMath.AddInPlace(hidden,projection,ct);
            if (layer < s.Layers-1) trace?.Hidden(layer+1,hidden);
        }
        Norm(1,hidden,norm,n,h,ct); trace?.Hidden(s.Layers,norm);
    }

    private void Attend(Span<float> q, Span<float> qh, Span<float> k, Span<float> kh,
        Span<float> v, Span<float> vh, Span<float> attention, Span<float> scores,
        JevEmbedConstants constants, int queryRows, int n, CancellationToken ct)
    {
        var s = Spec;
        if (s.IsQwen3)
        {
            JevEmbedMath.Heads(qh,q,queryRows,s.QueryHeads,s.HeadWidth,false,ct);
            JevEmbedMath.Heads(kh,k,n,s.KvHeads,s.HeadWidth,false,ct);
        }
        else { JevEmbedMath.Heads(q,qh,n,s.QueryHeads,s.HeadWidth,false,ct); JevEmbedMath.Heads(k,kh,n,s.KvHeads,s.HeadWidth,false,ct); }

        // Per-head normalization writes qh/kh first on Qwen3, so its transpose
        // already resides in q/k. Rotate and attend directly from that storage.
        var queries = s.IsQwen3 ? q : qh;
        var keys = s.IsQwen3 ? k : kh;
        if (constants.Cos is { } cos && constants.Sin is { } sin)
        {
            int offset = (n - queryRows) * s.HeadWidth;
            JevEmbedMath.Rope(queries, cos.AsSpan(offset), sin.AsSpan(offset), queryRows, s.QueryHeads, s.HeadWidth, ct);
            JevEmbedMath.Rope(keys, cos, sin, n, s.KvHeads, s.HeadWidth, ct);
        }
        else Rotate(queries,keys,n,ct);
        if (n >= 32 && _gqa is not null)
        {
            // Qwen3 rotated K in place after per-head RMSNorm. Reuse the
            // opposite K buffer and pack V directly from the projection.
            _gqa.Run(queries, keys, v, s.IsQwen3 ? kh : k, vh, attention, queryRows, n, ct);
        }
        else
        {
            JevEmbedMath.Heads(v,vh,n,s.KvHeads,s.HeadWidth,false,ct);
            bool packed = TryPackKeys(model.Kernels, queries, keys, vh, n, s.HeadWidth, ct);
            if (!packed || !_attention.TryAttention(queries, keys, vh, attention, queryRows, n, ct))
                JevHeadWork.Attention(model.Kernels, Shape(s), queries, keys, vh, attention, scores,
                    queryRows, n, 0, s.QueryHeads, packed, ct);
        }
    }

    // Four keys fill one FP64 dot-product vector. The helper-thread
    // threshold in JevHeadWork stays at twelve queries.
    internal static bool TryPackKeys(CpuKernelDispatch cpu, ReadOnlySpan<float> queries, Span<float> keys,
        ReadOnlySpan<float> values, int count, int width, CancellationToken ct)
    {
        if (count < 4 || cpu.Mode != CpuKernelMode.Avx2 || !Avx2.IsSupported) return false;
        DenseHeadAttention.RequireFinite(queries, ct);
        DenseHeadAttention.RequireFinite(keys, ct);
        DenseHeadAttention.RequireFinite(values, ct);
        JevHeadAttention.Pack(keys, count, ct, width);
        return true;
    }

    private void Norm(int slot, ReadOnlySpan<float> input, Span<float> output, int rows, int width, CancellationToken ct) =>
        lease.WithTensorBytes(slot,0,checked(width*4),static (bytes,s) => JevEmbedMath.RmsNorm(s.Input,MemoryMarshal.Cast<byte,float>(bytes),s.Output,s.Rows,s.Width,s.Ct), new TensorState { Input=input,Output=output,Rows=rows,Width=width,Ct=ct });
    private void Linear(int slot, ReadOnlySpan<float> input, Span<float> output, int rows, int inputWidth,
        int outputWidth, CancellationToken ct, bool fold = false) =>
        lease.WithTensorBytes(slot, 0, checked(inputWidth * outputWidth * 4), static (bytes, s) =>
            s.Model!._projection.Project(bytes, s.Input, s.Output, s.Rows, s.Width, s.OutputWidth, s.Fold, s.Ct, s.FinalCausal),
            new TensorState { Model=this, Input=input, Output=output, Rows=rows, Width=inputWidth,
                OutputWidth=outputWidth, Ct=ct, Fold=fold,
                // A traced Qwen3 final layer must retain the same reduction as its single-row counterpart.
                FinalCausal=Spec.Causal && slot >= 2 + (Spec.Layers - 1) * Spec.LayerSlots });
    private void Bias(int slot,Span<float> values,int rows,int width,CancellationToken ct) =>
        lease.WithTensorBytes(slot,0,checked(width*4),static (bytes,s) => { var bias=MemoryMarshal.Cast<byte,float>(bytes); for(int t=0;t<s.Rows;t++) { s.Ct.ThrowIfCancellationRequested(); for(int d=0;d<s.Width;d++) s.Output[t*s.Width+d]+=bias[d]; } },new TensorState { Output=values,Rows=rows,Width=width,Ct=ct });
    private void Rotate(Span<float> query,Span<float> key,int n,CancellationToken ct) =>
        lease.WithTensorBytes(Spec.CosSlot,0,checked(n*Spec.HeadWidth*4),static (bytes,s) => { s.Cos=MemoryMarshal.Cast<byte,float>(bytes); s.Model!.WithSin(s); },new TensorState { Model=this,Output=query,Other=key,Rows=n,Width=Spec.HeadWidth,Ct=ct });
    private void WithSin(TensorState state) => lease.WithTensorBytes(Spec.SinSlot,0,checked(state.Rows*state.Width*4),static (bytes,s) =>
    {
        var spec=s.Model!.Spec; var sin=MemoryMarshal.Cast<byte,float>(bytes);
        int queryRows = s.Output.Length / spec.QueryWidth;
        int offset = (s.Rows - queryRows) * s.Width;
        JevEmbedMath.Rope(s.Output,s.Cos[offset..],sin[offset..],queryRows,spec.QueryHeads,s.Width,s.Ct);
        JevEmbedMath.Rope(s.Other,s.Cos,sin,s.Rows,spec.KvHeads,s.Width,s.Ct);
    },state);
    internal ref struct TensorState
    {
        internal JevEmbedModel? Model;
        internal ReadOnlySpan<int> Ids;
        internal ReadOnlySpan<float> Input,Cos;
        internal Span<float> Output,Other;
        internal int Rows,Width,OutputWidth;
        internal bool Fold, FinalCausal;
        internal CancellationToken Ct;
    }
}
