using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Memory;
using static Maomi.LLM.Runtime.Models.Embedding.JevEmbed.JevEmbedBuffers;

namespace Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

internal sealed class JevEmbedModel(LoadedModel model, ModelLease<JevEmbedProfile,JevEmbedConstants> lease)
{
    private readonly JevEmbedProjection _projection = new(model.CpuScheduler, model.Kernels);
    private static JevHeads Shape(JevEmbedSpec spec) => new(spec.QueryHeads, spec.KvHeads, spec.HeadWidth, spec.Causal);
    private readonly JevHeadWork _attention = new(model.CpuScheduler, model.Kernels, Shape(lease.Profile.Spec));
    private readonly JevGqaAttention? _gqa = model.Kernels.UsesFp32Fma
        ? new(model.CpuScheduler, Shape(lease.Profile.Spec)) : null;
    private JevEmbedSpec Spec => lease.Profile.Spec;
    internal void Forward(Span<byte> arena, ReadOnlySpan<int> ids, JevEmbedConstants constants, IJevEmbedTrace? trace, CancellationToken ct)
    {
        var plan = constants.Buffers;
        var s = Spec; int n = ids.Length, h = s.Hidden;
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
            // Qwen3 only pools the final token. In its last layer the query
            // position is n-1; the attention keys must still cover [0,n).
            bool last = s.Causal && layer == s.Layers - 1 && trace is null;
            int queryRows = last ? 1 : n;
            if (last)
            {
                q = q[..s.QueryWidth];
                qh = qh[..s.QueryWidth];
                attention = attention[..s.QueryWidth];
                merged = merged[..s.QueryWidth];
            }
            Linear(b+2,norm[^(queryRows * h)..],q,queryRows,h,s.QueryWidth,ct);
            Linear(b+3,norm,k,n,h,s.KvWidth,ct);
            Linear(b+4,norm,v,n,h,s.KvWidth,ct);
            if (!s.IsQwen3) { Bias(b+9,q,n,s.QueryWidth,ct); Bias(b+10,k,n,s.KvWidth,ct); Bias(b+11,v,n,s.KvWidth,ct); }
            // Qwen3 norms are per 128-wide head, shared across all heads and positions.
            if (s.IsQwen3)
            {
                Norm(b+9,q,qh,queryRows*s.QueryHeads,s.HeadWidth,ct);
                Norm(b+10,k,kh,n*s.KvHeads,s.HeadWidth,ct);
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
                bool packed = n >= 12 && model.Kernels.Mode == CpuKernelMode.Avx2 && Avx2.IsSupported;
                if (packed)
                {
                    DenseHeadAttention.RequireFinite(queries, ct);
                    DenseHeadAttention.RequireFinite(keys, ct);
                    DenseHeadAttention.RequireFinite(vh, ct);
                    JevHeadAttention.Pack(keys, n, ct, s.HeadWidth);
                }
                if (!packed || !_attention.TryAttention(queries, keys, vh, attention, queryRows, n, ct))
                    JevHeadWork.Attention(model.Kernels, Shape(s), queries, keys, vh, attention, scores,
                        queryRows, n, 0, s.QueryHeads, packed, ct);
            }
            JevEmbedMath.Heads(attention,merged,queryRows,s.QueryHeads,s.HeadWidth,true,ct);
            // Only the last position feeds Qwen3 pooling. All K/V and the
            // complete hidden state for diagnostic requests are still computed.
            if (last)
            {
                n = 1;
                hidden = hidden[^h..];
                norm = norm[..h];
                projection = projection[..h];
                gate = gate[..s.Intermediate];
            }
            Linear(b+5,merged,projection,n,s.QueryWidth,h,ct); JevEmbedMath.AddInPlace(hidden,projection,ct);
            Norm(b+1,hidden,norm,n,h,ct);
            Linear(b+6,norm,gate,n,h,s.Intermediate,ct);
            Linear(b+7,norm,gate,n,h,s.Intermediate,ct,fold:true);
            Linear(b+8,gate,projection,n,s.Intermediate,h,ct);
            JevEmbedMath.AddInPlace(hidden,projection,ct);
            if (layer < s.Layers-1) trace?.Hidden(layer+1,hidden);
        }
        Norm(1,hidden,norm,n,h,ct); trace?.Hidden(s.Layers,norm);
        JevEmbedMath.Pool(norm,plan.Float(arena,Slot.Pooled,h),n,h,s.Causal,ct); ct.ThrowIfCancellationRequested();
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
