using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Kernels.Scalar;
using Maomi.LLM.Runtime.Memory;

namespace Maomi.LLM.Runtime.Models.Embedding.Encoders;

internal readonly ref struct EncoderMath
{
    private readonly InferenceContext context;
    private readonly CpuKernelDispatch kernels;
    private readonly Span<byte> arena;
    private readonly ExecutionPlan plan;
    private readonly CancellationToken ct;
    private readonly EncoderProjection projectionWorker;
    private readonly EncoderPanels panels;
    internal EncoderMath(InferenceContext context,CpuKernelDispatch kernels,Span<byte> arena,ExecutionPlan plan,CancellationToken ct,EncoderProjection projectionWorker,EncoderPanels panels)
    {this.context=context;this.kernels=kernels;this.arena=arena;this.plan=plan;this.ct=ct;this.projectionWorker=projectionWorker;this.panels=panels;}
    private EncoderProfile Profile=>(EncoderProfile)context.Profile;
    private EncoderDefinition D=>Profile.Definition;
    internal Span<float> Buffer(int slot,int count)=>MemoryMarshal.Cast<byte,float>(arena.Slice(plan.Buffers[slot].Offset,checked(count*4)));
    internal void Forward(ReadOnlySpan<int> ids,IEncoderObserver? observer, bool fusedGelu)
    {
        int n=ids.Length,h=D.HiddenSize,i=D.IntermediateSize,count=n*h;
        bool bert=D.ModelType=="bert",mpnet=D.Family=="mpnet",nomic=D.Family=="nomic",modern=D.Family=="granite";
        Span<float> hidden=Buffer(0,count),tmp=Buffer(1,count),residual=Buffer(2,count),q=BertWorkspace.ProjectionBuffer(arena,plan,3,count),k=BertWorkspace.ProjectionBuffer(arena,plan,4,count),v=BertWorkspace.ProjectionBuffer(arena,plan,5,count);
        Span<float> qh=Buffer(6,count),kh=Buffer(7,count),vh=Buffer(8,count),ah=Buffer(9,count),merged=Buffer(10,count),projection=BertWorkspace.ProjectionBuffer(arena,plan,11,count);
        Span<float> ff=BertWorkspace.ProjectionBuffer(arena,plan,12,n*i),gate=Buffer(13,modern||nomic?n*i:0);
        Span<float> activated = modern || fusedGelu ? ff : Buffer(14, n*i);
        Embedding(modern?"embeddings.tok_embeddings.weight":"embeddings.word_embeddings.weight",ids,default,hidden,0);
        if(bert||mpnet)
        {
            Embedding("embeddings.position_embeddings.weight",ids,hidden,tmp,mpnet?2:1);
            if(bert)Embedding("embeddings.token_type_embeddings.weight",ids,tmp,residual,3);else tmp.CopyTo(residual);
            Norm(Profile.InputNorm,residual,hidden,n);
        }
        else if(nomic){Embedding("embeddings.token_type_embeddings.weight",ids,hidden,tmp,3);Norm(Profile.InputNorm,tmp,hidden,n);}
        else Norm(Profile.InputNorm,hidden,tmp,n);
        if(modern)tmp.CopyTo(hidden);
        observer?.Hidden(-1,hidden,n,h);
        bool packedAttention = kernels.UsesFp32Fma && n >= 8;
        if (mpnet && packedAttention && panels.RelativeBias is null)
        {
            context.WithTensorBytes(Profile.Slots["encoder.relative_attention_bias.weight"], 0,
                32 * D.Heads * sizeof(float), static (bytes, state) =>
                    state.Cache.EnsureBias(bytes, state.Heads, state.MaxTokens),
                (Cache: panels, D.Heads, D.MaxTokens));
        }
        for(int layer=0;layer<Profile.Layers.Length;layer++)
        {
            ct.ThrowIfCancellationRequested();
            ref readonly var slots = ref Profile.Layers[layer];
            ReadOnlySpan<float> attentionInput=hidden;
            if(modern&&layer>0){Norm(slots.AttentionNorm,hidden,tmp,n);attentionInput=tmp;}
            bool fused = modern || nomic;
            // Last Granite layer is local, and only the CLS output reaches the
            // pool. Keep all K/V rows, and all query rows for layer observers.
            bool cls = modern && observer is null && layer == Profile.Layers.Length - 1;
            int queryCount = cls ? 1 : n;
            Linear(slots.Query,attentionInput[..(queryCount*h)],q[..(queryCount*h)],queryCount,h,h);
            Linear(slots.Key,attentionInput,k,n,h,h,fused ? h : 0);
            Linear(slots.Value,attentionInput,v,n,h,h,fused ? 2*h : 0);
            if (fused)
            {
                var rotary = (modern && layer % 3 != 0 ? panels.LocalRotary : panels.GlobalRotary)!;
                rotary.Apply(q, queryCount, h, kernels.UsesFp32Fma, ct);
                rotary.Apply(k, n, h, kernels.UsesFp32Fma, ct);
            }
            Heads(q,qh,queryCount,false);
            // MPNet has per-distance biases. Granite alternates between local and global attention.
            bool local = modern && layer % 3 != 0;
            // With at most 65 tokens every key lies within the ±64 window.
            if (packedAttention && cls)
            {
                // Use the same reduction as row zero in an observed full layer.
                // Only the first 65 keys can contribute to this local CLS query.
                int keys = Math.Min(n, 65), size = keys * h;
                BertPackedAttention.Run(null, qh[..h], k[..size], v[..size], kh[..size], vh[..size],
                    ah[..h], D.Heads, 1, keys, h / D.Heads, ct);
            }
            else if (packedAttention && (!local || n <= 65))
                BertPackedAttention.Run(projectionWorker.FullAttention, qh, k, v, kh, vh, ah,
                    D.Heads, n, n, h / D.Heads, ct, panels.RelativeBias);
            else
            {
                if (projectionWorker.Attention.UsesPackedWindow(n, queryCount, local))
                    BertPackedAttention.Pack(k, v, kh, vh, D.Heads, n, h / D.Heads, ct);
                else
                {
                    Heads(k,kh,n,false);
                    Heads(v,vh,n,false);
                }
                Attention(qh,kh,vh,ah,n,queryCount,local);
            }
            if (cls)
            {
                n = 1;
                hidden = hidden[..h]; tmp = tmp[..h]; residual = residual[..h];
                merged = merged[..h]; projection = projection[..h];
                ff = ff[..i]; gate = gate[..i]; activated = ff;
            }
            Heads(ah,merged,n,true);
            Linear(slots.Output,merged,projection,n,h,h);
            BertWorkspace.Residual(hidden,projection,residual,ct,kernels.UsesFp32Fma);
            if(modern)residual.CopyTo(hidden);else Norm(slots.AttentionNorm,residual,hidden,n);
            if (modern) Norm(slots.FeedForwardNorm,hidden,tmp,n);
            Linear(slots.Up,modern ? tmp : hidden,ff,n,h,i,activate: fusedGelu);
            if (modern || nomic) Linear(slots.Gate,modern ? tmp : hidden,gate,n,h,i,modern ? i : 0);
            if(nomic)
                for(int x=0;x<ff.Length;x++){if((x&1023)==0)ct.ThrowIfCancellationRequested();activated[x]=ff[x]/(1+MathF.Exp(-ff[x]))*gate[x];}
            else if (modern)
            {
                // Both Wi projections have released the BF16 decode panel.
                // Stage GELU there and overwrite the corresponding FF rows.
                var panel = Buffer(18, EncoderBuffers.BFloatPanel * i);
                for (int x = 0; x < ff.Length; x += panel.Length)
                {
                    int length = Math.Min(panel.Length, ff.Length - x);
                    Gelu(ff.Slice(x, length), panel[..length]);
                    for (int j = 0; j < length; j++) ff[x + j] = panel[j] * gate[x + j];
                }
            }
            else if (!fusedGelu) Gelu(ff,activated);
            Linear(slots.Down,activated,projection,n,i,h);
            BertWorkspace.Residual(hidden,projection,residual,ct,kernels.UsesFp32Fma);
            if(modern)residual.CopyTo(hidden);else Norm(slots.FeedForwardNorm,residual,hidden,n);
            observer?.Hidden(layer,hidden,n,h);
        }
        if(modern){Norm(Profile.FinalNorm,hidden,tmp,n);tmp.CopyTo(hidden);observer?.Hidden(12,hidden,n,h);}
        Span<float> pooled=Buffer(17,h);
        if (modern) hidden[..h].CopyTo(pooled);
        else for(int d=0;d<h;d++){ct.ThrowIfCancellationRequested();double sum=0;for(int row=0;row<n;row++)sum+=hidden[row*h+d];pooled[d]=(float)(sum/n);}
        // Full-width Nomic Matryoshka recipe: layer norm before L2 normalization.
        if(nomic)
        {double mean=0;foreach(float x in pooled)mean+=x;mean/=h;double variance=0;foreach(float x in pooled)variance+=(x-mean)*(x-mean);double den=Math.Sqrt(variance/h+1e-5);for(int d=0;d<h;d++)pooled[d]=(float)((pooled[d]-mean)/den);}
        double norm=0;foreach(float x in pooled)norm+=(double)x*x;norm=Math.Max(Math.Sqrt(norm),1e-12);
        for(int d=0;d<h;d++)pooled[d]=(float)(pooled[d]/norm);ct.ThrowIfCancellationRequested();
    }
    private void Gelu(ReadOnlySpan<float> input, Span<float> output)
    {
        if (kernels.UsesFp32Fma)
            BertFloatMath.Gelu(input, output, ct);
        else TransformerKernels.GeluErf(input, output, ct);
    }

    private void Linear(EncoderWeights slots,ReadOnlySpan<float> input,Span<float> output,int rows,int inputWidth,int outputWidth,int offset=0,bool activate=false)
    {
        int slot=slots.Weight;var tensor=Profile.Tensors[slot];bool bf=tensor.SourceDtype=="BF16";int rowBytes=inputWidth*(bf?2:4);
        const int panel = EncoderBuffers.BFloatPanel;
        var state=new TensorState(this,input,output,ct){Activate=activate,Rows=rows,In=inputWidth,Out=outputWidth,Bf=bf,Slot=slot,Offset=offset,Tile=Buffer(18,bf?panel*inputWidth:0)};
        context.WithTensorBytes(slot,(long)offset*rowBytes,outputWidth*rowBytes,static(bytes,s)=>
        {
            if (s.Math.Kernels.UsesFp32Fma && s.Math.panels.Eligible(s.Slot))
            {
                var packed = s.Math.panels.Get(s.Slot, s.Offset, s.In, s.Bf, bytes, s.Ct, s.Math.projectionWorker);
                s.Math.projectionWorker.Project(MemoryMarshal.AsBytes(packed), s.Input, s.Output, s.Rows, s.In, s.Out, s.Ct, packed: true);
                return;
            }
            if (!s.Bf)
            {
                s.Math.projectionWorker.Project(bytes, s.Input, s.Output, s.Rows, s.In, s.Out, s.Ct);
                return;
            }
            if (s.Math.projectionWorker.TryBFloat16(bytes, s.Input, s.Output, s.Rows, s.In, s.Ct))
                return;
            for (int col = 0; col < s.Out; col += panel)
            {
                s.Ct.ThrowIfCancellationRequested();
                int cols = Math.Min(panel, s.Out - col);
                var tile = s.Tile[..(cols * s.In)];
                CpuWeightTiles.DecodeBFloat16(s.Math.Kernels, bytes.Slice(col * s.In * 2, tile.Length * 2), tile, s.Ct);
                EmbeddingProjection.Project(s.Math.Kernels, tile, s.Input, s.Output,
                    s.Rows, s.In, s.Out, col, cols, s.Ct, encoder: true);
            }
        },state);
        if(slots.Bias >= 0)
            context.WithTensorBytes(slots.Bias,offset*4,outputWidth*4,static(bytes,s)=>
            {
                var bias = MemoryMarshal.Cast<byte, float>(bytes);
                if (s.Activate)
                {
                    var math = s.Math;
                    if (!math.projectionWorker.Activation.TryRun(s.Output, bias, s.Rows, s.Ct, fastGelu: true))
                        BertWorkspace.Activate(math.kernels, s.Output, bias, math.Buffer(14, BertWorkspace.Panel * s.Out),
                            s.Rows, s.Ct, fastGelu: true);
                    return;
                }
                AddBiasInPlace(s.Output, bias, s.Rows, s.Math.kernels.UsesFp32Fma, s.Ct);
            },state);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void AddBiasInPlace(Span<float> output, ReadOnlySpan<float> bias, int rows,
        bool vectorize, CancellationToken ct)
    {
        for (int r = 0; r < rows; r++)
        {
            ct.ThrowIfCancellationRequested();
            var row = output.Slice(r * bias.Length, bias.Length);
            int c = 0;
            if (vectorize)
                for (; c <= row.Length - 8; c += 8)
                    (Vector256.Create(row[c..]) + Vector256.Create(bias[c..])).CopyTo(row[c..]);
            for (; c < row.Length; c++) row[c] += bias[c];
        }
    }

    private CpuKernelDispatch Kernels=>kernels;
    private void Norm(EncoderWeights slots,ReadOnlySpan<float> input,Span<float> output,int rows)
    {
        int gamma=slots.Weight;bool bf=Profile.Tensors[gamma].SourceDtype=="BF16";
        TensorState s=new(this,input,output,ct){Rows=rows,Bf=bf,Bias=slots.Bias};
        context.WithTensorBytes(gamma,0,D.HiddenSize*(bf?2:4),static(bytes,s)=>
        {
            Span<float> gamma=stackalloc float[s.Math.D.HiddenSize];Decode(bytes,gamma,s.Bf);
            TensorState nested=new(s.Math,s.Input,s.Output,s.Ct){Rows=s.Rows,Bf=s.Bf,Bias=s.Bias,Gamma=gamma};
            s.Math.WithBeta(nested);
        },s);
    }
    private void WithBeta(TensorState s)
    {
        if(s.Bias<0){Span<float> zeros=stackalloc float[D.HiddenSize];zeros.Clear();BertWorkspace.LayerNorm(s.Math.Kernels.UsesFp32Fma,s.Input,s.Gamma,zeros,s.Output,s.Rows,D.HiddenSize,D.Epsilon,s.Ct);return;}
        context.WithTensorBytes(s.Bias,0,D.HiddenSize*4,static(bytes,s)=>BertWorkspace.LayerNorm(s.Math.Kernels.UsesFp32Fma,s.Input,s.Gamma,MemoryMarshal.Cast<byte,float>(bytes),s.Output,s.Rows,s.Math.D.HiddenSize,s.Math.D.Epsilon,s.Ct),s);
    }
    private void Embedding(string name,ReadOnlySpan<int> ids,ReadOnlySpan<float> input,Span<float> output,int kind)
    {
        int slot=Profile.Slots[name];var tensor=Profile.Tensors[slot];bool bf=tensor.SourceDtype=="BF16";
        var s=new TensorState(this,input,output,ct){Ids=ids,Kind=kind,Bf=bf};
        context.WithTensorBytes(slot,0,checked((int)tensor.ByteLength!.Value),static(bytes,s)=>
        {
            int h=s.Math.D.HiddenSize,position=1;Span<float> decoded=stackalloc float[h];
            for(int row=0;row<s.Ids.Length;row++)
            {
                s.Ct.ThrowIfCancellationRequested();int index=s.Kind==0?s.Ids[row]:s.Kind==1?row:s.Kind==2?s.Ids[row]==1?1:++position:0;
                Decode(bytes.Slice(index*h*(s.Bf?2:4),h*(s.Bf?2:4)),decoded,s.Bf);
                for(int d=0;d<h;d++)s.Output[row*h+d]=decoded[d]+(s.Input.IsEmpty?0:s.Input[row*h+d]);
            }
        },s);
    }
    private static void Decode(ReadOnlySpan<byte> bytes,Span<float> output,bool bf)
    {
        if(!bf){MemoryMarshal.Cast<byte,float>(bytes).CopyTo(output);return;}
        var values=MemoryMarshal.Cast<byte,ushort>(bytes);for(int i=0;i<output.Length;i++)output[i]=BitConverter.Int32BitsToSingle(values[i]<<16);
    }
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Heads(ReadOnlySpan<float> input,Span<float> output,int n,bool merge)
    {
        int head=D.HiddenSize/D.Heads;
        for(int a=0;a<D.Heads;a++)for(int row=0;row<n;row++){ct.ThrowIfCancellationRequested();int native=row*D.HiddenSize+a*head,transposed=(a*n+row)*head;input.Slice(merge?transposed:native,head).CopyTo(output.Slice(merge?native:transposed,head));}
    }
    private void Attention(ReadOnlySpan<float> q,ReadOnlySpan<float> k,ReadOnlySpan<float> v,Span<float> output,int n,int queries,bool local)
    {
        if(D.Family!="mpnet"){AttentionInner(q,k,v,output,n,queries,local,default);return;}
        var s=new AttentionState(this,q,k,v,output,n,queries,local);
        context.WithTensorBytes(Profile.Slots["encoder.relative_attention_bias.weight"],0,32*D.Heads*4,static(bytes,s)=>s.Math.AttentionInner(s.Q,s.K,s.V,s.Output,s.N,s.Queries,s.Local,MemoryMarshal.Cast<byte,float>(bytes)),s);
    }
    private void AttentionInner(ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> v,
        Span<float> output, int n, int queries, bool local, ReadOnlySpan<float> bias) =>
        projectionWorker.Attention.Run(q, k, v, output, Buffer(15, n), n, queries, D.Heads,
            D.HiddenSize / D.Heads, local, bias, ct);

    internal ref struct TensorState(EncoderMath math,ReadOnlySpan<float> input,Span<float> output,CancellationToken ct)
    {
        internal EncoderMath Math=math;internal ReadOnlySpan<float> Input=input,Gamma;internal Span<float> Output=output,Tile;
        internal CancellationToken Ct=ct;internal int Rows,In,Out,Bias,Kind,Slot,Offset;internal bool Bf,Activate;internal ReadOnlySpan<int> Ids;
    }
    internal readonly ref struct AttentionState(EncoderMath math,ReadOnlySpan<float> q,ReadOnlySpan<float> k,ReadOnlySpan<float> v,Span<float> output,int n,int queries,bool local)
    {internal readonly EncoderMath Math=math;internal readonly ReadOnlySpan<float> Q=q,K=k,V=v;internal readonly Span<float> Output=output;internal readonly int N=n,Queries=queries;internal readonly bool Local=local;}
}
