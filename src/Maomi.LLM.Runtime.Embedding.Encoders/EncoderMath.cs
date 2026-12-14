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
    internal EncoderMath(InferenceContext context,CpuKernelDispatch kernels,Span<byte> arena,ExecutionPlan plan,CancellationToken ct)
    {this.context=context;this.kernels=kernels;this.arena=arena;this.plan=plan;this.ct=ct;}
    private EncoderProfile Profile=>(EncoderProfile)context.Profile;
    private EncoderDefinition D=>Profile.Definition;
    internal Span<float> Buffer(int slot,int count)=>MemoryMarshal.Cast<byte,float>(arena.Slice(plan.Buffers[slot].Offset,checked(count*4)));
    internal void Forward(ReadOnlySpan<int> ids,IEncoderObserver? observer)
    {
        int n=ids.Length,h=D.HiddenSize,i=D.IntermediateSize,count=n*h;
        bool bert=D.ModelType=="bert",mpnet=D.Family=="mpnet",nomic=D.Family=="nomic",modern=D.Family=="granite";
        Span<float> hidden=Buffer(0,count),tmp=Buffer(1,count),residual=Buffer(2,count),q=Buffer(3,count),k=Buffer(4,count),v=Buffer(5,count);
        Span<float> qh=Buffer(6,count),kh=Buffer(7,count),vh=Buffer(8,count),ah=Buffer(9,count),merged=Buffer(10,count),projection=Buffer(11,count);
        Span<float> ff=Buffer(12,n*i),gate=Buffer(13,modern||nomic?n*i:0),activated=modern?ff:Buffer(14,n*i);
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
        for(int layer=0;layer<Profile.Layers.Length;layer++)
        {
            ct.ThrowIfCancellationRequested();
            ref readonly var slots = ref Profile.Layers[layer];
            ReadOnlySpan<float> attentionInput=hidden;
            if(modern&&layer>0){Norm(slots.AttentionNorm,hidden,tmp,n);attentionInput=tmp;}
            bool fused = modern || nomic;
            Linear(slots.Query,attentionInput,q,n,h,h);
            Linear(slots.Key,attentionInput,k,n,h,h,fused ? h : 0);
            Linear(slots.Value,attentionInput,v,n,h,h,fused ? 2*h : 0);
            if (fused)
            {
                float theta=nomic?1000:layer%3==0?80000:10000;Rotary(q,k,n,theta);
            }
            Heads(q,qh,n,false);Heads(k,kh,n,false);Heads(v,vh,n,false);
            Attention(qh,kh,vh,ah,n,modern&&layer%3!=0);
            Heads(ah,merged,n,true);
            Linear(slots.Output,merged,projection,n,h,h);
            TensorOps.AddResidual(hidden,projection,residual,ct);
            if(modern)residual.CopyTo(hidden);else Norm(slots.AttentionNorm,residual,hidden,n);
            if (modern) Norm(slots.FeedForwardNorm,hidden,tmp,n);
            Linear(slots.Up,modern ? tmp : hidden,ff,n,h,i);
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
                    TransformerKernels.GeluErf(ff.Slice(x, length), panel[..length], ct);
                    for (int j = 0; j < length; j++) ff[x + j] = panel[j] * gate[x + j];
                }
            }
            else TransformerKernels.GeluErf(ff,activated,ct);
            Linear(slots.Down,activated,projection,n,i,h);
            TensorOps.AddResidual(hidden,projection,residual,ct);
            if(modern)residual.CopyTo(hidden);else Norm(slots.FeedForwardNorm,residual,hidden,n);
            observer?.Hidden(layer,hidden,n,h);
        }
        if(modern){Norm(Profile.FinalNorm,hidden,tmp,n);tmp.CopyTo(hidden);observer?.Hidden(12,hidden,n,h);}
        Span<float> pooled=Buffer(17,h);
        for(int d=0;d<h;d++){ct.ThrowIfCancellationRequested();double sum=0;for(int row=0;row<n;row++)sum+=hidden[row*h+d];pooled[d]=modern?hidden[d]:(float)(sum/n);}
        // Full-width Nomic Matryoshka recipe: layer norm before L2 normalization.
        if(nomic)
        {double mean=0;foreach(float x in pooled)mean+=x;mean/=h;double variance=0;foreach(float x in pooled)variance+=(x-mean)*(x-mean);double den=Math.Sqrt(variance/h+1e-5);for(int d=0;d<h;d++)pooled[d]=(float)((pooled[d]-mean)/den);}
        double norm=0;foreach(float x in pooled)norm+=(double)x*x;norm=Math.Max(Math.Sqrt(norm),1e-12);
        for(int d=0;d<h;d++)pooled[d]=(float)(pooled[d]/norm);ct.ThrowIfCancellationRequested();
    }
    private void Linear(EncoderWeights slots,ReadOnlySpan<float> input,Span<float> output,int rows,int inputWidth,int outputWidth,int offset=0)
    {
        int slot=slots.Weight;var tensor=Profile.Tensors[slot];bool bf=tensor.SourceDtype=="BF16";int rowBytes=inputWidth*(bf?2:4);
        const int panel = EncoderBuffers.BFloatPanel;
        var state=new TensorState(this,input,output,ct){Rows=rows,In=inputWidth,Out=outputWidth,Bf=bf,Tile=Buffer(18,bf?panel*inputWidth:0)};
        context.WithTensorBytes(slot,(long)offset*rowBytes,outputWidth*rowBytes,static(bytes,s)=>
        {
            if (!s.Bf)
            {
                EmbeddingProjection.Project(s.Math.Kernels, MemoryMarshal.Cast<byte,float>(bytes),
                    s.Input, s.Output, s.Rows, s.In, s.Out, 0, s.Out, s.Ct);
                return;
            }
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
            {var b=MemoryMarshal.Cast<byte,float>(bytes);for(int r=0;r<s.Rows;r++){s.Ct.ThrowIfCancellationRequested();for(int c=0;c<s.Out;c++)s.Output[r*s.Out+c]+=b[c];}},state);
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
        if(s.Bias<0){Span<float> zeros=stackalloc float[D.HiddenSize];zeros.Clear();TransformerKernels.LayerNorm(s.Input,s.Gamma,zeros,s.Output,s.Rows,D.HiddenSize,D.Epsilon,s.Ct);return;}
        context.WithTensorBytes(s.Bias,0,D.HiddenSize*4,static(bytes,s)=>TransformerKernels.LayerNorm(s.Input,s.Gamma,MemoryMarshal.Cast<byte,float>(bytes),s.Output,s.Rows,s.Math.D.HiddenSize,s.Math.D.Epsilon,s.Ct),s);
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
    private void Rotary(Span<float> q, Span<float> k, int n, float theta)
    {
        int h = D.HiddenSize, heads = D.Heads, head = h / heads, half = head / 2;
        Span<float> inverse = stackalloc float[half];
        for (int d = 0; d < half; d++) inverse[d] = 1 / MathF.Pow(theta, (float)(2 * d) / head);
        for (int row = 0; row < n; row++)
        {
            ct.ThrowIfCancellationRequested();
            for (int d = 0; d < half; d++)
            {
                float angle = row * inverse[d], c = MathF.Cos(angle), s = MathF.Sin(angle);
                for (int a = 0; a < heads; a++)
                {
                    int pos = row * h + a * head + d;
                    Rotate(q, pos, half, c, s);
                    Rotate(k, pos, half, c, s);
                }
            }
        }
        static void Rotate(Span<float> x, int pos, int half, float c, float s)
        {
            float left = x[pos], right = x[pos + half];
            x[pos] = left * c - right * s;
            x[pos + half] = right * c + left * s;
        }
    }
    private void Heads(ReadOnlySpan<float> input,Span<float> output,int n,bool merge)
    {
        int head=D.HiddenSize/D.Heads;
        for(int a=0;a<D.Heads;a++)for(int row=0;row<n;row++){ct.ThrowIfCancellationRequested();int native=row*D.HiddenSize+a*head,transposed=(a*n+row)*head;input.Slice(merge?transposed:native,head).CopyTo(output.Slice(merge?native:transposed,head));}
    }
    private void Attention(ReadOnlySpan<float> q,ReadOnlySpan<float> k,ReadOnlySpan<float> v,Span<float> output,int n,bool local)
    {
        if(D.Family!="mpnet"){AttentionInner(q,k,v,output,n,local,default);return;}
        var s=new AttentionState(this,q,k,v,output,n,local);
        context.WithTensorBytes(Profile.Slots["encoder.relative_attention_bias.weight"],0,32*D.Heads*4,static(bytes,s)=>s.Math.AttentionInner(s.Q,s.K,s.V,s.Output,s.N,s.Local,MemoryMarshal.Cast<byte,float>(bytes)),s);
    }
    private void AttentionInner(ReadOnlySpan<float> q,ReadOnlySpan<float> k,ReadOnlySpan<float> v,Span<float> output,int n,bool local,ReadOnlySpan<float> bias)
    {
        int width=D.HiddenSize/D.Heads;float scale=1/MathF.Sqrt(width);Span<float> scores=Buffer(15,n);
        for(int a=0;a<D.Heads;a++)for(int row=0;row<n;row++)
        {
            ct.ThrowIfCancellationRequested();int lo=local?Math.Max(0,row-64):0,hi=local?Math.Min(n,row+65):n;float max=float.NegativeInfinity;
            var query=q.Slice((a*n+row)*width,width);
            for(int j=lo;j<hi;j++)
            {
                float score=kernels.Dot(query,k.Slice((a*n+j)*width,width))*scale;
                if(!bias.IsEmpty){int distance=Math.Abs(j-row),bucket=(j>row?16:0)+(distance<8?distance:Math.Min(15,8+(int)(Math.Log((double)distance/8)/Math.Log(16)*8)));score+=bias[bucket*D.Heads+a];}
                scores[j]=score;max=Math.Max(max,score);
            }
            double sum=0;for(int j=lo;j<hi;j++){scores[j]=MathF.Exp(scores[j]-max);sum+=scores[j];}
            var dest=output.Slice((a*n+row)*width,width);dest.Clear();
            // Accumulate independent features together, retaining key order and F32 rounding.
            bool vectorize = kernels.Mode == CpuKernelMode.Avx2 && Vector256.IsHardwareAccelerated;
            for (int j = lo; j < hi; j++)
            {
                float probability = (float)(scores[j] / sum);
                var value = v.Slice((a * n + j) * width, width);
                int d = 0;
                if (vectorize)
                {
                    var weight = Vector256.Create(probability);
                    for (; d <= width - 8; d += 8)
                    {
                        var accum = Vector256.Create(dest.Slice(d, 8));
                        (accum + weight * Vector256.Create(value.Slice(d, 8))).CopyTo(dest[d..]);
                    }
                }
                for (; d < width; d++) dest[d] += probability * value[d];
            }
        }
    }
    internal ref struct TensorState(EncoderMath math,ReadOnlySpan<float> input,Span<float> output,CancellationToken ct)
    {
        internal EncoderMath Math=math;internal ReadOnlySpan<float> Input=input,Gamma;internal Span<float> Output=output,Tile;
        internal CancellationToken Ct=ct;internal int Rows,In,Out,Bias,Kind;internal bool Bf;internal ReadOnlySpan<int> Ids;
    }
    internal readonly ref struct AttentionState(EncoderMath math,ReadOnlySpan<float> q,ReadOnlySpan<float> k,ReadOnlySpan<float> v,Span<float> output,int n,bool local)
    {internal readonly EncoderMath Math=math;internal readonly ReadOnlySpan<float> Q=q,K=k,V=v;internal readonly Span<float> Output=output;internal readonly int N=n;internal readonly bool Local=local;}
}
