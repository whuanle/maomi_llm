using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Jev;

// Immutable per-session adaptation context; the session owns/disposes the lease. No cached weight copies.
internal sealed class JevModel
{
    internal JevModel(LoadedModel model, ModelLease lease)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(lease);
        if (!lease.BelongsTo(model)) throw new ArgumentException("Lease belongs to another model.", nameof(lease));
        Profile = model.GetJevProfile();
        Lease = lease;
        Kernels = model.Kernels; Scheduler = model.CpuScheduler;
    }

    internal ValidatedJevProfile Profile { get; }
    internal ModelLease Lease { get; }
    internal CpuKernelDispatch Kernels { get; }
    internal CpuScheduler Scheduler { get; }
    // One admission covers encoding and both dense layers. Commit and host
    // checkpoints stay outside the CPU permit.
    internal JevResult Run(ReadOnlySpan<sbyte> features, ReadOnlySpan<byte> bytes, string? text,
        ReadOnlySpan<sbyte> previous, CancellationToken cancellationToken)
    {
        JevResult? result = null;
        Scheduler.Execute(new EventState(this, features, bytes, text, previous, ref result), static (s, ct) =>
        {
            Span<sbyte> input = stackalloc sbyte[32];
            if (s.Text is null) JevFeatureEncoder.Encode(s.Model, s.Features, s.Bytes, input, ct);
            else JevFeatureEncoder.Encode(s.Model, s.Features, s.Text, input, ct);
            s.Result = JevScalarKernel.Forward(s.Model, input, s.Previous, ct);
        }, cancellationToken);
        return result!;
    }

    internal ref struct EventState(JevModel model, ReadOnlySpan<sbyte> features, ReadOnlySpan<byte> bytes,
        string? text, ReadOnlySpan<sbyte> previous, ref JevResult? result)
    {
        internal JevModel Model = model;
        internal ReadOnlySpan<sbyte> Features = features, Previous = previous;
        internal ReadOnlySpan<byte> Bytes = bytes;
        internal string? Text = text;
        internal ref JevResult? Result = ref result;
    }
    internal void Encode(ReadOnlySpan<sbyte> structuredFeatures, ReadOnlySpan<byte> fileName, Span<sbyte> input, CancellationToken cancellationToken = default)
    { Scheduler.Execute(new EncodeState(this,structuredFeatures,fileName,null,input),static (s,ct) => JevFeatureEncoder.Encode(s.Model,s.Features,s.Bytes,s.Input,ct),cancellationToken); }
    internal void Encode(ReadOnlySpan<sbyte> structuredFeatures, string fileName, Span<sbyte> input, CancellationToken cancellationToken = default)
    { Scheduler.Execute(new EncodeState(this,structuredFeatures,default,fileName,input),static (s,ct) => JevFeatureEncoder.Encode(s.Model,s.Features,s.Text!,s.Input,ct),cancellationToken); }
    internal JevResult Forward(ReadOnlySpan<sbyte> input, ReadOnlySpan<sbyte> previousState, CancellationToken cancellationToken = default)
    { JevResult? result=null; Scheduler.Execute(new ForwardState(this,input,previousState,ref result),static(s,ct)=>s.Result=JevScalarKernel.Forward(s.Model,s.Input,s.Previous,ct),cancellationToken); return result!; }
    internal readonly ref struct EncodeState(JevModel model,ReadOnlySpan<sbyte> features,ReadOnlySpan<byte> bytes,string? text,Span<sbyte> input) {
        internal readonly JevModel Model=model; internal readonly ReadOnlySpan<sbyte> Features=features; internal readonly ReadOnlySpan<byte> Bytes=bytes; internal readonly string? Text=text; internal readonly Span<sbyte> Input=input;
    }
    internal ref struct ForwardState(JevModel model,ReadOnlySpan<sbyte> input,ReadOnlySpan<sbyte> previous,ref JevResult? result) {
        internal JevModel Model=model; internal ReadOnlySpan<sbyte> Input=input,Previous=previous; internal ref JevResult? Result=ref result;
    }
}
