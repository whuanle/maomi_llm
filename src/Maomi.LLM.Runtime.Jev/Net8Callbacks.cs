#if NET8_0
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Memory;

namespace Maomi.LLM.Runtime.Models.Jev;

// .NET 8 cannot pass stack-only state as a generic argument.
internal static class Net8Callbacks
{
    internal delegate void JevModelEncodeStateCpu(JevModel.EncodeState state, CancellationToken token);
    internal static void Execute(this CpuScheduler scheduler, JevModel.EncodeState state,
        JevModelEncodeStateCpu callback, CancellationToken token)
    {
        using var permit = scheduler.Acquire(token);
        token.ThrowIfCancellationRequested();
        callback(state, token);
    }

    internal delegate void JevModelEventStateCpu(JevModel.EventState state, CancellationToken token);
    internal static void Execute(this CpuScheduler scheduler, JevModel.EventState state,
        JevModelEventStateCpu callback, CancellationToken token)
    {
        using var permit = scheduler.Acquire(token);
        token.ThrowIfCancellationRequested();
        callback(state, token);
    }

    internal delegate void JevModelForwardStateCpu(JevModel.ForwardState state, CancellationToken token);
    internal static void Execute(this CpuScheduler scheduler, JevModel.ForwardState state,
        JevModelForwardStateCpu callback, CancellationToken token)
    {
        using var permit = scheduler.Acquire(token);
        token.ThrowIfCancellationRequested();
        callback(state, token);
    }

    internal delegate void JevFeatureEncoderEmbeddingReadTensor(ReadOnlySpan<byte> bytes, JevFeatureEncoder.EmbeddingRead state);
    internal static void WithTensorBytes(this ModelLease owner, int slot, long offset, int count,
        JevFeatureEncoderEmbeddingReadTensor callback, JevFeatureEncoder.EmbeddingRead state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }

    internal delegate void JevScalarKernelDenseReadTensor(ReadOnlySpan<byte> bytes, JevScalarKernel.DenseRead state);
    internal static void WithTensorBytes(this ModelLease owner, int slot, long offset, int count,
        JevScalarKernelDenseReadTensor callback, JevScalarKernel.DenseRead state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }
}
#endif
