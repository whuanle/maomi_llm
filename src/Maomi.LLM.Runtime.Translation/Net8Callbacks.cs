#if NET8_0
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Translation;

// .NET 8 cannot pass stack-only state as a generic argument.
internal static class Net8Callbacks
{
    internal delegate void Bf16ParallelProjectionBorrowTensor(ReadOnlySpan<byte> bytes, Bf16ParallelProjection.Borrow state);
    internal static void WithTensorBytes(this InferenceContext owner, int slot, long offset, int count,
        Bf16ParallelProjectionBorrowTensor callback, Bf16ParallelProjection.Borrow state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }

    internal delegate void QuantProjectionStateTensor(ReadOnlySpan<byte> bytes, QuantProjection.State state);
    internal static void WithTensorBytes(this InferenceContext owner, int slot, long offset, int count,
        QuantProjectionStateTensor callback, QuantProjection.State state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }

    internal delegate void QuantizedGateBorrowTensor(ReadOnlySpan<byte> bytes, QuantizedGate.Borrow state);
    internal static void WithTensorBytes(this InferenceContext owner, int slot, long offset, int count,
        QuantizedGateBorrowTensor callback, QuantizedGate.Borrow state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }

    internal delegate void WorkspaceStep<TInput, TResult, TConstants>(Span<byte> bytes,
        Bf16BatchOperation<TInput, TResult, TConstants>.Step state) where TConstants : LoadedModelConstants;
    internal static void WithWorkspace<TInput, TResult, TConstants>(this InferenceContext context, int offset, int count,
        WorkspaceStep<TInput, TResult, TConstants> callback, Bf16BatchOperation<TInput, TResult, TConstants>.Step state)
        where TConstants : LoadedModelConstants => callback(context.BorrowWorkspace(offset, count), state);

    internal delegate void ConstantsStep<TInput, TResult, TConstants>(TConstants constants,
        Bf16BatchOperation<TInput, TResult, TConstants>.Step state) where TConstants : LoadedModelConstants;
    internal static void WithConstants<TInput, TResult, TConstants>(this InferenceContext context,
        ConstantsStep<TInput, TResult, TConstants> callback, Bf16BatchOperation<TInput, TResult, TConstants>.Step state)
        where TConstants : LoadedModelConstants
    {
        using var hold = context.HoldConstants(out TConstants constants);
        callback(constants, state);
    }
}
#endif
