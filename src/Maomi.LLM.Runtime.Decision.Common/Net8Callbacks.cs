#if NET8_0
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Decision;

// .NET 8 cannot pass stack-only state as a generic argument.
internal static class Net8Callbacks
{
    internal delegate void CpuDecisionMathProjectionTensor(ReadOnlySpan<byte> bytes, CpuDecisionMath.Projection state);
    internal static void WithTensorBytes(this InferenceContext owner, int slot, long offset, int count,
        CpuDecisionMathProjectionTensor callback, CpuDecisionMath.Projection state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }

    internal delegate void DecisionModelConstantsTokenizerBuildTensor(ReadOnlySpan<byte> bytes, DecisionModelConstants.TokenizerBuild state);
    internal static void WithTensorBytes(this ModelLoadContext owner, int slot, long offset, int count,
        DecisionModelConstantsTokenizerBuildTensor callback, DecisionModelConstants.TokenizerBuild state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }

    internal delegate void FloatTensorAction(ReadOnlySpan<byte> bytes, Span<float> state);
    internal static void WithTensorBytes(this InferenceContext owner, int slot, long offset, int count,
        FloatTensorAction callback, Span<float> state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }

    internal static void WithTensorBytes(this ModelLoadContext owner, int slot, long offset, int count,
        FloatTensorAction callback, Span<float> state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }
}
#endif
