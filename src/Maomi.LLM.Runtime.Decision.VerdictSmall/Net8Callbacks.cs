#if NET8_0
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Decision.VerdictSmall;

// .NET 8 cannot pass stack-only state as a generic argument.
internal static class Net8Callbacks
{
    internal delegate void ProjectionTensor(ReadOnlySpan<byte> bytes, VerdictProjection.State state);
    internal static void WithTensorBytes(this InferenceContext context, int slot, long offset, int count,
        ProjectionTensor callback, VerdictProjection.State state)
    {
        using var read = context.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }

    internal delegate void VerdictSmallProgramOperationForwardStateConstants(DecisionModelConstants constants, VerdictSmallProgram.Operation.ForwardState state);
    internal static void WithConstants(this InferenceContext owner,
        VerdictSmallProgramOperationForwardStateConstants callback, VerdictSmallProgram.Operation.ForwardState state)
    {
        using var hold = owner.HoldConstants(out DecisionModelConstants constants);
        callback(constants, state);
    }

    internal delegate void VerdictSmallProgramOperationInitializeStateConstants(DecisionModelConstants constants, VerdictSmallProgram.Operation.InitializeState state);
    internal static void WithConstants(this InferenceContext owner,
        VerdictSmallProgramOperationInitializeStateConstants callback, VerdictSmallProgram.Operation.InitializeState state)
    {
        using var hold = owner.HoldConstants(out DecisionModelConstants constants);
        callback(constants, state);
    }

    internal delegate void VerdictSmallProgramOperationComputeStateWorkspace(Span<byte> bytes, VerdictSmallProgram.Operation.ComputeState state);
    internal static void WithWorkspace(this InferenceContext context, int offset, int count,
        VerdictSmallProgramOperationComputeStateWorkspace callback, VerdictSmallProgram.Operation.ComputeState state)
    {
        callback(context.BorrowWorkspace(offset, count), state);
    }
}
#endif
