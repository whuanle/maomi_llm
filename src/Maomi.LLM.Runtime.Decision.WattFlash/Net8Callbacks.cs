#if NET8_0
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Decision.WattFlash;

// .NET 8 cannot pass stack-only state as a generic argument.
internal static class Net8Callbacks
{
    internal delegate void ProjectionTensor(ReadOnlySpan<byte> bytes, WattProjection.Request state);
    internal static void WithTensorBytes(this InferenceContext owner, int slot, long offset, int count,
        ProjectionTensor callback, WattProjection.Request state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }

    internal delegate void WattFlashProgramOperationForwardStateConstants(DecisionModelConstants constants, WattFlashProgram.Operation.ForwardState state);
    internal static void WithConstants(this InferenceContext owner,
        WattFlashProgramOperationForwardStateConstants callback, WattFlashProgram.Operation.ForwardState state)
    {
        using var hold = owner.HoldConstants(out DecisionModelConstants constants);
        callback(constants, state);
    }

    internal delegate void WattFlashProgramOperationInitializeStateConstants(DecisionModelConstants constants, WattFlashProgram.Operation.InitializeState state);
    internal static void WithConstants(this InferenceContext owner,
        WattFlashProgramOperationInitializeStateConstants callback, WattFlashProgram.Operation.InitializeState state)
    {
        using var hold = owner.HoldConstants(out DecisionModelConstants constants);
        callback(constants, state);
    }

    internal delegate void WattFlashProgramOperationComputeStateWorkspace(Span<byte> bytes, WattFlashProgram.Operation.ComputeState state);
    internal static void WithWorkspace(this InferenceContext context, int offset, int count,
        WattFlashProgramOperationComputeStateWorkspace callback, WattFlashProgram.Operation.ComputeState state)
    {
        callback(context.BorrowWorkspace(offset, count), state);
    }
}
#endif
