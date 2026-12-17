#if NET8_0
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;

#if JEVOS_V5
namespace Maomi.LLM.Runtime.Models.Jev.JevOS.V5;
#else
namespace Maomi.LLM.Runtime.Models.Jev.JevOS;
#endif

// .NET 8 cannot pass stack-only state as a generic argument.
internal static class Net8Callbacks
{
    internal delegate void JevOsInferenceProgramOperationBatchStepConstants(JevOsConstants constants, JevOsInferenceProgram.Operation.BatchStep state);
    internal static void WithConstants(this InferenceContext owner,
        JevOsInferenceProgramOperationBatchStepConstants callback, JevOsInferenceProgram.Operation.BatchStep state)
    {
        using var hold = owner.HoldConstants(out JevOsConstants constants);
        callback(constants, state);
    }

    internal delegate void JevOsInferenceProgramOperationForwardStateConstants(JevOsConstants constants, JevOsInferenceProgram.Operation.ForwardState state);
    internal static void WithConstants(this InferenceContext owner,
        JevOsInferenceProgramOperationForwardStateConstants callback, JevOsInferenceProgram.Operation.ForwardState state)
    {
        using var hold = owner.HoldConstants(out JevOsConstants constants);
        callback(constants, state);
    }

    internal delegate void JevOsModelHeadTensor(ReadOnlySpan<byte> bytes, JevOsModel.Head state);
    internal static void WithTensorBytes(this InferenceContext owner, int slot, long offset, int count,
        JevOsModelHeadTensor callback, JevOsModel.Head state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }

    internal delegate void JevOsModelProjectionTensor(ReadOnlySpan<byte> bytes, JevOsModel.Projection state);
    internal static void WithTensorBytes(this InferenceContext owner, int slot, long offset, int count,
        JevOsModelProjectionTensor callback, JevOsModel.Projection state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }

    internal delegate void FloatTensorAction(ReadOnlySpan<byte> bytes, Span<float> state);
    internal static void WithTensorBytes(this ModelLoadContext owner, int slot, long offset, int count,
        FloatTensorAction callback, Span<float> state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }

    internal delegate void JevOsInferenceProgramOperationBatchStepWorkspace(Span<byte> bytes, JevOsInferenceProgram.Operation.BatchStep state);
    internal static void WithWorkspace(this InferenceContext context, int offset, int count,
        JevOsInferenceProgramOperationBatchStepWorkspace callback, JevOsInferenceProgram.Operation.BatchStep state)
    {
        callback(context.BorrowWorkspace(offset, count), state);
    }

    internal delegate void JevOsInferenceProgramOperationComputeStateWorkspace(Span<byte> bytes, JevOsInferenceProgram.Operation.ComputeState state);
    internal static void WithWorkspace(this InferenceContext context, int offset, int count,
        JevOsInferenceProgramOperationComputeStateWorkspace callback, JevOsInferenceProgram.Operation.ComputeState state)
    {
        callback(context.BorrowWorkspace(offset, count), state);
    }
}
#endif
