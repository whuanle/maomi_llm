#if NET8_0
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Translation.Plamo;

// .NET 8 cannot pass stack-only state as a generic argument.
internal static class Net8Callbacks
{
    internal delegate void PlamoTranslationProgramStepStateConstants(PlamoConstants constants, PlamoTranslationProgram.StepState state);
    internal static void WithConstants(this InferenceContext owner,
        PlamoTranslationProgramStepStateConstants callback, PlamoTranslationProgram.StepState state)
    {
        using var hold = owner.HoldConstants(out PlamoConstants constants);
        callback(constants, state);
    }

    internal delegate void PlamoModelDecodeStateTensor(ReadOnlySpan<byte> bytes, PlamoModel.DecodeState state);
    internal static void WithTensorBytes(this InferenceContext owner, int slot, long offset, int count,
        PlamoModelDecodeStateTensor callback, PlamoModel.DecodeState state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }

    internal delegate void PlamoModelNormStateTensor(ReadOnlySpan<byte> bytes, PlamoModel.NormState state);
    internal static void WithTensorBytes(this InferenceContext owner, int slot, long offset, int count,
        PlamoModelNormStateTensor callback, PlamoModel.NormState state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }

    internal delegate void PlamoModelProjectionStateTensor(ReadOnlySpan<byte> bytes, PlamoModel.ProjectionState state);
    internal static void WithTensorBytes(this InferenceContext owner, int slot, long offset, int count,
        PlamoModelProjectionStateTensor callback, PlamoModel.ProjectionState state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }

    internal delegate void PlamoTranslationProgramForwardStateWorkspace(Span<byte> bytes, PlamoTranslationProgram.ForwardState state);
    internal static void WithWorkspace(this InferenceContext context, int offset, int count,
        PlamoTranslationProgramForwardStateWorkspace callback, PlamoTranslationProgram.ForwardState state)
    {
        callback(context.BorrowWorkspace(offset, count), state);
    }
}
#endif
