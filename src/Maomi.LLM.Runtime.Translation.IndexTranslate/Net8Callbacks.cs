#if NET8_0
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

// .NET 8 cannot pass stack-only state as a generic argument.
internal static class Net8Callbacks
{
    internal delegate void IndexTranslateTranslationProgramStepStateConstants(IndexTranslateConstants constants, IndexTranslateTranslationProgram.StepState state);
    internal static void WithConstants(this InferenceContext owner,
        IndexTranslateTranslationProgramStepStateConstants callback, IndexTranslateTranslationProgram.StepState state)
    {
        using var hold = owner.HoldConstants(out IndexTranslateConstants constants);
        callback(constants, state);
    }

    internal delegate void IndexTranslateModelDecodeStateTensor(ReadOnlySpan<byte> bytes, IndexTranslateModel.DecodeState state);
    internal static void WithTensorBytes(this InferenceContext owner, int slot, long offset, int count,
        IndexTranslateModelDecodeStateTensor callback, IndexTranslateModel.DecodeState state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }

    internal delegate void IndexTranslateModelNormStateTensor(ReadOnlySpan<byte> bytes, IndexTranslateModel.NormState state);
    internal static void WithTensorBytes(this InferenceContext owner, int slot, long offset, int count,
        IndexTranslateModelNormStateTensor callback, IndexTranslateModel.NormState state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }

    internal delegate void IndexTranslateModelProjectionStateTensor(ReadOnlySpan<byte> bytes, IndexTranslateModel.ProjectionState state);
    internal static void WithTensorBytes(this InferenceContext owner, int slot, long offset, int count,
        IndexTranslateModelProjectionStateTensor callback, IndexTranslateModel.ProjectionState state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }

    internal delegate void IndexTranslateTranslationProgramForwardStateWorkspace(Span<byte> bytes, IndexTranslateTranslationProgram.ForwardState state);
    internal static void WithWorkspace(this InferenceContext context, int offset, int count,
        IndexTranslateTranslationProgramForwardStateWorkspace callback, IndexTranslateTranslationProgram.ForwardState state)
    {
        callback(context.BorrowWorkspace(offset, count), state);
    }
}
#endif
