#if NET8_0
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Translation.Hunyuan;

// .NET 8 cannot pass stack-only state as a generic argument.
internal static class Net8Callbacks
{
    internal delegate void HunyuanTranslationProgramStepStateConstants(HunyuanConstants constants, HunyuanTranslationProgram.StepState state);
    internal static void WithConstants(this InferenceContext owner,
        HunyuanTranslationProgramStepStateConstants callback, HunyuanTranslationProgram.StepState state)
    {
        using var hold = owner.HoldConstants(out HunyuanConstants constants);
        callback(constants, state);
    }

    internal delegate void HunyuanModelDecodeStateTensor(ReadOnlySpan<byte> bytes, HunyuanModel.DecodeState state);
    internal static void WithTensorBytes(this InferenceContext owner, int slot, long offset, int count,
        HunyuanModelDecodeStateTensor callback, HunyuanModel.DecodeState state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }

    internal delegate void HunyuanModelNormStateTensor(ReadOnlySpan<byte> bytes, HunyuanModel.NormState state);
    internal static void WithTensorBytes(this InferenceContext owner, int slot, long offset, int count,
        HunyuanModelNormStateTensor callback, HunyuanModel.NormState state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }

    internal delegate void HunyuanModelProjectionStateTensor(ReadOnlySpan<byte> bytes, HunyuanModel.ProjectionState state);
    internal static void WithTensorBytes(this InferenceContext owner, int slot, long offset, int count,
        HunyuanModelProjectionStateTensor callback, HunyuanModel.ProjectionState state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }

    internal delegate void HunyuanTranslationProgramForwardStateWorkspace(Span<byte> bytes, HunyuanTranslationProgram.ForwardState state);
    internal static void WithWorkspace(this InferenceContext context, int offset, int count,
        HunyuanTranslationProgramForwardStateWorkspace callback, HunyuanTranslationProgram.ForwardState state)
    {
        callback(context.BorrowWorkspace(offset, count), state);
    }
}
#endif
