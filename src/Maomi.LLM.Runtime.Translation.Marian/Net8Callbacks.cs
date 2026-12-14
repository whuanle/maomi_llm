#if NET8_0
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Translation.Marian;

// .NET 8 cannot pass stack-only state as a generic argument.
internal static class Net8Callbacks
{
    internal delegate void MarianTranslationProgramStepStateConstants(MarianConstants constants, MarianTranslationProgram.StepState state);
    internal static void WithConstants(this InferenceContext owner,
        MarianTranslationProgramStepStateConstants callback, MarianTranslationProgram.StepState state)
    {
        using var hold = owner.HoldConstants(out MarianConstants constants);
        callback(constants, state);
    }

    internal delegate void MarianModelStateTensor(ReadOnlySpan<byte> bytes, MarianModel.State state);
    internal static void WithTensorBytes(this InferenceContext owner, int slot, long offset, int count,
        MarianModelStateTensor callback, MarianModel.State state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }

    internal delegate void MarianTranslationProgramConstantStateWorkspace(Span<byte> bytes, MarianTranslationProgram.ConstantState state);
    internal static void WithWorkspace(this InferenceContext context, int offset, int count,
        MarianTranslationProgramConstantStateWorkspace callback, MarianTranslationProgram.ConstantState state)
    {
        callback(context.BorrowWorkspace(offset, count), state);
    }
}
#endif
