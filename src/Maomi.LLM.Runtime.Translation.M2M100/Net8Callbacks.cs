#if NET8_0
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Translation.M2M100;

// .NET 8 cannot pass stack-only state as a generic argument.
internal static class Net8Callbacks
{
    internal delegate void M2M100TranslationProgramStepArgsConstants(M2M100Constants constants, M2M100TranslationProgram.StepArgs state);
    internal static void WithConstants(this InferenceContext owner,
        M2M100TranslationProgramStepArgsConstants callback, M2M100TranslationProgram.StepArgs state)
    {
        using var hold = owner.HoldConstants(out M2M100Constants constants);
        callback(constants, state);
    }

    internal delegate void M2M100ModelEmbeddingRowTensor(ReadOnlySpan<byte> bytes, M2M100Model.EmbeddingRow state);
    internal static void WithTensorBytes(this InferenceContext owner, int slot, long offset, int count,
        M2M100ModelEmbeddingRowTensor callback, M2M100Model.EmbeddingRow state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }

    internal delegate void M2M100ModelNormStateTensor(ReadOnlySpan<byte> bytes, M2M100Model.NormState state);
    internal static void WithTensorBytes(this InferenceContext owner, int slot, long offset, int count,
        M2M100ModelNormStateTensor callback, M2M100Model.NormState state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }

    internal delegate void M2M100ModelProjectionStateTensor(ReadOnlySpan<byte> bytes, M2M100Model.ProjectionState state);
    internal static void WithTensorBytes(this InferenceContext owner, int slot, long offset, int count,
        M2M100ModelProjectionStateTensor callback, M2M100Model.ProjectionState state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }

    internal delegate void M2M100TranslationProgramForwardArgsWorkspace(Span<byte> bytes, M2M100TranslationProgram.ForwardArgs state);
    internal static void WithWorkspace(this InferenceContext context, int offset, int count,
        M2M100TranslationProgramForwardArgsWorkspace callback, M2M100TranslationProgram.ForwardArgs state)
    {
        callback(context.BorrowWorkspace(offset, count), state);
    }
}
#endif
