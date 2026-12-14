#if NET8_0
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Embedding.Encoders;

// .NET 8 cannot pass stack-only state as a generic argument.
internal static class Net8Callbacks
{
    internal delegate void EncoderProgramRunConstants(EncoderConstants constants, EncoderProgram.Run state);
    internal static void WithConstants(this InferenceContext owner,
        EncoderProgramRunConstants callback, EncoderProgram.Run state)
    {
        using var hold = owner.HoldConstants(out EncoderConstants constants);
        callback(constants, state);
    }

    internal delegate void EncoderMathAttentionStateTensor(ReadOnlySpan<byte> bytes, EncoderMath.AttentionState state);
    internal static void WithTensorBytes(this InferenceContext owner, int slot, long offset, int count,
        EncoderMathAttentionStateTensor callback, EncoderMath.AttentionState state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }

    internal delegate void EncoderMathTensorStateTensor(ReadOnlySpan<byte> bytes, EncoderMath.TensorState state);
    internal static void WithTensorBytes(this InferenceContext owner, int slot, long offset, int count,
        EncoderMathTensorStateTensor callback, EncoderMath.TensorState state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }

    internal delegate void EncoderProgramNestedWorkspace(Span<byte> bytes, EncoderProgram.Nested state);
    internal static void WithWorkspace(this InferenceContext context, int offset, int count,
        EncoderProgramNestedWorkspace callback, EncoderProgram.Nested state)
    {
        callback(context.BorrowWorkspace(offset, count), state);
    }
}
#endif
