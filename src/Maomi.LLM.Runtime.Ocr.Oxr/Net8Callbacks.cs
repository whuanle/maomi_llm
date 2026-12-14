#if NET8_0
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Ocr.Oxr;

// .NET 8 cannot pass stack-only state as a generic argument.
internal static class Net8Callbacks
{
    internal delegate void OxrProgramRunStateConstants(OxrConstants constants, OxrProgram.RunState state);
    internal static void WithConstants(this InferenceContext owner,
        OxrProgramRunStateConstants callback, OxrProgram.RunState state)
    {
        using var hold = owner.HoldConstants(out OxrConstants constants);
        callback(constants, state);
    }

    internal delegate void OxrMathDecodeStateTensor(ReadOnlySpan<byte> bytes, OxrMath.DecodeState state);
    internal static void WithTensorBytes(this InferenceContext owner, int slot, long offset, int count,
        OxrMathDecodeStateTensor callback, OxrMath.DecodeState state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }

    internal delegate void OxrMathLinearStateTensor(ReadOnlySpan<byte> bytes, OxrMath.LinearState state);
    internal static void WithTensorBytes(this InferenceContext owner, int slot, long offset, int count,
        OxrMathLinearStateTensor callback, OxrMath.LinearState state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }

    internal delegate void OxrMathVisualStateTensor(ReadOnlySpan<byte> bytes, OxrMath.VisualState state);
    internal static void WithTensorBytes(this InferenceContext owner, int slot, long offset, int count,
        OxrMathVisualStateTensor callback, OxrMath.VisualState state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }

    internal delegate void OxrProgramConstantStateWorkspace(Span<byte> bytes, OxrProgram.ConstantState state);
    internal static void WithWorkspace(this InferenceContext context, int offset, int count,
        OxrProgramConstantStateWorkspace callback, OxrProgram.ConstantState state)
    {
        callback(context.BorrowWorkspace(offset, count), state);
    }
}
#endif
