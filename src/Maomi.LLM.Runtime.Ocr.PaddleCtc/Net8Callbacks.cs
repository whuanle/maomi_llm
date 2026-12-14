#if NET8_0
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Memory;

namespace Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

// .NET 8 cannot pass stack-only state as a generic argument.
internal static class Net8Callbacks
{
    internal delegate void PaddleCtcProgramRunStateConstants(FixedGraphConstants constants, PaddleCtcProgram.RunState state);
    internal static void WithConstants(this InferenceContext owner,
        PaddleCtcProgramRunStateConstants callback, PaddleCtcProgram.RunState state)
    {
        using var hold = owner.HoldConstants(out FixedGraphConstants constants);
        callback(constants, state);
    }

    internal delegate void PaddleCtcRecognitionSessionRunStateCpu(PaddleCtcRecognitionSession.RunState state, CancellationToken token);
    internal static void Execute(this CpuScheduler scheduler, PaddleCtcRecognitionSession.RunState state,
        PaddleCtcRecognitionSessionRunStateCpu callback, CancellationToken token)
    {
        using var permit = scheduler.Acquire(token);
        token.ThrowIfCancellationRequested();
        callback(state, token);
    }

    internal delegate void PaddleCtcRecognitionSessionRunStateLease(FixedGraphConstants constants, PaddleCtcRecognitionSession.RunState state);
    internal static void WithConstants(this ModelLease<FixedGraphPlanProfile, FixedGraphConstants> owner,
        PaddleCtcRecognitionSessionRunStateLease callback, PaddleCtcRecognitionSession.RunState state)
    {
        using var hold = owner.HoldConstants(out FixedGraphConstants constants);
        callback(constants, state);
    }

    internal delegate void PaddleCtcRecognitionSessionConstantStateSession(Span<byte> bytes, PaddleCtcRecognitionSession.ConstantState state);
    internal static void WithWorkspaceBytes(this PaddleCtcRecognitionSession owner, WorkspaceArena workspace, int offset, int count,
        PaddleCtcRecognitionSessionConstantStateSession callback, PaddleCtcRecognitionSession.ConstantState state)
    {
        using var hold = owner.HoldWorkspace(workspace, offset, count, out var bytes);
        callback(bytes, state);
    }

    internal delegate void FixedGraphExecutorBindingTensor(ReadOnlySpan<byte> bytes, FixedGraphExecutor.Binding state);
    internal static void WithTensorBytes(this InferenceContext owner, int slot, long offset, int count,
        FixedGraphExecutorBindingTensor callback, FixedGraphExecutor.Binding state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }

    internal static void WithTensorBytes(this ModelLease owner, int slot, long offset, int count,
        FixedGraphExecutorBindingTensor callback, FixedGraphExecutor.Binding state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }

    internal delegate void PaddleCtcProgramConstantStateWorkspace(Span<byte> bytes, PaddleCtcProgram.ConstantState state);
    internal static void WithWorkspace(this InferenceContext context, int offset, int count,
        PaddleCtcProgramConstantStateWorkspace callback, PaddleCtcProgram.ConstantState state)
    {
        callback(context.BorrowWorkspace(offset, count), state);
    }
}
#endif
