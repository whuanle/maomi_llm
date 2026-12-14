#if NET8_0
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;

// .NET 8 cannot pass stack-only state as a generic argument.
internal static class Net8Callbacks
{
    internal delegate void PpOcrV4RecProgramRunStateConstants(FixedGraphConstants constants, PpOcrV4RecProgram.RunState state);
    internal static void WithConstants(this InferenceContext owner,
        PpOcrV4RecProgramRunStateConstants callback, PpOcrV4RecProgram.RunState state)
    {
        using var hold = owner.HoldConstants(out FixedGraphConstants constants);
        callback(constants, state);
    }

    internal delegate void PpOcrV4RecSessionRunStateCpu(PpOcrV4RecSession.RunState state, CancellationToken token);
    internal static void Execute(this CpuScheduler scheduler, PpOcrV4RecSession.RunState state,
        PpOcrV4RecSessionRunStateCpu callback, CancellationToken token)
    {
        using var permit = scheduler.Acquire(token);
        token.ThrowIfCancellationRequested();
        callback(state, token);
    }

    internal delegate void PpOcrV4RecSessionRunStateLease(FixedGraphConstants constants, PpOcrV4RecSession.RunState state);
    internal static void WithConstants(this ModelLease<FixedGraphPlanProfile, FixedGraphConstants> owner,
        PpOcrV4RecSessionRunStateLease callback, PpOcrV4RecSession.RunState state)
    {
        using var hold = owner.HoldConstants(out FixedGraphConstants constants);
        callback(constants, state);
    }

    internal delegate void PpOcrV4RecSessionConstantStateSession(Span<byte> bytes, PpOcrV4RecSession.ConstantState state);
    internal static void WithWorkspaceBytes(this PpOcrV4RecSession owner, WorkspaceArena workspace, int offset, int count,
        PpOcrV4RecSessionConstantStateSession callback, PpOcrV4RecSession.ConstantState state)
    {
        using var hold = owner.HoldWorkspace(workspace, offset, count, out var bytes);
        callback(bytes, state);
    }

    internal delegate void PpOcrV4RecProgramConstantStateWorkspace(Span<byte> bytes, PpOcrV4RecProgram.ConstantState state);
    internal static void WithWorkspace(this InferenceContext context, int offset, int count,
        PpOcrV4RecProgramConstantStateWorkspace callback, PpOcrV4RecProgram.ConstantState state)
    {
        callback(context.BorrowWorkspace(offset, count), state);
    }
}
#endif
