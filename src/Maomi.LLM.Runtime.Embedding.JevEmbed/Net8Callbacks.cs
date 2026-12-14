#if NET8_0
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Memory;

namespace Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

// .NET 8 cannot pass stack-only state as a generic argument.
internal static class Net8Callbacks
{
    internal delegate void JevEmbedSessionRunStateCpu(JevEmbedSession.RunState state, CancellationToken token);
    internal static void Execute(this CpuScheduler scheduler, JevEmbedSession.RunState state,
        JevEmbedSessionRunStateCpu callback, CancellationToken token)
    {
        using var permit = scheduler.Acquire(token);
        token.ThrowIfCancellationRequested();
        callback(state, token);
    }

    internal delegate void JevEmbedSessionRunStateLease(JevEmbedConstants constants, JevEmbedSession.RunState state);
    internal static void WithConstants(this ModelLease<JevEmbedProfile, JevEmbedConstants> owner,
        JevEmbedSessionRunStateLease callback, JevEmbedSession.RunState state)
    {
        using var hold = owner.HoldConstants(out JevEmbedConstants constants);
        callback(constants, state);
    }

    internal delegate void JevEmbedSessionConstantStateSession(Span<byte> bytes, JevEmbedSession.ConstantState state);
    internal static void WithWorkspaceBytes(this JevEmbedSession owner, WorkspaceArena workspace, int offset, int count,
        JevEmbedSessionConstantStateSession callback, JevEmbedSession.ConstantState state)
    {
        using var hold = owner.HoldWorkspace(workspace, offset, count, out var bytes);
        callback(bytes, state);
    }

    internal delegate void JevEmbedModelTensorStateTensor(ReadOnlySpan<byte> bytes, JevEmbedModel.TensorState state);
    internal static void WithTensorBytes(this ModelLease owner, int slot, long offset, int count,
        JevEmbedModelTensorStateTensor callback, JevEmbedModel.TensorState state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }
}
#endif
