#if NET8_0
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Onnx;

// .NET 8 cannot pass stack-only state as a generic argument.
internal static class Net8Callbacks
{
    internal delegate void OnnxSessionRequestCpu(OnnxSession.Request state, CancellationToken token);
    internal static void Execute(this CpuScheduler scheduler, OnnxSession.Request state,
        OnnxSessionRequestCpu callback, CancellationToken token)
    {
        using var permit = scheduler.Acquire(token);
        token.ThrowIfCancellationRequested();
        callback(state, token);
    }

    internal delegate void OnnxTokenSessionRequestCpu(OnnxTokenSession.Request state, CancellationToken token);
    internal static void Execute(this CpuScheduler scheduler, OnnxTokenSession.Request state,
        OnnxTokenSessionRequestCpu callback, CancellationToken token)
    {
        using var permit = scheduler.Acquire(token);
        token.ThrowIfCancellationRequested();
        callback(state, token);
    }

    internal delegate void OnnxTop1SessionRequestCpu(OnnxTop1Session.Request state, CancellationToken token);
    internal static void Execute(this CpuScheduler scheduler, OnnxTop1Session.Request state,
        OnnxTop1SessionRequestCpu callback, CancellationToken token)
    {
        using var permit = scheduler.Acquire(token);
        token.ThrowIfCancellationRequested();
        callback(state, token);
    }
}
#endif
