using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Formats.Gguf;

namespace Maomi.LLM.CoreSoak;

internal sealed class SoakProtocol : IDisposable
{
    internal static readonly EngineOptions Options = new() { MaxControlledBytes = 64 * 1024 * 1024, MaxCpuConcurrency = 1, MaxQueuedCompute = 2, MaxSessions = 4, CpuKernels = new() { Mode = CpuKernelMode.Scalar } };
    internal readonly MemoryBudget Budget = new(Options.MaxControlledBytes, Options.MaxSessions, Options.MaxCpuConcurrency, Options.MaxQueuedCompute);
    private readonly SoakAdapter _adapter = new();
    private readonly ModelLoader _loader;
    private readonly string _valid, _malformed;
    internal long Cycles, ZeroChecks, PreAdmissionCancels, QueuedCancels, QueueFullRejections, MalformedInspects, MalformedLoads;
    internal long Builds => _adapter.Builds;
    internal long DisposedProducts => _adapter.DisposedProducts;
    internal SoakProtocol(string fixtures)
    {
        _valid = Path.Combine(fixtures, "jev/maomi-jev-reference.gguf");
        _malformed = Path.Combine(fixtures, "gguf/wrong-magic.gguf");
        _loader = new(Options, Budget, new(_adapter));
    }
    internal static void Require(bool condition, string message) { if (!condition) throw new InvalidOperationException(message); }
    private static void Join(Task task) { Require(task.Wait(TimeSpan.FromSeconds(15)), "Task join timeout."); task.GetAwaiter().GetResult(); }
    private static void Wait(Func<bool> condition) => Require(SpinWait.SpinUntil(condition, TimeSpan.FromSeconds(15)), "Queue checkpoint timeout.");
    private static void Cancelled(Action action)
    {
        try { action(); } catch (OperationCanceledException) { return; }
        throw new InvalidOperationException("Expected cancellation.");
    }
    private void Valid()
    {
        Require(_loader.Inspect(_valid).Capability.Compute == SupportStatus.Supported, "Valid inspect.");
        using (LoadedModel model = _loader.Load(_valid))
        {
            var lease = model.AcquireSessionLease(_adapter);
            using (SoakSession session = new(lease, model.Kernels))
            {
                model.CpuScheduler.Execute(_ => session.Run());
                session.Dispose(); session.Dispose(); lease.Dispose();
            }
            model.Dispose(); model.Dispose();
        }
        _adapter.CheckDisposed();
        using FileStream exclusive = new(_valid, FileMode.Open, FileAccess.Read, FileShare.None);
        Require(exclusive.Length > 0, "Exclusive reopen after disposal.");
    }
    private void Contention()
    {
        CpuScheduler scheduler = Budget.CpuScheduler;
        using ManualResetEventSlim entered = new(), release = new();
        using CancellationTokenSource cancel = new();
        Task owner = Task.Run(() => scheduler.Execute(_ => { entered.Set(); Require(release.Wait(TimeSpan.FromSeconds(15)), "Owner release timeout."); }));
        Task? queued = null, recovery = null;
        try
        {
            Require(entered.Wait(TimeSpan.FromSeconds(15)), "Owner checkpoint timeout.");
            queued = Task.Run(() => Cancelled(() => scheduler.Execute(_ => throw new InvalidOperationException("Cancelled queued callback executed."), cancel.Token)));
            Wait(() => scheduler.QueuedOperations == 1);
            recovery = Task.Run(() => scheduler.Execute(_ => { }));
            Wait(() => scheduler.QueuedOperations == 2);
            try { scheduler.Execute(_ => { }); throw new InvalidOperationException("Queue bound ignored."); }
            catch (EngineException error) when (error.Code == EngineError.BudgetExceeded) { QueueFullRejections++; }
            cancel.Cancel(); Join(queued); QueuedCancels++;
            Require(scheduler.ActiveCompute == 1 && scheduler.QueuedOperations == 1, "Queued cancellation accounting.");
        }
        finally
        {
            release.Set(); Join(owner); if (queued is not null) Join(queued); if (recovery is not null) Join(recovery);
        }
        scheduler.Execute(_ => { });
    }
    internal void Cycle()
    {
        Valid();
        using (CancellationTokenSource cancelled = new())
        {
            cancelled.Cancel(); Cancelled(() => _loader.Load(_valid, cancelled.Token)); PreAdmissionCancels++;
        }
        Contention();
        var invalid = _loader.Inspect(_malformed);
        Require(invalid.Capability.Issues.Count == 1 && invalid.Capability.Issues[0].Code == EngineError.InvalidFormat, "Malformed inspect exact InvalidFormat."); MalformedInspects++;
        try { using var unexpected = _loader.Load(_malformed); throw new InvalidOperationException("Malformed load accepted."); }
        catch (EngineException error) when (error.Code == EngineError.InvalidFormat) { MalformedLoads++; }
        Valid(); Zero(); ZeroChecks++; Cycles++;
    }
    internal void Zero()
    {
        var cpu = Budget.CpuScheduler;
        Require(Budget.ReservedBytes == 0 && Budget.ActiveSessions == 0 && cpu.ActiveCompute == 0 && cpu.QueuedOperations == 0 && cpu.ParallelOperations == 0 && _adapter.Product is null, "Live ledger/owner after cycle.");
        Require(_adapter.Builds == _adapter.DisposedProducts, "Undisposed product.");
    }
    public void Dispose() { Zero(); Budget.CpuScheduler.Dispose(); }
}
