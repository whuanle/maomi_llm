using Maomi.LLM.Runtime.Memory;
namespace Maomi.LLM.Runtime.Execution;

/// <summary>Inclusive operation indices. No implicit in-place/alias permissions are granted.</summary>
public sealed record BufferLifetime(string Name, int ByteLength, int Alignment, int FirstOperation, int LastOperation);
public sealed record PlannedBuffer(BufferLifetime Lifetime, int Offset);

/// <summary>A fixed operation sequence and buffer placements, not a model interpreter.</summary>
public sealed class ExecutionPlan
{
    internal ExecutionPlan(string[] operations, PlannedBuffer[] buffers, int peak, int alignment)
    { Operations = Array.AsReadOnly(operations); Buffers = Array.AsReadOnly(buffers); PeakWorkspaceBytes = peak; Alignment = alignment; }
    public IReadOnlyList<string> Operations { get; }
    public IReadOnlyList<PlannedBuffer> Buffers { get; }
    public int PeakWorkspaceBytes { get; }
    public int Alignment { get; }
    public WorkspaceArena CreateWorkspace(MemoryBudget budget, CancellationToken cancellationToken = default) => new(budget, PeakWorkspaceBytes, Alignment, cancellationToken);
}
