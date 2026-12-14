using Maomi.LLM.Runtime.Memory;
namespace Maomi.LLM.Runtime.Execution;

public static class BufferLifetimePlanner
{
    /// <summary>Deterministic aligned first-fit placement. Simultaneously live buffers never alias;
    /// last==first is still live. Zero-size buffers occupy no space. Planning allocates, execution does not.</summary>
    public static ExecutionPlan Plan(IReadOnlyList<string> operations, IReadOnlyList<BufferLifetime> lifetimes)
    {
        ArgumentNullException.ThrowIfNull(operations); ArgumentNullException.ThrowIfNull(lifetimes);
        string[] ops = operations.ToArray();
        if (ops.Any(string.IsNullOrWhiteSpace)) throw new ArgumentException("Operations require names.", nameof(operations));
        BufferLifetime[] inputs = lifetimes.ToArray(); HashSet<string> names = new(StringComparer.Ordinal);
        int alignment = 1;
        foreach (BufferLifetime life in inputs)
        {
            ArgumentNullException.ThrowIfNull(life);
            if (string.IsNullOrWhiteSpace(life.Name) || !names.Add(life.Name)) throw new ArgumentException("Buffer names must be nonempty and unique.", nameof(lifetimes));
            ArgumentOutOfRangeException.ThrowIfNegative(life.ByteLength); WorkspaceArena.ValidateAlignment(life.Alignment);
            if (life.FirstOperation < 0 || life.LastOperation < life.FirstOperation || life.LastOperation >= ops.Length) throw new ArgumentException("Invalid inclusive operation lifetime.", nameof(lifetimes));
            alignment = Math.Max(alignment, life.Alignment);
        }
        PlannedBuffer[] result = new PlannedBuffer[inputs.Length]; List<PlannedBuffer> active = []; int peak = 0;
        foreach (int index in Enumerable.Range(0, inputs.Length).OrderBy(i => inputs[i].FirstOperation).ThenBy(i => i))
        {
            BufferLifetime life = inputs[index]; active.RemoveAll(p => p.Lifetime.LastOperation < life.FirstOperation);
            int offset = 0;
            if (life.ByteLength > 0)
            {
                foreach (PlannedBuffer other in active.OrderBy(p => p.Offset))
                {
                    offset = Align(offset, life.Alignment);
                    if (life.ByteLength <= other.Offset - offset) break;
                    offset = Math.Max(offset, checked(other.Offset + other.Lifetime.ByteLength));
                }
                offset = Align(offset, life.Alignment); peak = Math.Max(peak, checked(offset + life.ByteLength));
            }
            PlannedBuffer placed = new(life, offset); result[index] = placed;
            if (life.ByteLength > 0) active.Add(placed);
        }
        return new(ops, result, peak, alignment);
    }
    private static int Align(int value, int alignment) => checked(value + alignment - 1) & ~(alignment - 1);
}
