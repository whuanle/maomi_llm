using Maomi.LLM.Runtime.Execution;

#if JEVOS_V5
namespace Maomi.LLM.Runtime.Models.Jev.JevOS.V5;
#else
namespace Maomi.LLM.Runtime.Models.Jev.JevOS;
#endif

internal sealed class JevOsParallelProjection(CpuScheduler scheduler, CpuKernelDispatch kernels)
    : ParallelProjection(scheduler, Math.Min(4, scheduler.MaxConcurrency))
{
    internal JevHeadWork Work { get; } = new(scheduler, kernels, JevOsModel.Heads);

    private uint _type;
    private bool _foldGate;
    internal bool TryProject(uint type, ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, bool foldGate, CancellationToken ct)
    {
        if (rows < 1) return false;
        int width = input.Length / rows;
        _foldGate = foldGate;
        _type = type; // Owned by one operation, stable until all column workers join.
        return width is > 0 and <= JevOsProfile.FeedForward && width % 32 == 0 &&
            TryRun(weights, input, output, rows, JevOsQuant.RowBytes(type, width), ct);
    }

    protected override void ProjectColumns(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, int stride, int count, CancellationToken ct)
    {
        // Each participating thread decodes its own four-row panel. The serial
        // workspace tile cannot be shared by concurrent column ranges.
        int width = input.Length / rows;
        Span<float> panel = stackalloc float[4 * width];
        JevOsProjection.Run(kernels, _type, weights, input, output, panel, rows, stride, count, _foldGate, ct);
    }
}
