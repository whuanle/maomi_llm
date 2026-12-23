using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Jev.JevOS.V5;

internal sealed class JevOsParallelProjection(CpuScheduler scheduler, CpuKernelDispatch kernels)
    : ParallelProjection(scheduler, Math.Min(4, scheduler.MaxConcurrency))
{
    internal JevHeadWork Work { get; } = new(scheduler, kernels);
    internal JevOsAttentionWorkers Attention { get; } = new(scheduler);

    private bool _foldGate;
    private bool _int8, _packed;

    internal bool TryProjectInt8(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, bool foldGate, bool packed, CancellationToken ct)
    {
        _packed = packed;
        _foldGate = foldGate;
        _int8 = true;
        int groups = input.Length / rows / (JevOsActivations.GroupBytes / sizeof(float));
        return TryRun(weights, input, output, rows, groups * (packed ? JevOsPackedWeights.BytesPerColumn : 34), ct, 512 * 1024);
    }

    internal bool TryProject(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, bool foldGate, CancellationToken ct)
    {
        _int8 = false;
        if (rows < 1) return false;
        int width = input.Length / rows;
        _foldGate = foldGate;
        return width is > 0 and <= JevOsProfile.FeedForward && width % 32 == 0 &&
            TryRun(weights, input, output, rows, JevOsQuant.RowBytes(width), ct, 2 * 1024 * 1024);
    }

    protected override void Drain()
    {
        using var placement = new PerformanceCoreScope();
        base.Drain();
    }

    [System.Runtime.CompilerServices.SkipLocalsInit]
    protected override unsafe void ProjectColumns(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, int stride, int count, CancellationToken ct)
    {
        if (_int8)
        {
            JevOsInt8Projection.Run(kernels, weights, input, output, rows, stride, count, _foldGate, _packed, ct);
            return;
        }
        // Each participating thread decodes its own four-row panel. The serial
        // workspace tile cannot be shared by concurrent column ranges.
        int width = input.Length / rows;
        float* scratch = stackalloc float[4 * width + 7];
        Span<float> panel = new((void*)(((nuint)scratch + 31) & ~(nuint)31), 4 * width);
        JevOsProjection.Run(kernels, weights, input, output, panel, rows, stride, count, _foldGate, ct);
    }
}
