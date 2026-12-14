using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;

namespace Maomi.LLM.Runtime.Models;

// The same mapped F32 kernel and FMA policy as the serial projection.
internal sealed class Float32ParallelProjection(CpuScheduler scheduler, int threads, CpuKernelDispatch cpu,
    int minimumMacs = 4 * 1024 * 1024)
    : ParallelProjection(scheduler, threads)
{
    internal bool TryProject(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, CancellationToken ct)
    {
        if (rows <= 0 || cpu.Mode != CpuKernelMode.Avx2) return false;
        int width = input.Length / rows;
        return width is > 0 and <= 8192 && width % 8 == 0 &&
            TryRun(weights, input, output, rows, width * sizeof(float), ct, minimumMacs);
    }

    protected override void ProjectColumns(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, int stride, int count, CancellationToken ct)
    {
        if (!MappedLinear.TryFloat32(cpu, weights, input, output, rows, stride, ct))
            throw new InvalidOperationException("Unsupported FP32 projection partition.");
    }
}
