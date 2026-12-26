using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Kernels.Scalar;

namespace Maomi.LLM.Runtime.Models.Translation.Marian;

// Each request owns its dispatcher. Only the owner accesses the Core tensor lease.
// ParallelProjection pins the borrow until all participating workers leave it.
internal sealed class MarianParallelProjection(CpuScheduler scheduler, int workers, CpuKernelDispatch cpu)
    : ParallelProjection(scheduler, workers)
{
    private WeightEncoding _encoding;

    internal bool TryProject(WeightEncoding encoding, ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, int rowBytes, CancellationToken ct)
    {
        if (rows > 1 && encoding != WeightEncoding.F32) return false;
        _encoding = encoding;
        int minimum = encoding == WeightEncoding.F32 ? 1024 * 1024 : 512 * 512;
        return TryRun(weights, input, output, rows, rowBytes, ct, minimum);
    }

    protected override void ProjectColumns(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, int stride, int count, CancellationToken ct)
    {
        bool projected = _encoding switch
        {
            WeightEncoding.F32 => MarianF32.TryProject(cpu, weights, input, output, rows, stride, ct)
                                  || MappedLinear.TryFloat32(cpu, weights, input, output, rows, stride, ct),
            WeightEncoding.F16 => MarianF16.TryProject(cpu, weights, input, output[..count], 1, ct),
            WeightEncoding.Q8_0 => MarianQ8.TryProject(cpu, weights, input, output[..count], ct),
            _ => false
        };
        if (!projected) throw new InvalidOperationException("Invalid Marian projection partition.");
    }
}
