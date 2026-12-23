using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Decision.VerdictSmall;

// Each row uses the same affine parameters and has independent reductions.
// The residual may alias the output, but no row is shared between workers.
internal sealed class VerdictNormalizationWorkers(CpuScheduler scheduler, bool fp32)
    : SpareCpuWork(scheduler, Math.Min(4, scheduler.MaxConcurrency))
{
    private const int Width = 384;
    private nint _input, _residual, _output, _weight, _bias;
    private int _length, _next;
    private CancellationToken _token;

    internal unsafe bool TryRun(Span<float> input, ReadOnlySpan<float> residual, Span<float> output,
        ReadOnlySpan<float> weight, ReadOnlySpan<float> bias, CancellationToken ct)
    {
        int degree = AvailableWorkers;
        if (degree < 2) return false;
        if (input.Length % Width != 0 || residual.Length != input.Length || output.Length != input.Length ||
            weight.Length != Width || bias.Length != Width)
            throw new ArgumentException("Invalid Verdict normalization partitions.");
        Enter();
        fixed (float* x = input, r = residual, y = output, w = weight, b = bias)
        {
            _input = (nint)x;
            _residual = (nint)r;
            _output = (nint)y;
            _weight = (nint)w;
            _bias = (nint)b;
            _length = input.Length;
            _next = 0;
            _token = ct;
            try { RunWorkers(degree); }
            finally
            {
                _input = _residual = _output = _weight = _bias = 0;
                _token = default;
                Exit();
            }
        }
        ct.ThrowIfCancellationRequested();
        return true;
    }

    protected override unsafe void Drain()
    {
        using var placement = new PerformanceCoreScope();
        var weight = new ReadOnlySpan<float>((void*)_weight, Width);
        var bias = new ReadOnlySpan<float>((void*)_bias, Width);
        const int batch = 8 * Width;
        while (!Failed)
        {
            int start = Interlocked.Add(ref _next, batch) - batch;
            if (start >= _length) return;
            int count = Math.Min(batch, _length - start);
            VerdictSmallModel.NormalizeRows(new Span<float>((float*)_input + start, count),
                new ReadOnlySpan<float>((float*)_residual + start, count),
                new Span<float>((float*)_output + start, count), weight, bias, _token, fp32);
        }
    }
}
