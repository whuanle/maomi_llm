using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Decision.WattFlash;

// A row's residual is consumed before its normalization result overwrites
// the output. This also covers Wo, where output and residual are identical.
internal sealed class WattNormWorkers(CpuScheduler scheduler, bool fp32)
    : SpareCpuWork(scheduler, Math.Min(4, scheduler.MaxConcurrency))
{
    private const int Width = 384;
    private nint _input, _output, _gamma, _residual;
    private int _rows, _next;
    private CancellationToken _token;

    internal unsafe void Run(Span<float> input, Span<float> output, ReadOnlySpan<float> gamma,
        ReadOnlySpan<float> residual, CancellationToken ct)
    {
        int degree = AvailableWorkers;
        if (degree < 2 || input.Length < 96 * Width)
        {
            WattElementwise.Norm(input, output, gamma, ct, residual, fp32);
            return;
        }
        if (input.Length % Width != 0 || output.Length != input.Length || residual.Length != input.Length ||
            gamma.Length != Width || input.Overlaps(output) || input.Overlaps(residual) ||
            (output.Overlaps(residual, out int offset) && offset != 0))
            throw new ArgumentException("Invalid Watt normalization layout.");
        Enter();
        fixed (float* x = input, y = output, g = gamma, r = residual)
        {
            _input = (nint)x;
            _output = (nint)y;
            _gamma = (nint)g;
            _residual = (nint)r;
            _rows = input.Length / Width;
            _next = 0;
            _token = ct;
            try { RunWorkers(degree); }
            finally
            {
                _input = _output = _gamma = _residual = 0;
                _token = default;
                Exit();
            }
        }
        ct.ThrowIfCancellationRequested();
    }

    protected override unsafe void Drain()
    {
        using var placement = new PerformanceCoreScope();
        const int batch = 16;
        while (!Failed)
        {
            int row = Interlocked.Add(ref _next, batch) - batch;
            if (row >= _rows) return;
            int start = row * Width;
            int size = Math.Min(_rows - row, batch) * Width;
            WattElementwise.Norm(new((float*)_input + start, size), new((float*)_output + start, size),
                new((float*)_gamma, Width), _token, new((float*)_residual + start, size), fp32);
        }
    }
}
