using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Translation.QingYi;

internal sealed partial class Linear
{
    private int Columns => scales.Length;
    private int Width => width;

    // Session-owned. Managed arrays live until RunWorkers has joined every borrower.
    internal sealed class Workers(CpuScheduler scheduler) : SpareCpuWork(scheduler, 4)
    {
#if NET10_0_OR_GREATER
        private Linear? _layer;
        private float[]? _input, _output;
        private int _rows, _chunk, _next;
        private CancellationToken _token;
#endif

        internal bool TryProject(Linear layer, float[] input, float[] output, int rows, CancellationToken ct)
        {
#if NET10_0_OR_GREATER
            if (layer._correction is null || (long)layer.Columns * layer.Width * rows < 8 * 1024 * 1024)
                return false;
            int degree = AvailableWorkers;
            if (degree < 2) return false;
            Enter();
            try
            {
                _layer = layer;
                _input = input;
                _output = output;
                _rows = rows;
                _chunk = Math.Max(16, layer.Columns / degree / 3 & ~15);
                _next = 0;
                _token = ct;
                RunWorkers(degree);
                ct.ThrowIfCancellationRequested();
                return true;
            }
            finally
            {
                _layer = null;
                _input = _output = null;
                _token = default;
                Exit();
            }
#else
            return false;
#endif
        }

        protected override void Drain()
        {
#if NET10_0_OR_GREATER
            var layer = _layer!;
            while (!Failed)
            {
                int start = Interlocked.Add(ref _next, _chunk) - _chunk;
                if (start >= layer.Columns) return;
                layer.ProjectPacked(_input, _output, _rows, layer._correction!, _token,
                    start, Math.Min(layer.Columns, start + _chunk));
            }
#endif
        }
    }
}
