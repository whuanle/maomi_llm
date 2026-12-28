using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Memory;
using static Maomi.LLM.Runtime.Models.Vision.Yolo.YoloV8Plan;

namespace Maomi.LLM.Runtime.Models.Vision.Yolo;

internal sealed class YoloV8InferenceModel(YoloV8Plan plan, ModelLoader loader,
    MemoryReservation resident, MemoryReservation? expansion, bool ownsScheduler) : IYoloInferenceModel
{
    private YoloV8Plan? _plan = plan;
    public int[] InputShape => [1, 3, 640, 640];
    public int[] OutputShape => [1, 84, 8400];
    public int? Opset => 17;
    public long ReservedBytes => loader.Budget.ReservedBytes;
    public int ActiveBudgetSessions => loader.Budget.ActiveSessions;

    public IYoloInferenceSession CreateSession()
    {
        var current = _plan ?? throw new ObjectDisposedException(nameof(YoloV8InferenceModel));
        var reservation = loader.Budget.ReserveSession(SessionBytes);
        try { return new YoloV8InferenceSession(current, loader.CpuScheduler, reservation); }
        catch { reservation.Dispose(); throw; }
    }

    public void Dispose()
    {
        _plan = null;
        expansion?.Dispose();
        resident.Dispose();
        if (ownsScheduler) loader.CpuScheduler.Dispose();
    }
}

// YoloSession owns the public busy/dispose guard. A dispatcher only borrows workers
// while its owner holds a shared scheduler permit. Complete all rows before switching maps.
internal sealed class YoloV8InferenceSession : SpareCpuWork, IYoloInferenceSession
{
    // Return spare permits frequently enough to admit other sessions, without
    // requeuing the same workers for every small layer in the graph.
    // Linux benefits from fewer thread-pool handoffs. On Windows the
    // cross-layer spin barrier costs more than a fresh dispatch.
    private static readonly int LayersPerDispatch = OperatingSystem.IsLinux() ? 8 : 1;
    private struct LayerWork
    {
        internal int Rows;
        internal int Chunk;
        internal int Next;
        internal int Remaining;
    }

    private readonly CpuScheduler _scheduler;
    private readonly MemoryReservation _reservation;
    private Step[] _steps;
    private Memory<float> _workspace;
    private float[] _input = new float[3 * 640 * 640];
    private float[] _output = new float[84 * 8400];
    private readonly LayerWork[] _work = new LayerWork[LayersPerDispatch];
    private int _firstLayer;
    private int _layerCount;
    private bool _aborted;
    private CancellationToken _token;

    internal YoloV8InferenceSession(YoloV8Plan plan, CpuScheduler scheduler, MemoryReservation reservation)
        : base(scheduler, scheduler.MaxConcurrency,
            static job => ThreadPool.UnsafeQueueUserWorkItem(job, preferLocal: false), shortJoin: true)
    {
        _scheduler = scheduler;
        _reservation = reservation;
        _steps = plan.Steps;
        _workspace = YoloV8Convolution.AllocateAligned(WorkspaceElements, pinned: false);
    }

    public Memory<float> Input => _input;
    public Memory<float> Output => _output;
    internal Action<string, long>? ObserveLayer { get; set; }
    internal Func<long>? ReadThreadCounter { get; set; }
    private long _counter;
    private long _activeTicks;
    internal long ThreadCounter => _counter;
    internal long ActiveTicks => _activeTicks;

    public void Run(CancellationToken cancellationToken) =>
        _scheduler.Execute(this, static (self, token) => self.Execute(token), cancellationToken);

    private void Execute(CancellationToken token)
    {
        Enter();
        try
        {
            _token = token;
            _aborted = false;
            for (_firstLayer = 0; _firstLayer < _steps.Length; _firstLayer += _layerCount)
            {
                token.ThrowIfCancellationRequested();
                long start = ObserveLayer is null ? 0 : Stopwatch.GetTimestamp();
                _counter = _activeTicks = 0;
                int degree = AvailableWorkers;
                // Profiling needs an exact join after each layer. A lone owner
                // can also recheck for available helpers at the next layer.
                _layerCount = degree > 1 && ObserveLayer is null && ReadThreadCounter is null
                    ? Math.Min(LayersPerDispatch, _steps.Length - _firstLayer) : 1;
                for (int i = 0; i < _layerCount; i++)
                {
                    var step = _steps[_firstLayer + i];
                    int rows = step.Kernel is { WinogradUnits: > 0 } kernel ? kernel.WinogradUnits : step.Target.Size;
                    // Five chunks per worker evenly split 20, 40, 80, 160 and 320 rows on four cores.
                    int chunk = Math.Max(1, rows / (degree * 5));
                    if (rows == 40 && step.Target.Size == 80)
                        chunk = Math.Max(2, chunk);
                    _work[i] = new LayerWork { Rows = rows, Chunk = chunk, Remaining = rows };
                }
                if (degree > 1) RunWorkers(degree);
                else Drain();
                ObserveLayer?.Invoke(_steps[_firstLayer].Name, Stopwatch.GetTimestamp() - start);
            }
            token.ThrowIfCancellationRequested();
        }
        finally
        {
            _token = default;
            Exit();
        }
    }

    private void ClearBorder(Storage map, int first, int last)
    {
        Span<float> workspace = _workspace.Span;
        if (first == 0)
            workspace.Slice(map.Offset, map.Row + map.Channels).Clear();
        if (last == map.Size)
            workspace.Slice(map.Offset + (map.Size + 1) * map.Row - map.Channels, map.Row + map.Channels).Clear();
        // Own the right edge of this row and the left edge of the next.
        for (int i = first + 2; i <= Math.Min(last + 1, map.Size); i++)
            workspace.Slice(map.Offset + i * map.Row - map.Channels, 2 * map.Channels).Clear();
    }

    protected override void Drain()
    {
        if (ReadThreadCounter is not { } read)
        {
            DrainLayers();
            return;
        }
        long counter = read();
        long start = Stopwatch.GetTimestamp();
        DrainLayers();
        Interlocked.Add(ref _activeTicks, Stopwatch.GetTimestamp() - start);
        Interlocked.Add(ref _counter, read() - counter);
    }

    private void DrainLayers()
    {
        if (_layerCount == 1)
        {
            DrainRows(_steps[_firstLayer], ref _work[0]);
            return;
        }
        try
        {
            for (int i = 0; i < _layerCount; i++)
            {
                ref LayerWork work = ref _work[i];
                int completed = DrainRows(_steps[_firstLayer + i], ref work);
                if (i + 1 == _layerCount) return; // RunWorkers joins the final layer.

                // Count rows, never callbacks: workers may join late or never
                // acquire a permit. Each layer owns its counters until the join.
                if (completed > 0 && Interlocked.Add(ref work.Remaining, -completed) == 0)
                    continue;
                int spins = 0;
                while (Volatile.Read(ref work.Remaining) != 0)
                {
                    if (Volatile.Read(ref _aborted) || Failed) return;
                    if (++spins <= 64) Thread.SpinWait(4);
                    else Thread.Yield();
                }
            }
        }
        catch
        {
            // A failed owner also needs to release helpers waiting on its rows.
            Volatile.Write(ref _aborted, true);
            throw;
        }
    }

    private int DrainRows(Step step, ref LayerWork work)
    {
        int completed = 0;
        int chunk = work.Chunk;
        while (!Failed && !Volatile.Read(ref _aborted))
        {
            int first = Interlocked.Add(ref work.Next, chunk) - chunk;
            if (first >= work.Rows) break;
            _token.ThrowIfCancellationRequested();
            int last = Math.Min(work.Rows, first + chunk);
            if (step.Target.Storage.NeedsBorder && step.Target.Channel == 0)
            {
                int rowsPerUnit = step.Target.Size / work.Rows;
                ClearBorder(step.Target.Storage, first * rowsPerUnit, last * rowsPerUnit);
            }
            switch (step.Kind)
            {
                case Operation.Input: Interleave(step.Target, first, last); break;
                case Operation.Conv: step.Kernel!.Run(_workspace.Span, step, first, last); break;
                case Operation.Pool: Pool(step.Source, step.Target, first, last); break;
                case Operation.Join: Join(step.Source, step.Extra!, step.Target, first, last); break;
                case Operation.Decode: Decode(step.Source, step.Target, step.Anchor, first, last); break;
            }
            completed += last - first;
        }
        return completed;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Interleave(Map target, int first, int last)
    {
        Span<float> workspace = _workspace.Span;
        const int plane = 640 * 640;
        for (int y = first; y < last; y++)
        {
            int dest = target.Start + y * target.Row;
            if (Avx2.IsSupported)
            {
                for (int i = y * 640; i < (y + 1) * 640; i += 8, dest += 24)
                {
                    // Pixel p of channel c goes to lane (3*p + c) mod 8.
                    // Permute each plane once, then rotate the blend order per store.
                    var r = Avx2.PermuteVar8x32(Vector256.LoadUnsafe(ref _input[i]),
                        Vector256.Create(0, 3, 6, 1, 4, 7, 2, 5));
                    var g = Avx2.PermuteVar8x32(Vector256.LoadUnsafe(ref _input[i + plane]),
                        Vector256.Create(5, 0, 3, 6, 1, 4, 7, 2));
                    var b = Avx2.PermuteVar8x32(Vector256.LoadUnsafe(ref _input[i + 2 * plane]),
                        Vector256.Create(2, 5, 0, 3, 6, 1, 4, 7));
                    Pack(r, g, b).StoreUnsafe(ref workspace[dest]);
                    Pack(b, r, g).StoreUnsafe(ref workspace[dest + 8]);
                    Pack(g, b, r).StoreUnsafe(ref workspace[dest + 16]);
                }
                continue;
            }
            for (int i = y * 640; i < (y + 1) * 640; i++)
            {
                workspace[dest++] = _input[i];
                workspace[dest++] = _input[i + plane];
                workspace[dest++] = _input[i + 2 * plane];
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static Vector256<float> Pack(Vector256<float> a, Vector256<float> b, Vector256<float> c) =>
            Avx.Blend(Avx.Blend(a, b, 0x92), c, 0x24);
    }

    private void Pool(Map source, Map target, int first, int last)
    {
        Span<float> workspace = _workspace.Span;
        // SPPF is always 20x20x128. Compute the vertical maxima once for each
        // column, then slide a 5-wide horizontal window over the row. Clamping
        // repeats edge pixels, which preserves MaxPool for negative activations.
        Span<Vector256<float>> vertical = stackalloc Vector256<float>[20];
        for (int y = first; y < last; y++)
        for (int c = 0; c < source.Channels; c += 8)
        {
            int center = source.Start + c + y * source.Row;
            int top = source.Start + c + Math.Max(y - 2, 0) * source.Row;
            int above = source.Start + c + Math.Max(y - 1, 0) * source.Row;
            int below = source.Start + c + Math.Min(y + 1, 19) * source.Row;
            int bottom = source.Start + c + Math.Min(y + 2, 19) * source.Row;
            for (int x = 0; x < 20; x++)
            {
                int offset = x * source.Pixel;
                var a = Vector256.Max(Vector256.LoadUnsafe(ref workspace[top + offset]),
                    Vector256.LoadUnsafe(ref workspace[above + offset]));
                var b = Vector256.Max(Vector256.LoadUnsafe(ref workspace[below + offset]),
                    Vector256.LoadUnsafe(ref workspace[bottom + offset]));
                vertical[x] = Vector256.Max(Vector256.Max(a, b), Vector256.LoadUnsafe(ref workspace[center + offset]));
            }
            for (int x = 0; x < 20; x++)
            {
                var a = Vector256.Max(vertical[Math.Max(x - 2, 0)], vertical[Math.Max(x - 1, 0)]);
                var b = Vector256.Max(vertical[Math.Min(x + 1, 19)], vertical[Math.Min(x + 2, 19)]);
                var max = Vector256.Max(Vector256.Max(a, b), vertical[x]);
                max.StoreUnsafe(ref workspace[target.Start + y * target.Row + x * target.Pixel + c]);
            }
        }
    }

    private void Join(Map source, Map skip, Map target, int first, int last)
    {
        Span<float> workspace = _workspace.Span;
        int scale = target.Size / source.Size;
        for (int y = first; y < last; y++)
        {
            int row = source.Start + y / scale * source.Row;
            int side = skip.Start + y * skip.Row;
            int dest = target.Start + y * target.Row;
            for (int x = 0; x < target.Size; x++, side += skip.Pixel, dest += target.Pixel)
            {
                workspace.Slice(row + x / scale * source.Pixel, source.Channels).CopyTo(workspace.Slice(dest));
                workspace.Slice(side, skip.Channels).CopyTo(workspace.Slice(dest + source.Channels));
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Decode(Map boxes, Map classes, int anchor, int first, int last)
    {
        Span<float> workspace = _workspace.Span;
        const int count = 8400;
        float stride = 640 / boxes.Size;
        for (int y = first; y < last; y++)
        {
            for (int x = 0; x < boxes.Size; x++)
            {
                int index = anchor + y * boxes.Size + x;
                int box = boxes.Start + y * boxes.Row + x * boxes.Pixel;
                float left = x + 0.5f - Integral(ref workspace[box]);
                float top = y + 0.5f - Integral(ref workspace[box + 16]);
                float right = x + 0.5f + Integral(ref workspace[box + 32]);
                float bottom = y + 0.5f + Integral(ref workspace[box + 48]);
                _output[index] = (left + right) * (stride / 2);
                _output[index + count] = (top + bottom) * (stride / 2);
                _output[index + 2 * count] = (right - left) * stride;
                _output[index + 3 * count] = (bottom - top) * stride;
            }

            int row = classes.Start + y * classes.Row;
            int dest = anchor + y * boxes.Size + 4 * count;
            if (Avx.IsSupported)
            {
                // All three heads (80, 40, 20) have complete groups of four anchors.
                // Transpose 4 x 8 scores so each class receives one contiguous store.
                for (int x = 0; x < boxes.Size; x += 4)
                for (int c = 0; c < 80; c += 8)
                {
                    int offset = row + x * classes.Pixel + c;
                    var firstScores = YoloV8Convolution.Sigmoid(Vector256.LoadUnsafe(ref workspace[offset]));
                    var secondScores = YoloV8Convolution.Sigmoid(Vector256.LoadUnsafe(ref workspace[offset + classes.Pixel]));
                    var thirdScores = YoloV8Convolution.Sigmoid(Vector256.LoadUnsafe(ref workspace[offset + 2 * classes.Pixel]));
                    var fourthScores = YoloV8Convolution.Sigmoid(Vector256.LoadUnsafe(ref workspace[offset + 3 * classes.Pixel]));
                    var abLow = Avx.UnpackLow(firstScores, secondScores);
                    var cdLow = Avx.UnpackLow(thirdScores, fourthScores);
                    var abHigh = Avx.UnpackHigh(firstScores, secondScores);
                    var cdHigh = Avx.UnpackHigh(thirdScores, fourthScores);
                    int index = dest + x + c * count;
                    StorePair(index, Avx.Shuffle(abLow, cdLow, 0x44));
                    StorePair(index + count, Avx.Shuffle(abLow, cdLow, 0xee));
                    StorePair(index + 2 * count, Avx.Shuffle(abHigh, cdHigh, 0x44));
                    StorePair(index + 3 * count, Avx.Shuffle(abHigh, cdHigh, 0xee));
                }
                continue;
            }

            for (int x = 0; x < boxes.Size; x++)
            for (int c = 0; c < 80; c += 8)
            {
                var logits = Vector256.LoadUnsafe(ref workspace[row + x * classes.Pixel + c]);
                var scores = YoloV8Convolution.Sigmoid(logits);
                for (int i = 0; i < 8; i++) _output[dest + x + (c + i) * count] = scores[i];
            }
        }

        void StorePair(int index, Vector256<float> scores)
        {
            scores.GetLower().StoreUnsafe(ref _output[index]);
            scores.GetUpper().StoreUnsafe(ref _output[index + 4 * count]);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float Integral(ref float input)
    {
        var lo = Vector256.LoadUnsafe(ref input);
        var hi = Vector256.LoadUnsafe(ref input, 8);
        var max = Vector256.Max(lo, hi);
        Vector256<float> peak;
        if (Avx.IsSupported)
        {
            max = Vector256.Max(max, Avx.Permute2x128(max, max, 0x01));
            max = Vector256.Max(max, Avx.Permute(max, 0x4e));
            peak = Vector256.Max(max, Avx.Permute(max, 0xb1));
        }
        else
        {
            var half = Vector128.Max(max.GetLower(), max.GetUpper());
            half = Vector128.Max(half, Sse.Shuffle(half, half, 0x4e));
            half = Vector128.Max(half, Sse.Shuffle(half, half, 0xb1));
            peak = Vector256.Create(half, half);
        }
        var a = YoloV8Convolution.Exp(lo - peak);
        var b = YoloV8Convolution.Exp(hi - peak);
        var bins = Vector256.Create(0f, 1, 2, 3, 4, 5, 6, 7);
        return Vector256.Sum(a * bins + b * (bins + Vector256.Create(8f))) / Vector256.Sum(a + b);
    }

    public void Dispose()
    {
        _steps = [];
        ReadThreadCounter = null;
        ObserveLayer = null;
        _input.AsSpan().Clear();
        _output.AsSpan().Clear();
        _workspace.Span.Clear();
        _workspace = default;
        _input = _output = [];
        _reservation.Dispose();
    }
}
