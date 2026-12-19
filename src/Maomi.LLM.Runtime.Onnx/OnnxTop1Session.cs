using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Memory;

namespace Maomi.LLM.Runtime.Onnx;

public sealed partial class OnnxModel
{
    private PackedLinear? _projectionWeights;
    private MemoryReservation? _projectionBudget;

    /// <summary>Create a reusable session for the first maximum of each last-axis Softmax row.
    /// Projection weights, when available, are packed once and shared by the model.</summary>
    public OnnxTop1Session CreateTop1Session(CancellationToken cancellationToken = default)
    {
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_closed, this);
            cancellationToken.ThrowIfCancellationRequested();
            var projection = _plan!.MatchProjection(_loader.Kernels);
            int rows = Output.Elements / Output.Shape[^1];
            MemoryReservation? extra = null;
            MemoryReservation? session = null;
            try
            {
                var weights = _projectionWeights;
                if (projection != null && weights == null)
                {
                    long bytes = Graph.Tensors[projection.Weights.Slot].Elements * 4L + 128;
                    try { extra = _loader.Budget.Reserve(bytes); }
                    catch (EngineException e) when (e.Code == EngineError.BudgetExceeded)
                    {
                        // Stream from the original row-major weights under a tight budget.
                    }
                    if (extra != null) weights = _plan.Pack(projection, cancellationToken);
                }
                int peak = projection == null ? WorkspaceBytes / sizeof(float) : projection.Peak;
                int length = checked(peak + 2 * rows);
                try
                {
                    session = _loader.Budget.ReserveSession(length * 4L + 512 + _plan.WorkerBytes(_loader));
                }
                catch (EngineException error) when (error is { Code: EngineError.BudgetExceeded, ObjectName: "memory" } &&
                    extra != null && projection != null)
                {
                    extra.Dispose();
                    extra = null;
                    weights = null;
                    length = checked(projection.Peak + 2 * rows);
                    session = _loader.Budget.ReserveSession(length * 4L + 512 + _plan.WorkerBytes(_loader));
                }
                var result = new OnnxTop1Session(this, _loader, _plan, session!, projection, weights, length, rows);
                cancellationToken.ThrowIfCancellationRequested();
                if (extra != null)
                {
                    _projectionBudget = extra;
                    _projectionWeights = weights;
                }
                _sessions++;
                return result;
            }
            catch
            {
                extra?.Dispose();
                session?.Dispose();
                throw;
            }
        }
    }
}

/// <summary>One index and probability per row, in original row-major order.
/// Reuse the session serially. Concurrent calls require separate sessions.</summary>
public sealed class OnnxTop1Session : IDisposable
{
    private readonly CompiledGraph.ImageWork? _work;
    private readonly OnnxModel _model;
    private readonly ModelLoader _loader;
    private readonly MemoryReservation _reservation;
    private readonly CompiledGraph.Projection? _projection;
    private CompiledGraph? _plan;
    private PackedLinear? _weights;
    private float[] _scratch;
    private int _state;

    public int Rows { get; }
    public long WorkspaceBytes { get; }
    public bool UsesStreamingProjection => _projection != null;
    public bool UsesPackedWeights { get; }

    internal OnnxTop1Session(OnnxModel model, ModelLoader loader, CompiledGraph plan, MemoryReservation reservation,
        CompiledGraph.Projection? projection, PackedLinear? weights, int length, int rows)
    {
        _model = model;
        _loader = loader;
        _plan = plan;
        _reservation = reservation;
        _projection = projection;
        _weights = weights;
        _scratch = new float[length];
        if (plan.WorkerBytes(loader) != 0) _work = new(loader.CpuScheduler);
        Rows = rows;
        WorkspaceBytes = length * 4L;
        UsesPackedWeights = weights != null;
    }

    internal readonly ref struct Request(OnnxTop1Session session, ReadOnlySpan<float> source,
        Span<int> indexBuffer, Span<float> scoreBuffer, bool skipBlank)
    {
        private readonly ReadOnlySpan<float> input = source;
        private readonly Span<int> indices = indexBuffer;
        private readonly Span<float> scores = scoreBuffer;

        internal void Run(CancellationToken ct)
        {
            var arena = session._scratch;
            input.CopyTo(arena.AsSpan(session._model.Graph.Offsets[0] / sizeof(float), input.Length));
            var ids = MemoryMarshal.Cast<float, int>(arena.AsSpan(arena.Length - 2 * session.Rows, session.Rows));
            var probabilities = arena.AsSpan(arena.Length - session.Rows);
            session._plan!.ExecuteTop1(session._loader.Kernels, arena, session._projection,
                session._weights, ids, probabilities, skipBlank, ct, session._work);
            ct.ThrowIfCancellationRequested();
            ids.CopyTo(indices);
            probabilities.CopyTo(scores);
        }
    }

    /// <summary>Return the first winning class and its probability for every row. When
    /// skipZeroClassScore is set, class zero keeps its index and receives score zero.</summary>
    public void Run(ReadOnlySpan<float> input, Span<int> indices, Span<float> scores,
        CancellationToken cancellationToken = default, bool skipZeroClassScore = false)
    {
        int state = Interlocked.CompareExchange(ref _state, 1, 0);
        ObjectDisposedException.ThrowIf(state == 2, this);
        if (state != 0) throw new InvalidOperationException("ONNX session is busy.");
        try
        {
            if (input.Length != _model.Input.Elements || indices.Length != Rows || scores.Length != Rows ||
                MemoryMarshal.Cast<int, float>(indices).Overlaps(scores))
                throw new ArgumentException("Invalid input or Top1 output buffers.");
            _loader.CpuScheduler.Execute(new Request(this, input, indices, scores, skipZeroClassScore),
                static (r, ct) => r.Run(ct), cancellationToken);
        }
        finally { Volatile.Write(ref _state, 0); }
    }

    public void Dispose()
    {
        int state = Interlocked.CompareExchange(ref _state, 2, 0);
        if (state == 1) throw new InvalidOperationException("ONNX session is busy.");
        if (state == 2) return;
        _scratch.AsSpan().Clear();
        _scratch = [];
        _weights = null;
        _plan = null;
        _reservation.Dispose();
        _model.Release();
    }
}
