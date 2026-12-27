using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Memory;

namespace Maomi.LLM.Runtime.Onnx;

public static partial class OnnxLoaderExtensions
{
    /// <summary>Bind one FP32 input shape and compile an immutable CPU graph.
    /// A dynamic dimension requires an explicit shape at load time.</summary>
    public static OnnxModel LoadOnnx(this ModelLoader loader, string path, ReadOnlySpan<int> inputShape = default,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(loader);
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        cancellationToken.ThrowIfCancellationRequested();
        using var parse = loader.Budget.Reserve(16 << 20);
        var (bytes, resident) = ReadImage(loader, path, cancellationToken);
        return CompileImage(loader, bytes, inputShape, resident, parse.Bytes, null, cancellationToken);
    }

    internal static OnnxModel CompileImage(ModelLoader loader, byte[] bytes, ReadOnlySpan<int> inputShape,
        MemoryReservation resident, long parseBytes, Func<string, int[], ReadOnlyMemory<byte>>? bindWeight,
        CancellationToken cancellationToken)
    {
        MemoryReservation? packed = null;
        try
        {
            var plan = Compiler.Compile(bytes, inputShape, cancellationToken, bindWeight: bindWeight);
            cancellationToken.ThrowIfCancellationRequested();
            if (loader.Kernels.UsesFp32Fma)
                packed = plan.Optimize(loader.Budget, parseBytes, cancellationToken);
            cancellationToken.ThrowIfCancellationRequested();
            return new OnnxModel(loader, plan, resident, packed);
        }
        catch
        {
            packed?.Dispose();
            resident.Dispose();
            throw;
        }
    }

    internal static (byte[] Bytes, MemoryReservation Resident) ReadImage(ModelLoader loader, string path, CancellationToken cancellationToken)
    {
        if (!BitConverter.IsLittleEndian) throw new PlatformNotSupportedException("Little-endian CPU required.");
        using var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read,
            bufferSize: 4096, options: FileOptions.SequentialScan);
        long size = file.Length;
        if (size is <= 0 or > 536870912) throw new InvalidDataException("Expected an ONNX file up to 512 MiB.");
        // Separate bounded parsing allowance from the lifetime of the immutable image.
        var resident = loader.Budget.Reserve(size + (8 << 20));
        try
        {
            byte[] bytes = GC.AllocateUninitializedArray<byte>((int)size);
            loader.CopyModelImage(file, bytes, cancellationToken);
            return (bytes, resident);
        }
        catch { resident.Dispose(); throw; }
    }
}

public sealed partial class OnnxModel : IDisposable
{
    private MemoryReservation? _specialization;

    // Only called by the owning adapter before the model becomes observable.
    internal void Specialize(long bytes, Action<CompiledGraph> bind)
    {
        if (_specialization != null || _sessions != 0 || _closed)
            throw new InvalidOperationException("The model has already been initialized.");
        _specialization = _loader.Budget.Reserve(bytes);
        bind(_plan!);
        WorkspaceBytes = _plan!.ImageWorkspaceBytes ?? Graph.Plan.PeakWorkspaceBytes;
    }

    private readonly Lock _gate = new();
    private readonly ModelLoader _loader;
    private readonly MemoryReservation _resident;
    private readonly MemoryReservation? _packed;
    private CompiledGraph? _plan;
    private int _sessions;
    private bool _closed;

    internal OnnxModel(ModelLoader loader, CompiledGraph plan, MemoryReservation resident, MemoryReservation? packed)
    {
        _loader = loader;
        _plan = plan;
        _resident = resident;
        _packed = packed;
        Graph = plan.Graph;
        WorkspaceBytes = Graph.Plan.PeakWorkspaceBytes;
        Opset = plan.Opset;
    }

    public TensorGraph Graph { get; }
    public int Opset { get; }
    public GraphTensor Input => Graph.Tensors[0];
    public GraphTensor Output => Graph.Tensors[Graph.Output];
    public int WorkspaceBytes { get; private set; }

    public OnnxSession CreateSession()
    {
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_closed, this);
            int workerBytes = _plan!.WorkerBytes(_loader);
            var reservation = _loader.Budget.ReserveSession(WorkspaceBytes + 256L + workerBytes);
            try
            {
                var session = new OnnxSession(this, _loader, _plan!, reservation, workerBytes != 0);
                _sessions++;
                return session;
            }
            catch { reservation.Dispose(); throw; }
        }
    }

    internal void Release()
    {
        lock (_gate)
        {
            _sessions--;
            if (_closed && _sessions == 0) Free();
        }
    }

    private void Free()
    {
        _plan = null;
        _projectionWeights = null;
        _specialization?.Dispose();
        _projectionBudget?.Dispose();
        _packed?.Dispose();
        _resident.Dispose();
    }

    public void Dispose()
    {
        lock (_gate)
        {
            _closed = true;
            if (_sessions == 0) Free();
        }
    }
}

/// <summary>Reusable synchronous session. Use distinct sessions for concurrent calls.</summary>
public sealed class OnnxSession : IDisposable
{
    private readonly CompiledGraph.ImageWork? _work;
    private readonly OnnxModel _model;
    private readonly ModelLoader _loader;
    private readonly MemoryReservation _reservation;
    private CompiledGraph? _plan;
    private float[] _scratch;
    private int _state;

    internal OnnxSession(OnnxModel model, ModelLoader loader, CompiledGraph plan, MemoryReservation reservation, bool workers)
    {
        _model = model;
        _loader = loader;
        _plan = plan;
        _reservation = reservation;
        _scratch = new float[model.WorkspaceBytes / sizeof(float)];
        if (workers) _work = new(loader.CpuScheduler);
    }

    internal delegate void SigmoidConsumer(ReadOnlySpan<float> logits, Span<float> output, CancellationToken ct);

    internal readonly ref struct Request(OnnxSession session, ReadOnlySpan<float> source, Span<float> destination,
        SigmoidConsumer? consumer, bool allowWorkers)
    {
        private readonly ReadOnlySpan<float> input = source;
        private readonly Span<float> output = destination;
        internal void Run(CancellationToken ct)
        {
            ct.ThrowIfCancellationRequested();
            input.CopyTo(session._scratch.AsSpan(session._model.Graph.Offsets[0] / 4, input.Length));
            var workers = allowWorkers ? session._work : null;
            if (consumer != null)
            {
                // The caller consumes the final Sigmoid inside CPU admission. Keep
                // all preceding nodes and their original scratch lifetimes intact.
                var graph = session._model.Graph;
                int last = graph.Steps.Count - 1;
                session._plan!.RunImage(session._loader.Kernels, session._scratch, ct, last, workers);
                int offset = graph.Offsets[graph.Steps[last].Inputs[0]] / sizeof(float);
                consumer(session._scratch.AsSpan(offset, output.Length), output, ct);
                ct.ThrowIfCancellationRequested();
                return;
            }
            session._plan!.RunImage(session._loader.Kernels, session._scratch, ct, null, workers);
            ct.ThrowIfCancellationRequested();
            session._scratch.AsSpan(session._model.Graph.Offsets[session._model.Graph.Output] / 4,
                output.Length).CopyTo(output);
        }
    }

    public void Run(ReadOnlySpan<float> input, Span<float> output, CancellationToken cancellationToken = default)
        => RunCore(input, output, null, cancellationToken);

    internal void RunSerial(ReadOnlySpan<float> input, Span<float> output, CancellationToken ct)
        => RunCore(input, output, null, ct, allowWorkers: false);

    internal void RunWithSigmoidConsumer(ReadOnlySpan<float> input, Span<float> output,
        SigmoidConsumer consumer, CancellationToken cancellationToken, bool allowWorkers = true)
    {
        var g = _model.Graph;
        if (g.Steps.Count == 0 || g.Steps[^1] is not { Operation: nameof(Op.Sigmoid), Inputs: [int id] } end ||
            end.Output != g.Output || g.Offsets[id] < 0 || g.Tensors[id].Elements != _model.Output.Elements)
            throw new InvalidOperationException("Expected a terminal Sigmoid with an activation input.");
        RunCore(input, output, consumer, cancellationToken, allowWorkers);
    }

    private void RunCore(ReadOnlySpan<float> input, Span<float> output,
        SigmoidConsumer? consumer, CancellationToken cancellationToken, bool allowWorkers = true)
    {
        int state = Interlocked.CompareExchange(ref _state, 1, 0);
        ObjectDisposedException.ThrowIf(state == 2, this);
        if (state != 0) throw new InvalidOperationException("ONNX session is busy.");
        try
        {
            if (input.Length != _model.Input.Elements || output.Length != _model.Output.Elements)
                throw new ArgumentException("ONNX input or output size mismatch.");
            _loader.CpuScheduler.Execute(new Request(this, input, output, consumer, allowWorkers), static (r, ct) => r.Run(ct), cancellationToken);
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
        _plan = null;
        _reservation.Dispose();
        _model.Release();
    }
}
