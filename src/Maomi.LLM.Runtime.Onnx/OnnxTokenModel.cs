using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Memory;

namespace Maomi.LLM.Runtime.Onnx;

/// <summary>Row-major [batch,sequence] token data. The caller owns the memory until Run returns.</summary>
public readonly record struct OnnxTokenInput(string Name, ReadOnlyMemory<long> Values);

public static partial class OnnxLoaderExtensions
{
    /// <summary>Read one immutable ONNX image. Operator validation and dimension binding
    /// happen when CreateSession compiles a concrete batch and sequence length.</summary>
    public static OnnxTokenModel LoadOnnxTokens(this ModelLoader loader, string path,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(loader);
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        cancellationToken.ThrowIfCancellationRequested();
        using var parse = loader.Budget.Reserve(16 << 20);
        var (bytes, resident) = ReadImage(loader, path, cancellationToken);
        try
        {
            var names = Compiler.TokenInputs(bytes);
            cancellationToken.ThrowIfCancellationRequested();
            return new(loader, bytes, resident, names);
        }
        catch { resident.Dispose(); throw; }
    }
}

/// <summary>All sessions share one weight image. Each session binds its own fixed input shape.</summary>
public sealed class OnnxTokenModel : IDisposable
{
    internal readonly record struct PlanKey(int BatchSize, int SequenceLength, bool Packed);
    private sealed class CachedPlan(CompiledGraph graph, MemoryReservation metadata) : IDisposable
    {
        internal CompiledGraph Graph { get; } = graph;
        internal int Sessions;
        public void Dispose() => metadata.Dispose();
    }
    private readonly Lock _gate = new();
    private readonly ModelLoader _loader;
    private readonly MemoryReservation _resident;
    private readonly Dictionary<PlanKey, CachedPlan> _plans = [];
    private byte[]? _image;
    private CompiledGraph.TokenWeights? _weights;
    private int _sessions, _packedSessions;

    internal OnnxTokenModel(ModelLoader loader, byte[] image, MemoryReservation resident, string[] names)
    {
        _loader = loader;
        _image = image;
        _resident = resident;
        InputNames = Array.AsReadOnly(names);
    }

    public IReadOnlyList<string> InputNames { get; }

    public OnnxTokenSession CreateSession(int batchSize, int sequenceLength, CancellationToken cancellationToken = default)
        => Create(batchSize, sequenceLength, false, cancellationToken);

    /// <summary>Request shared, prepacked FP32 projection weights. Falls back to the original
    /// weights if unavailable. The optional cache stays resident while compatible sessions are active.</summary>
    public OnnxTokenSession CreatePackedSession(int batchSize, int sequenceLength, CancellationToken cancellationToken = default)
        => Create(batchSize, sequenceLength, true, cancellationToken);

    private OnnxTokenSession Create(int batchSize, int sequenceLength, bool pack, CancellationToken cancellationToken)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(batchSize);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sequenceLength);
        cancellationToken.ThrowIfCancellationRequested();
        lock (_gate)
        {
            cancellationToken.ThrowIfCancellationRequested();
            ObjectDisposedException.ThrowIf(_image == null, this);
            var key = new PlanKey(batchSize, sequenceLength, pack);
            CachedPlan? cached = null;
            bool ownCache = false;
            MemoryReservation? metadata = null;
            MemoryReservation? workspace = null;
            CompiledGraph.TokenWeights? pending = null;
            try
            {
                CompiledGraph plan;
                if (_plans.TryGetValue(key, out cached)) plan = cached.Graph;
                else
                {
                    using var parse = _loader.Budget.Reserve(16 << 20);
                    metadata = _loader.Budget.Reserve(8 << 20);
                    plan = Compiler.Compile(_image, [batchSize, sequenceLength], cancellationToken,
                        tokens: true, fastTokens: _loader.Kernels.UsesFp32Fma);
                    if (_loader.Kernels.UsesFp32Fma) plan.OptimizeTokens();
                    cancellationToken.ThrowIfCancellationRequested();
                    ownCache = true;
                }
                workspace = _loader.Budget.ReserveSession(plan.Graph.Plan.PeakWorkspaceBytes + 512L);
                if (ownCache && pack)
                {
                    if (_weights == null) pending = plan.TryPackTokens(_loader.Budget, cancellationToken);
                    if ((_weights ?? pending) is { } weights) plan.BindTokenWeights(weights);
                }
                var session = new OnnxTokenSession(this, _loader, plan, key, workspace);
                cancellationToken.ThrowIfCancellationRequested();
                if (ownCache)
                {
                    cached = new(plan, metadata!);
                    _plans.Add(key, cached);
                    metadata = null;
                }
                _weights ??= pending;
                pending = null;
                cached!.Sessions++;
                _sessions++;
                if (plan.UsesPackedWeights) _packedSessions++;
                return session;
            }
            catch { pending?.Dispose(); workspace?.Dispose(); metadata?.Dispose(); throw; }
        }
    }

    private void Free()
    {
        foreach (var cached in _plans.Values) cached.Dispose();
        _plans.Clear();
        DisposePackedWeights();
        _resident.Dispose();
    }

    private void DisposePackedWeights()
    {
        _weights?.Dispose();
        _weights = null;
    }

    internal void Release(PlanKey key)
    {
        lock (_gate)
        {
            if (_plans.TryGetValue(key, out var cached))
            {
                bool packed = cached.Graph.UsesPackedWeights;
                if (packed) _packedSessions--;
                if (--cached.Sessions == 0)
                {
                    _plans.Remove(key);
                    cached.Dispose();
                    if (packed && _packedSessions == 0) DisposePackedWeights();
                }
            }
            if (--_sessions == 0 && _image == null) Free();
        }
    }

    public void Dispose()
    {
        lock (_gate)
        {
            _image = null;
            if (_sessions == 0) Free();
        }
    }
}

public sealed class OnnxTokenSession : IDisposable
{
    private readonly OnnxTokenModel _owner;
    private readonly ModelLoader _loader;
    private readonly OnnxTokenModel.PlanKey _key;
    private readonly MemoryReservation _workspace;
    private CompiledGraph? _plan;
    private float[] _arena;
    private int _state;

    internal OnnxTokenSession(OnnxTokenModel owner, ModelLoader loader, CompiledGraph plan,
        OnnxTokenModel.PlanKey key, MemoryReservation workspace)
    {
        _owner = owner;
        _loader = loader;
        _key = key;
        _workspace = workspace;
        _plan = plan;
        Inputs = Array.AsReadOnly(plan.Graph.Tensors.Take(owner.InputNames.Count).ToArray());
        Output = plan.Graph.Tensors[plan.Graph.Output];
        UsesPackedWeights = plan.UsesPackedWeights;
        WorkspaceBytes = plan.Graph.Plan.PeakWorkspaceBytes;
        _arena = new float[WorkspaceBytes / 4];
    }

    public IReadOnlyList<GraphTensor> Inputs { get; }
    public GraphTensor Output { get; }
    public bool UsesPackedWeights { get; }
    public int WorkspaceBytes { get; }

    /// <summary>Accepts each declared INT64 input once, in any order. Values must fit Int32.
    /// Outputs are copied only on success. Use separate sessions for concurrent work.</summary>
    public void Run(ReadOnlySpan<OnnxTokenInput> inputs, Span<float> output, CancellationToken cancellationToken = default)
    {
        int state = Interlocked.CompareExchange(ref _state, 1, 0);
        ObjectDisposedException.ThrowIf(state == 2, this);
        if (state != 0) throw new InvalidOperationException("ONNX token session is busy.");
        try
        {
            if (inputs.Length != Inputs.Count || output.Length != Output.Elements)
                throw new ArgumentException("ONNX input count or output size mismatch.");
            _loader.CpuScheduler.Execute(new Request(this, inputs, output), static (r, ct) => r.Run(ct), cancellationToken);
        }
        finally { Volatile.Write(ref _state, 0); }
    }

    internal readonly ref struct Request(OnnxTokenSession session, ReadOnlySpan<OnnxTokenInput> inputs, Span<float> output)
    {
        private readonly ReadOnlySpan<OnnxTokenInput> _inputs = inputs;
        private readonly Span<float> _output = output;

        internal void Run(CancellationToken ct)
        {
            var plan = session._plan!;
            int used = 0;
            foreach (var input in _inputs)
            {
                int i = 0;
                while (i < session.Inputs.Count && session.Inputs[i].Name != input.Name) i++;
                if (i == session.Inputs.Count || (used & (1 << i)) != 0 || input.Values.Length != session.Inputs[i].Elements)
                    throw new ArgumentException("Unknown, duplicate or incorrectly sized ONNX token input.");
                used |= 1 << i;
                var src = input.Values.Span;
                // Store indices as signed integer bits in Core's four-byte arena.
                // Never pass an ID through a lossy floating-point conversion.
                var dest = MemoryMarshal.Cast<float, int>(session._arena.AsSpan(plan.Graph.Offsets[i] / 4, src.Length));
                for (int j = 0; j < src.Length; j++)
                {
                    if ((j & 1023) == 0) ct.ThrowIfCancellationRequested();
                    dest[j] = checked((int)src[j]);
                }
            }
            plan.Execute(session._loader.Kernels, session._arena, ct);
            ct.ThrowIfCancellationRequested();
            session._arena.AsSpan(plan.Graph.Offsets[plan.Graph.Output] / 4, _output.Length).CopyTo(_output);
        }
    }

    public void Dispose()
    {
        int state = Interlocked.CompareExchange(ref _state, 2, 0);
        if (state == 1) throw new InvalidOperationException("ONNX token session is busy.");
        if (state == 2) return;
        _arena.AsSpan().Clear();
        _arena = [];
        _plan = null;
        _workspace.Dispose();
        _owner.Release(_key);
    }
}
