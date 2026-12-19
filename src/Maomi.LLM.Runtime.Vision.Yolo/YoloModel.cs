using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Onnx;

namespace Maomi.LLM.Runtime.Models.Vision.Yolo;

public sealed class YoloModel : IDisposable
{
    private readonly object _gate = new();
    private readonly MemoryBudget _budget;
    private readonly YoloMeta _metadata;
    private readonly bool _ownsScheduler;
    private ModelLoader? _loader;
    private OnnxModel? _graph;
    private int _sessions;
    private bool _closed;

    internal YoloModel(OnnxModel graph, ModelLoader loader, YoloMeta metadata, bool ownsScheduler)
    {
        ArgumentNullException.ThrowIfNull(graph);
        ArgumentNullException.ThrowIfNull(loader);
        ArgumentNullException.ThrowIfNull(metadata);
        _graph = graph;
        _loader = loader;
        _budget = loader.Budget;
        _metadata = metadata;
        _ownsScheduler = ownsScheduler;
    }

    public YoloSession CreateSession() => CreateSession(null, null);

    internal YoloSession CreateSession(IYoloPreprocessCheckpoint? preprocessCheckpoint,
        IYoloPostprocessCheckpoint? postprocessCheckpoint)
    {
        lock (_gate)
        {
            OnnxModel graph = _graph ?? throw new ObjectDisposedException(nameof(YoloModel));
            OnnxSession? onnx = null;
            MemoryReservation? buffers = null;
            try
            {
                onnx = graph.CreateSession();
                long bufferBytes = checked((graph.Input.Elements + (long)graph.Output.Elements) * sizeof(float));
                buffers = _budget.Reserve(bufferBytes);
                var input = new float[graph.Input.Elements];
                var output = new float[graph.Output.Elements];
                var session = new YoloSession(this, onnx, buffers, input, output,
                    graph.Output.Shape.ToArray(), _metadata.Names,
                    preprocessCheckpoint, postprocessCheckpoint);
                onnx = null;
                buffers = null;
                _sessions++;
                return session;
            }
            catch
            {
                onnx?.Dispose();
                buffers?.Dispose();
                throw;
            }
        }
    }

    internal long ReservedBytes => _budget.ReservedBytes;

    internal int[] InputShape
    {
        get
        {
            lock (_gate)
            {
                OnnxModel graph = _graph ?? throw new ObjectDisposedException(nameof(YoloModel));
                return graph.Input.Shape.ToArray();
            }
        }
    }

    internal int[] OutputShape
    {
        get
        {
            lock (_gate)
            {
                OnnxModel graph = _graph ?? throw new ObjectDisposedException(nameof(YoloModel));
                return graph.Output.Shape.ToArray();
            }
        }
    }

    internal int ActiveSessions
    {
        get
        {
            lock (_gate) return _sessions;
        }
    }

    internal int ActiveBudgetSessions => _budget.ActiveSessions;

    internal void ReleaseSession()
    {
        ModelLoader? loader = null;
        lock (_gate)
        {
            if (_sessions <= 0)
                throw new InvalidOperationException("YOLO session count is inconsistent.");
            _sessions--;
            if (_closed && _sessions == 0)
            {
                loader = _loader;
                _loader = null;
            }
        }
        if (_ownsScheduler)
            loader?.CpuScheduler.Dispose();
    }

    public void Dispose()
    {
        OnnxModel? graph = null;
        ModelLoader? loader = null;
        lock (_gate)
        {
            if (_closed) return;
            _closed = true;
            graph = _graph;
            _graph = null;
            if (_sessions == 0)
            {
                loader = _loader;
                _loader = null;
            }
        }
        try
        {
            graph?.Dispose();
        }
        finally
        {
            if (_ownsScheduler)
                loader?.CpuScheduler.Dispose();
        }
    }
}
