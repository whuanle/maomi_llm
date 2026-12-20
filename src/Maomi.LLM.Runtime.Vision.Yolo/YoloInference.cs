using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Onnx;

namespace Maomi.LLM.Runtime.Models.Vision.Yolo;

internal sealed record YoloValidatedPackage(
    byte[] OnnxBytes,
    YoloMeta Metadata,
    byte[] MetadataBytes);

internal interface IYoloInferenceModel : IDisposable
{
    int[] InputShape { get; }
    int[] OutputShape { get; }
    int? Opset { get; }
    long ReservedBytes { get; }
    int ActiveBudgetSessions { get; }
    IYoloInferenceSession CreateSession();
}

internal interface IYoloInferenceSession : IDisposable
{
    Memory<float> Input { get; }
    Memory<float> Output { get; }
    void Run(CancellationToken cancellationToken);
}

internal sealed class ManagedYoloInferenceModel : IYoloInferenceModel
{
    private readonly OnnxModel _graph;
    private readonly ModelLoader _loader;
    private readonly bool _ownsScheduler;

    internal ManagedYoloInferenceModel(OnnxModel graph, ModelLoader loader, bool ownsScheduler)
    {
        ArgumentNullException.ThrowIfNull(graph);
        ArgumentNullException.ThrowIfNull(loader);
        _graph = graph;
        _loader = loader;
        _ownsScheduler = ownsScheduler;
    }

    public int[] InputShape => _graph.Input.Shape.ToArray();
    public int[] OutputShape => _graph.Output.Shape.ToArray();
    public int? Opset => _graph.Opset;
    public long ReservedBytes => _loader.Budget.ReservedBytes;
    public int ActiveBudgetSessions => _loader.Budget.ActiveSessions;

    public IYoloInferenceSession CreateSession()
    {
        OnnxSession? session = null;
        MemoryReservation? buffers = null;
        try
        {
            session = _graph.CreateSession();
            int inputElements = _graph.Input.Elements;
            int outputElements = _graph.Output.Elements;
            long bufferBytes = checked(((long)inputElements + outputElements) * sizeof(float));
            buffers = _loader.Budget.Reserve(bufferBytes);
            var input = new float[inputElements];
            var output = new float[outputElements];
            var inference = new ManagedYoloInferenceSession(session, buffers, input, output);
            session = null;
            buffers = null;
            return inference;
        }
        catch
        {
            session?.Dispose();
            buffers?.Dispose();
            throw;
        }
    }

    public void Dispose()
    {
        try
        {
            _graph.Dispose();
        }
        finally
        {
            if (_ownsScheduler)
                _loader.CpuScheduler.Dispose();
        }
    }
}

internal sealed class ManagedYoloInferenceSession : IYoloInferenceSession
{
    private readonly OnnxSession _session;
    private readonly MemoryReservation _buffers;
    private float[] _input;
    private float[] _output;

    internal ManagedYoloInferenceSession(OnnxSession session, MemoryReservation buffers,
        float[] input, float[] output)
    {
        _session = session;
        _buffers = buffers;
        _input = input;
        _output = output;
    }

    public Memory<float> Input => _input;
    public Memory<float> Output => _output;

    public void Run(CancellationToken cancellationToken) =>
        _session.Run(_input, _output, cancellationToken);

    public void Dispose()
    {
        try
        {
            _session.Dispose();
        }
        finally
        {
            _input.AsSpan().Clear();
            _output.AsSpan().Clear();
            _input = [];
            _output = [];
            _buffers.Dispose();
        }
    }
}
