using System.Reflection;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Maomi.LLM.Runtime.Onnx;

namespace Maomi.LLM.Runtime.Models.Vision.Yolo;

internal sealed class OnnxRuntimeYoloInferenceModel : IYoloInferenceModel
{
    private readonly object _gate = new();
    private readonly int[] _inputShape;
    private readonly int[] _outputShape;
    private readonly long[] _nativeInputShape;
    private readonly long[] _nativeOutputShape;
    private readonly string _inputName;
    private readonly string _outputName;
    private readonly int _inputElements;
    private readonly int _outputElements;
    private readonly long _sessionBufferBytes;
    private readonly int _maxSessions;
    private InferenceSession? _session;
    private long _reservedBytes;
    private int _activeSessions;
    private bool _closed;

    internal static string PackageVersion
    {
        get
        {
            Assembly assembly = typeof(OrtEnv).Assembly;
            string? informational = assembly
                .GetCustomAttribute<AssemblyInformationalVersionAttribute>()?
                .InformationalVersion;
            string? version = informational?.Split('+', 2)[0] ??
                assembly.GetName().Version?.ToString();
            if (string.IsNullOrWhiteSpace(version))
                throw new InvalidOperationException("ONNX Runtime did not report a package version.");
            return version;
        }
    }

    internal static string RuntimeVersion
    {
        get
        {
            string version = OrtEnv.Instance().GetVersionString();
            if (string.IsNullOrWhiteSpace(version))
                throw new InvalidOperationException("ONNX Runtime did not report a native version.");
            return version;
        }
    }

    internal OnnxRuntimeYoloInferenceModel(YoloValidatedPackage package,
        YoloOnnxRuntimeOptions options, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        OnnxGraphSignature graph = OnnxGraphInspector.Inspect(package.OnnxBytes, cancellationToken);
        ValidateGraph(graph, package.Metadata);
        InferenceSession? session = null;
        try
        {
            using var nativeOptions = new SessionOptions
            {
                GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
                ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
                IntraOpNumThreads = options.IntraOpNumThreads,
                InterOpNumThreads = options.InterOpNumThreads,
            };
            nativeOptions.AppendExecutionProvider_CPU(1);
            cancellationToken.ThrowIfCancellationRequested();
            session = new InferenceSession(package.OnnxBytes, nativeOptions);
            ValidateSession(session, graph.InputName, graph.InputShape,
                graph.OutputName, graph.OutputShape);
            cancellationToken.ThrowIfCancellationRequested();
            long[] nativeInputShape = graph.InputShape.Select(value => (long)value).ToArray();
            long[] nativeOutputShape = graph.OutputShape.Select(value => (long)value).ToArray();
            int inputElements = Count(graph.InputShape);
            int outputElements = Count(graph.OutputShape);
            long sessionBufferBytes = checked(((long)inputElements + outputElements) * sizeof(float));

            _session = session;
            session = null;
            _inputShape = graph.InputShape;
            _outputShape = graph.OutputShape;
            _nativeInputShape = nativeInputShape;
            _nativeOutputShape = nativeOutputShape;
            _inputName = graph.InputName;
            _outputName = graph.OutputName;
            _inputElements = inputElements;
            _outputElements = outputElements;
            _sessionBufferBytes = sessionBufferBytes;
            _reservedBytes = package.OnnxBytes.LongLength;
            _maxSessions = options.MaxSessions;
            Opset = graph.Opset;
        }
        catch
        {
            session?.Dispose();
            throw;
        }
    }

    public int[] InputShape => _inputShape;
    public int[] OutputShape => _outputShape;
    public int? Opset { get; }

    public long ReservedBytes
    {
        get
        {
            lock (_gate) return _reservedBytes;
        }
    }

    public int ActiveBudgetSessions
    {
        get
        {
            lock (_gate) return _activeSessions;
        }
    }

    public IYoloInferenceSession CreateSession()
    {
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_closed, this);
            InferenceSession session = _session ?? throw new ObjectDisposedException(nameof(OnnxRuntimeYoloInferenceModel));
            if (_activeSessions >= _maxSessions)
                throw new EngineException(EngineError.BudgetExceeded, "YOLO ONNX Runtime session limit exceeded.", "sessions");

            float[] input = [];
            float[] output = [];
            OrtValue? inputValue = null;
            OrtValue? outputValue = null;
            OrtIoBinding? ioBinding = null;
            RunOptions? runOptions = null;
            try
            {
                input = new float[_inputElements];
                output = new float[_outputElements];
                inputValue = OrtValue.CreateTensorValueFromMemory(
                    OrtMemoryInfo.DefaultInstance, input.AsMemory(), _nativeInputShape);
                outputValue = OrtValue.CreateTensorValueFromMemory(
                    OrtMemoryInfo.DefaultInstance, output.AsMemory(), _nativeOutputShape);
                ioBinding = session.CreateIoBinding();
                ioBinding.BindInput(_inputName, inputValue);
                ioBinding.BindOutput(_outputName, outputValue);
                runOptions = new RunOptions();
                int activeSessions = checked(_activeSessions + 1);
                long reservedBytes = checked(_reservedBytes + _sessionBufferBytes);
                var inference = new OnnxRuntimeYoloInferenceSession(
                    this, session, input, output, inputValue, outputValue,
                    ioBinding, runOptions, _sessionBufferBytes);
                input = [];
                output = [];
                inputValue = null;
                outputValue = null;
                ioBinding = null;
                runOptions = null;
                _activeSessions = activeSessions;
                _reservedBytes = reservedBytes;
                return inference;
            }
            catch
            {
                input.AsSpan().Clear();
                output.AsSpan().Clear();
                try { ioBinding?.Dispose(); }
                finally
                {
                    try { inputValue?.Dispose(); }
                    finally
                    {
                        try { outputValue?.Dispose(); }
                        finally { runOptions?.Dispose(); }
                    }
                }
                throw;
            }
        }
    }

    internal void ReleaseSession(long bufferBytes)
    {
        InferenceSession? session = null;
        lock (_gate)
        {
            if (_activeSessions <= 0 || _reservedBytes < bufferBytes)
                throw new InvalidOperationException("YOLO ONNX Runtime session budget is inconsistent.");
            _activeSessions = checked(_activeSessions - 1);
            _reservedBytes = checked(_reservedBytes - bufferBytes);
            if (_closed && _activeSessions == 0)
            {
                session = _session;
                _session = null;
                _reservedBytes = 0;
            }
        }
        session?.Dispose();
    }

    public void Dispose()
    {
        InferenceSession? session = null;
        lock (_gate)
        {
            if (_closed) return;
            _closed = true;
            if (_activeSessions == 0)
            {
                session = _session;
                _session = null;
                _reservedBytes = 0;
            }
        }
        session?.Dispose();
    }

    private static void ValidateGraph(OnnxGraphSignature graph, YoloMeta metadata)
    {
        if (graph.Opset != metadata.Opset)
            throw new InvalidDataException("YOLO ONNX graph opset does not match meta.json.");
        if (graph.InputElementType != (int)TensorElementType.Float ||
            graph.OutputElementType != (int)TensorElementType.Float)
            throw new NotSupportedException("YOLO ONNX input and output must use FP32 values.");
        if (!graph.InputName.Equals(metadata.InputName, StringComparison.Ordinal))
            throw new InvalidDataException("YOLO ONNX graph input name does not match meta.json.");
        if (!graph.OutputName.Equals(metadata.OutputName, StringComparison.Ordinal))
            throw new InvalidDataException("YOLO ONNX graph output name does not match meta.json.");
        if (!graph.InputShape.AsSpan().SequenceEqual(metadata.InputShape))
            throw new InvalidDataException("YOLO ONNX graph input shape does not match meta.json.");
        if (!graph.OutputShape.AsSpan().SequenceEqual(metadata.OutputShape))
            throw new InvalidDataException("YOLO ONNX graph output shape does not match meta.json.");
    }

    private static void ValidateSession(InferenceSession session, string inputName, int[] inputShape,
        string outputName, int[] outputShape)
    {
        if (session.InputNames.Count != 1 || session.InputMetadata.Count != 1)
            throw new NotSupportedException("YOLO ONNX Runtime graph must have exactly one input.");
        if (session.OutputNames.Count != 1 || session.OutputMetadata.Count != 1)
            throw new NotSupportedException("YOLO ONNX Runtime graph must have exactly one output.");
        if (!session.InputNames[0].Equals(inputName, StringComparison.Ordinal) ||
            !session.InputMetadata.TryGetValue(inputName, out NodeMetadata? input))
            throw new InvalidDataException("YOLO ONNX Runtime input metadata name does not match the graph.");
        if (!session.OutputNames[0].Equals(outputName, StringComparison.Ordinal) ||
            !session.OutputMetadata.TryGetValue(outputName, out NodeMetadata? output))
            throw new InvalidDataException("YOLO ONNX Runtime output metadata name does not match the graph.");
        ValidateTensor(input, inputShape, "input");
        ValidateTensor(output, outputShape, "output");
    }

    private static void ValidateTensor(NodeMetadata metadata, int[] shape, string description)
    {
        if (metadata.OnnxValueType != OnnxValueType.ONNX_TYPE_TENSOR ||
            metadata.ElementType != typeof(float) ||
            metadata.ElementDataType != TensorElementType.Float)
            throw new NotSupportedException($"YOLO ONNX Runtime {description} must be a FLOAT tensor.");
        bool matches = metadata.Dimensions.Length == shape.Length;
        for (int index = 0; matches && index < shape.Length; index++)
            matches = metadata.Dimensions[index] == shape[index];
        if (!matches)
            throw new InvalidDataException($"YOLO ONNX Runtime {description} shape does not match the graph.");
    }

    private static int Count(int[] shape)
    {
        try { return checked(shape.Aggregate(1, (left, right) => checked(left * right))); }
        catch (OverflowException error)
        {
            throw new NotSupportedException("YOLO ONNX tensor shape is too large.", error);
        }
    }
}

internal sealed class OnnxRuntimeYoloInferenceSession : IYoloInferenceSession
{
    private readonly OnnxRuntimeYoloInferenceModel _model;
    private readonly InferenceSession _session;
    private readonly OrtValue _inputValue;
    private readonly OrtValue _outputValue;
    private readonly OrtIoBinding _ioBinding;
    private readonly RunOptions _runOptions;
    private readonly long _bufferBytes;
    private float[] _input;
    private float[] _output;
    private int _disposed;

    internal OnnxRuntimeYoloInferenceSession(OnnxRuntimeYoloInferenceModel model,
        InferenceSession session, float[] input, float[] output,
        OrtValue inputValue, OrtValue outputValue, OrtIoBinding ioBinding,
        RunOptions runOptions, long bufferBytes)
    {
        _model = model;
        _session = session;
        _input = input;
        _output = output;
        _inputValue = inputValue;
        _outputValue = outputValue;
        _ioBinding = ioBinding;
        _runOptions = runOptions;
        _bufferBytes = bufferBytes;
    }

    public Memory<float> Input
    {
        get
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            return _input;
        }
    }

    public Memory<float> Output
    {
        get
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            return _output;
        }
    }

    public void Run(CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        cancellationToken.ThrowIfCancellationRequested();
        _session.RunWithBinding(_runOptions, _ioBinding);
        cancellationToken.ThrowIfCancellationRequested();
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        try { _ioBinding.Dispose(); }
        finally
        {
            try { _inputValue.Dispose(); }
            finally
            {
                try { _outputValue.Dispose(); }
                finally
                {
                    try { _runOptions.Dispose(); }
                    finally
                    {
                        _input.AsSpan().Clear();
                        _output.AsSpan().Clear();
                        _input = [];
                        _output = [];
                        _model.ReleaseSession(_bufferBytes);
                    }
                }
            }
        }
    }
}
