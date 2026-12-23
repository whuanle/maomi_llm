using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;
using Microsoft.ML.OnnxRuntime;

internal sealed class Reader(Request request, string[] characters)
{
    private readonly byte[] _scratch = new byte[3 * 48 * 320];

    internal OcrRecResult Run(in ImageView line)
    {
        ImagePreprocessor.Recognition(line, _scratch, request.Input, default);
        request.Run(request.Input, request.Output, default);
        return CtcDecoder.Decode(request.Output, 40, characters, default);
    }
}

internal sealed class Networks(string engine, int workers, int threads) : IDisposable
{
    private readonly Stack<IDisposable> _owners = new();

    private T Own<T>(T value) where T : IDisposable
    {
        _owners.Push(value);
        return value;
    }

    public Request[] Load(string path, long[] input, long[] output)
    {
        var requests = new Request[workers];
        if (engine == "ov")
        {
            var model = Own(new OpenVino.Model(path, input, workers, threads));
            for (int i = 0; i < workers; i++)
                requests[i] = Own(new OpenVino.Infer(model, input, output));
        }
        else if (engine == "ort")
        {
            using var options = new SessionOptions
            {
                GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
                ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
                IntraOpNumThreads = threads, InterOpNumThreads = 1
            };
            // Prevent idle detector pools from stealing cycles from the recognizer.
            if (threads > 1) options.AddSessionConfigEntry("session.intra_op.allow_spinning", "0");
            InferenceSession? shared = null;
            for (int i = 0; i < workers; i++)
            {
                if (shared is null || threads > 1) shared = Own(new InferenceSession(path, options));
                requests[i] = Own(new OrtRequest(shared, input, output));
            }
        }
        else throw new ArgumentException(engine);
        return requests;
    }

    public void Dispose()
    {
        while (_owners.TryPop(out var resource)) resource.Dispose();
    }
}

internal abstract class Request(long[] input, long[] output) : IDisposable
{
    private static float[] Buffer(long[] shape) =>
        GC.AllocateArray<float>(shape.Aggregate(1, (n, d) => checked(n * (int)d)), pinned: true);

    public float[] Input { get; } = Buffer(input);
    public float[] Output { get; } = Buffer(output);

    public void Run(float[] x, float[] y, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (x != Input || y != Output) throw new ArgumentException("Network buffers changed");
        InferOnce();
    }

    protected abstract void InferOnce();
    public abstract void Dispose();
}

internal sealed class OrtRequest : Request
{
    private readonly InferenceSession _model;
    private readonly RunOptions _options = new();
    private readonly OrtValue[] _inputs, _outputs;

    public OrtRequest(InferenceSession model, long[] input, long[] output) : base(input, output)
    {
        _model = model;
        _inputs = [OrtValue.CreateTensorValueFromMemory(Input, input)];
        _outputs = [OrtValue.CreateTensorValueFromMemory(Output, output)];
    }

    protected override void InferOnce() =>
        _model.Run(_options, _model.InputNames, _inputs, _model.OutputNames, _outputs);

    public override void Dispose()
    {
        _outputs[0].Dispose();
        _inputs[0].Dispose();
        _options.Dispose();
    }
}
