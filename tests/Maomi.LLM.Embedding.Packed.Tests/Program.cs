using System.Diagnostics;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Models.Embedding.Bert;
using Maomi.LLM.Runtime.Models.Embedding.Bge;
using Maomi.LLM.Runtime.Models.Embedding.E5;
using Maomi.LLM.Runtime.Models.Embedding.Gte;
using Maomi.LLM.Runtime.Models.Embedding.MiniLM;

if (args.Length == 0) { MathChecks.Run(); return; }
if (args.Length < 2) throw new ArgumentException("Supply model root and MiniLM safetensors path, optionally an ID filter and CPU permits.");
if (args.Contains("native") && System.Runtime.CompilerServices.RuntimeFeature.IsDynamicCodeSupported)
    throw new InvalidOperationException("Expected Native AOT.");
int permits = args.Length > 3 ? int.Parse(args[3]) : 1;
bool scalar = args.Contains("scalar");
bool noFma = args.Contains("no-fma");
bool strictMath = args.Contains("strict");
string[] ids = ["bge-small-zh-v1.5", "bge-small-en-v1.5", "e5-small-v2", "gte-small",
    "minilm-l6-v2", "minilm-l6-v2-f32", "minilm-l6-v2-f16", "minilm-l6-v2-q8_0"];
try { _ = new BertBatch(["one"]); throw new InvalidDataException("Undersized batch."); }
catch (ArgumentOutOfRangeException) { }
try { _ = new BertBatch(Enumerable.Repeat("x", 9).ToArray()); throw new InvalidDataException("Oversized batch."); }
catch (ArgumentOutOfRangeException) { }
var selected = ids.Where(s => args.Length < 3 || s.Contains(args[2], StringComparison.Ordinal)).ToArray();
if (selected.Length == 0) throw new ArgumentException("No model ID matched the filter.");
Console.WriteLine("id,packedAdapter,reservedB,loadMs,coldCheckMs,direct8Ms,batch8Ms,maxAbs,allowFp32,usesFp32Fma,cancelled");
foreach (string id in selected)
{
    string family = id.Split('-')[0];
    bool mini = family == "minilm";
    string path = !mini ? Path.Combine(args[0], id, "model.safetensors")
        : id == "minilm-l6-v2" ? args[1] : Path.Combine(args[0], "minilm-l6-v2", id + ".gguf");
    int max = mini ? 256 : 512;
    string tooLong = string.Join(' ', Enumerable.Repeat("a", max + 1));
    string[] texts = ["reset password", "API v2 [PAD] 401", "", "Café Test", "a b c",
        "reset password", "where can I find details for an order placed last year", "a b c d e f g h i j k l m n o"];
    var options = new BertEmbeddingOptions { Role = EmbeddingTextRole.Query };
    List<EmbeddingResult> reference = [];
    foreach (bool packed in new[] { false, true })
    {
        var adapter = family switch
        {
            "bge" => packed ? BgeEmbeddingRuntime.PackedAdapter : BgeEmbeddingRuntime.Adapter,
            "e5" => packed ? E5EmbeddingRuntime.PackedAdapter : E5EmbeddingRuntime.Adapter,
            "gte" => packed ? GteEmbeddingRuntime.PackedAdapter : GteEmbeddingRuntime.Adapter,
            _ => packed ? MiniLmEmbeddingRuntime.PackedAdapter : MiniLmEmbeddingRuntime.Adapter
        };
        var loader = new ModelLoader(new()
        {
            MaxControlledBytes = 512L << 20,
            MaxCpuConcurrency = permits,
            CpuKernels = new()
            {
                AllowFp32Accumulation = packed && !strictMath,
                Mode = scalar ? CpuKernelMode.Scalar : CpuKernelMode.Auto,
                Fma = noFma ? FmaMode.Disabled : FmaMode.Auto
            }
        }, adapters: new(adapter));
        var clock = Stopwatch.StartNew();
        using var model = loader.Load(path);
        if (packed && args.Contains("require-fma") && !model.Kernels.UsesFp32Fma)
            throw new InvalidOperationException("Expected AVX2/FMA.");
        double load = clock.Elapsed.TotalMilliseconds;
        IEmbeddingSession Single() => family switch
        {
            "bge" => model.CreateBgeEmbeddingSession(options),
            "e5" => model.CreateE5EmbeddingSession(options),
            "gte" => model.CreateGteEmbeddingSession(options),
            _ => model.CreateMiniLmEmbeddingSession()
        };
        using var direct = Single();
        using var other = Single();
        clock.Restart();
        bool cancelled = false;
        if (packed)
        {
            using var cancel = new CancellationTokenSource();
            cancel.CancelAfter(4);
            try { direct.Run(texts[0], cancel.Token); }
            catch (OperationCanceledException) { cancelled = true; }
        }
        var first = Task.Run(() => direct.Run(texts[0]));
        var second = Task.Run(() => other.Run(texts[0]));
        await Task.WhenAll(first, second);
        Check(first.Result, second.Result, true);
        double cold = clock.Elapsed.TotalMilliseconds;
        await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 1, MaxSessions = 2 });
        async Task<InferenceResult<IReadOnlyList<EmbeddingResult>>> Batch(string[] inputs, bool strict)
        {
            if (mini)
            {
                await using var session = runtime.CreateMiniLmBatchSession(model, new() { RejectTruncation = strict });
                return await session.Submit(new MiniLmBatch(inputs)).Completion;
            }
            var opt = options with { RejectTruncation = strict };
            await using var batch = family switch
            {
                "bge" => runtime.CreateBgeBatchSession(model, opt),
                "e5" => runtime.CreateE5BatchSession(model, opt),
                _ => runtime.CreateGteBatchSession(model, opt),
            };
            var snapshot = new BertBatch(inputs);
            inputs[0] = "mutated";
            return await batch.Submit(snapshot).Completion;
        }
        if (family == "bge")
        {
            var observer = new CheckLayers();
            var program = new BgeEmbeddingProgram(model, options, observer);
            await using var observed = runtime.CreateSession(model, adapter, program);
            var full = await observed.Submit(texts[0]).Completion;
            if (observer.Seen != program.Definition.Layers + 1 || full.Output is null)
                throw new InvalidDataException("Incomplete BGE observations.");
            Check(first.Result, full.Output, true);
        }
        var failed = await Batch([texts[0], tooLong], true);
        if (failed.Status != InferenceTaskStatus.Failed || failed.Output != null || failed.Error?.Code != EngineError.InputLimitExceeded)
            throw new InvalidDataException($"Partial strict batch published {failed.Error}");
        clock.Restart();
        var vectors = texts.Select(t => direct.Run(t)).ToArray();
        double solo = clock.Elapsed.TotalMilliseconds;
        clock.Restart();
        var result = await Batch(texts.ToArray(), false);
        double batch = clock.Elapsed.TotalMilliseconds;
        if (result.Output?.Count != texts.Length) throw new InvalidDataException($"Batch failed {result.Error}");
        double maxError = 0;
        for (int i = 0; i < texts.Length; i++)
        {
            if (!packed) reference.Add(vectors[i]);
            Check(vectors[i], result.Output[i], true);
            maxError = Math.Max(maxError, Check(reference[i], vectors[i], !model.Kernels.UsesFp32Fma));
        }
        var split = await Batch([texts[0], tooLong, texts[2]], false);
        if (split.Output?.Count != 3 || !split.Output[1].Truncated || split.Output[1].TokenCount != max)
            throw new InvalidDataException($"Missing truncation or incorrect split {split.Error}");
        Check(vectors[0], split.Output[0], true);
        Check(vectors[2], split.Output[2], true);
        Check(direct.Run(tooLong), split.Output[1], true);
        if (!packed) reference.Add(split.Output[1]);
        maxError = Math.Max(maxError, Check(reference[^1], split.Output[1], !model.Kernels.UsesFp32Fma));
        await runtime.DisposeAsync();
        direct.Dispose(); other.Dispose(); model.Dispose();
        if (loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0)
            throw new InvalidDataException("Resource leak.");
        Check(first.Result, result.Output[0], true);
        loader.CpuScheduler.Dispose();
        Console.WriteLine(FormattableString.Invariant($"{id},{packed},{model.ControlledBytes},{load:F2},{cold:F2},{solo:F2},{batch:F2},{maxError:E5},{model.Kernels.AllowFp32Accumulation},{model.Kernels.UsesFp32Fma},{cancelled}"));
    }
}

static double Check(EmbeddingResult a, EmbeddingResult b, bool exact)
{
    if (a.TokenCount != b.TokenCount || a.Truncated != b.Truncated || a.Vector.Count != b.Vector.Count)
        throw new InvalidDataException("Changed shape or truncation.");
    double xx = 0, yy = 0, xy = 0, error = 0;
    for (int i = 0; i < a.Vector.Count; i++)
    {
        double x = a.Vector[i], y = b.Vector[i];
        error = Math.Max(error, Math.Abs(x - y));
        xx += x * x; yy += y * y; xy += x * y;
    }
    double cos = xy / Math.Sqrt(xx * yy);
    if (!(cos >= .999999 && error <= (exact ? 0 : 5e-5) && Math.Abs(yy - 1) < 1e-5))
        throw new InvalidDataException($"Vector mismatch tokens={a.TokenCount} exact={exact} cosine={cos} max={error}");
    return error;
}

sealed class CheckLayers : IBertEmbeddingObserver
{
    internal int Seen { get; private set; }
    private int _length;
    public void Tokens(ReadOnlySpan<int> ids, bool truncated) => _length = ids.Length;
    public void Hidden(int layer, ReadOnlySpan<float> values, int tokens, int width)
    {
        if (_length != tokens || layer != Seen - 1 || values.Length != tokens * width)
            throw new InvalidDataException("Layer lost rows.");
        Seen++;
    }
}
