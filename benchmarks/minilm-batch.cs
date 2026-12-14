#:property PublishAot=false
#:property IsAotCompatible=false
#:property PublishTrimmed=false
#:property EnableTrimAnalyzer=false
#:project ../src/Maomi.LLM.Runtime.Embedding.MiniLM/Maomi.LLM.Runtime.Embedding.MiniLM.csproj
using System.Diagnostics;
using System.Globalization;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Models.Embedding.MiniLM;

if (args.Length != 3) throw new ArgumentException("Expected model root, CPU permits and rounds.");
CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
int permits = int.Parse(args[1]), rounds = int.Parse(args[2]);
ArgumentOutOfRangeException.ThrowIfLessThan(rounds, 1);
if (OperatingSystem.IsWindows() && Environment.GetEnvironmentVariable("EMBED_CPU_MASK") is string mask)
    Process.GetCurrentProcess().ProcessorAffinity = nint.Parse(mask);
Console.WriteLine("model,permits,size,round,mode,group_ms,tokens,peak");
foreach (var name in new[] { "q8_0", "f16", "f32", "safe" })
{
    var path = name == "safe" ? "artifacts/models/embedding/model.safetensors"
        : Path.Combine(args[0], $"minilm-l6-v2/minilm-l6-v2-{name}.gguf");
    var loader = new ModelLoader(new EngineOptions { MaxControlledBytes = 1L << 30, MaxCpuConcurrency = permits, MaxSessions = 10 },
        adapters: new ModelAdapterRegistry(MiniLmEmbeddingRuntime.Adapter));
    using var cpu = loader.CpuScheduler;
    using (var model = loader.Load(path))
    {
        await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 4, MaxSessions = 10 });
        var sessions = Enumerable.Range(0, 8).Select(_ => runtime.CreateMiniLmEmbeddingSession(model)).ToArray();
        await using var batch = runtime.CreateMiniLmBatchSession(model);
        await using var strict = runtime.CreateMiniLmBatchSession(model, new() { RejectTruncation = true });
        async Task<EmbeddingResult> Single(int index, string text) =>
            Read(await sessions[index].Submit(text).Completion);
        string[] texts = ["Fresh apples and sweet pears in a basket.", "A train to Paris.", "What is a vector?",
            "今天下雨了。", "Food and drinks", "A truck carries apples to the market.", "Hello!", "Fresh apples and sweet pears in a basket."];
        var longText = string.Concat(Enumerable.Repeat(" fruit", 260));
        var boundary = string.Concat(Enumerable.Repeat(" apple", 126));
        string[] split = [boundary, boundary, "", longText, "[PAD]", "🍎", "中", "中"];
        var request = new MiniLmBatch(split);
        var reference = new EmbeddingResult[split.Length];
        for (int i = 0; i < split.Length; i++) reference[i] = await Single(i, split[i]);
        split[0] = "changed";
        if (reference[0].TokenCount != 128 || !reference[3].Truncated) throw new InvalidDataException("Split fixture.");
        if ((await strict.Submit(request).Completion).Error?.Code != EngineError.InputLimitExceeded)
            throw new InvalidDataException("Missing truncation refusal.");
        using var stop = new CancellationTokenSource();
        var interrupted = batch.Submit(request, cancellationToken: stop.Token);
        stop.CancelAfter(2);
        if ((await interrupted.Completion).Status != InferenceTaskStatus.Cancelled)
            throw new InvalidDataException("Missing cancellation.");
        Check(reference, Read(await batch.Submit(request).Completion));
        try { _ = new MiniLmBatch(["one"]); throw new InvalidDataException("Invalid size."); }
        catch (ArgumentOutOfRangeException) { }
        try { _ = new MiniLmBatch(new string[9]); throw new InvalidDataException("Invalid size."); }
        catch (ArgumentOutOfRangeException) { }

        foreach (int size in new[] { 2, 4, 8 })
        {
            string[] input = texts[..size];
            var gold = new EmbeddingResult[size];
            for (int i = 0; i < size; i++) gold[i] = await Single(i, input[i]);
            string[] modes = ["serial", "concurrent", "batch"];
            for (int round = 0; round <= rounds; round++)
            for (int k = 0; k < 3; k++)
            {
                string mode = modes[(round + (round % 2 == 0 ? k : 2 - k)) % 3];
                long start = Stopwatch.GetTimestamp();
                IReadOnlyList<EmbeddingResult> results;
                if (mode == "serial")
                {
                    var items = new EmbeddingResult[size];
                    for (int i = 0; i < size; i++) items[i] = await Single(i, input[i]);
                    results = items;
                }
                else if (mode == "concurrent")
                    results = await Task.WhenAll(Enumerable.Range(0, size).Select(i => Single(i, input[i])));
                else results = Read(await batch.Submit(new MiniLmBatch(input)).Completion);
                double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                Check(gold, results);
                if (cpu.HighWaterCompute > permits) throw new InvalidDataException("CPU budget.");
                if (round > 0)
                    Console.WriteLine($"{name},{permits},{size},{round},{mode},{ms:F4},{gold.Sum(x => x.TokenCount)},{cpu.HighWaterCompute}");
            }
        }
        foreach (var session in sessions) await session.DisposeAsync();
    }
    if (loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0 || cpu.ActiveCompute != 0)
        throw new InvalidDataException("Resource leak.");
}

static T Read<T>(InferenceResult<T> result) where T : class =>
    result.Output ?? throw new InvalidDataException(result.Error?.Message);

static void Check(EmbeddingResult[] gold, IReadOnlyList<EmbeddingResult> items)
{
    if (items.Count != gold.Length) throw new InvalidDataException("Batch count.");
    for (int i = 0; i < gold.Length; i++)
    {
        var a = gold[i]; var b = items[i];
        if (a.TokenCount != b.TokenCount || a.Truncated != b.Truncated || b.Vector.Count != 384 ||
            !a.Vector.Select(BitConverter.SingleToInt32Bits).SequenceEqual(b.Vector.Select(BitConverter.SingleToInt32Bits)))
            throw new InvalidDataException($"Batch result differs at index {i}.");
    }
}
