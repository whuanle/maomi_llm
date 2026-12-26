using System.Diagnostics;
using System.Globalization;
using System.Runtime.Intrinsics.X86;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Translation.Hunyuan;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;
using Maomi.LLM.Runtime.Models.Translation.Plamo;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
if (args.Length is < 4 or > 5)
    throw new ArgumentException("Expected family weights permits rounds [corpus.jsonl].");
var process = Process.GetCurrentProcess();
if (OperatingSystem.IsWindows() && Environment.GetEnvironmentVariable("TRANSLATION_CPU_MASK") is string mask)
    process.ProcessorAffinity = nint.Parse(mask);
int permits = int.Parse(args[2]), rounds = int.Parse(args[3]);
bool reverse = Environment.GetEnvironmentVariable("DECODER_DIRECTION") == "zh-en";
var adapter = args[0] switch
{
    "Plamo" => PlamoTranslationRuntime.Adapter,
    "Hunyuan" => HunyuanTranslationRuntime.Adapter,
    "IndexTranslate" => IndexTranslateRuntime.Adapter,
    _ => throw new ArgumentException("Unknown family.")
};
bool queued = Environment.GetEnvironmentVariable("DECODER_QUEUE") == "1";
#if DECODER_CASES || DECODER_LENGTH || ROUND6
Func<string, int> count;
#endif
var loader = new ModelLoader(new() { MaxCpuConcurrency = permits, MaxControlledBytes = 8L << 30 },
    adapters: new ModelAdapterRegistry(adapter));
using var scheduler = loader.CpuScheduler;
var load = Stopwatch.StartNew();
using (var model = loader.Load(args[1]))
{
    load.Stop();
#if DECODER_CASES || DECODER_LENGTH || ROUND6
    count = args[0] switch
    {
        "Plamo" => s => model.CountPlamoInputTokens(reverse ? new(s, "zh-hans", "en") : new(s)),
        "Hunyuan" => s => model.CountHunyuanInputTokens(reverse ? new(s, "zh", "en") : new(s)),
        _ => s => model.CountIndexTranslateInputTokens(reverse ? new(s, "zh", "en") : new(s))
    };
#endif
    await using var runtime = model.CreateInferenceRuntime(new()
    {
        WorkerCount = 1, MaxSessions = 2, MaxOperationStateBytes = 110L << 20, StreamBufferCapacity = 192
    });
    Console.WriteLine(JsonSerializer.Serialize(new
    {
        family = args[0], model.Descriptor.ValidatedProfile!.ProfileName, permits,
        mask = Environment.GetEnvironmentVariable("TRANSLATION_CPU_MASK"), version = Environment.Version.ToString(),
        avx2 = Avx2.IsSupported, fma = Fma.IsSupported, avx512 = Avx512F.IsSupported,
        loadMs = load.Elapsed.TotalMilliseconds, reserved = loader.Budget.ReservedBytes
    }));
    var streaming = new InferenceSubmissionOptions { Streaming = !queued };
    switch (args[0])
    {
        case "Plamo":
        {
            await using var session = runtime.CreatePlamoTranslationSession(model);
            await using var batch = runtime.CreatePlamoTranslationBatchSession(model);
            await Measure<PlamoTranslationRequest, PlamoTranslationResult>(
                s => reverse ? new(s, "zh-hans", "en") : new(s), r => session.Submit(r, streaming), r => batch.Submit(r, streaming),
                r => new(r.Text, r.TokenIds, r.SourceTokenCount, r.InputTokenCount, r.CacheCount, r.ForcedEos));
            break;
        }
        case "Hunyuan":
        {
            await using var session = runtime.CreateHunyuanTranslationSession(model);
            await using var batch = runtime.CreateHunyuanTranslationBatchSession(model);
            await Measure<HunyuanTranslationRequest, HunyuanTranslationResult>(
                s => reverse ? new(s, "zh", "en") : new(s), r => session.Submit(r, streaming), r => batch.Submit(r, streaming),
                r => new(r.Text, r.TokenIds, r.SourceTokenCount, r.InputTokenCount, r.CacheCount, r.ForcedEos));
            break;
        }
        case "IndexTranslate":
        {
            await using var session = runtime.CreateIndexTranslateTranslationSession(model);
            await using var batch = runtime.CreateIndexTranslateTranslationBatchSession(model);
            await Measure<IndexTranslateTranslationRequest, IndexTranslateTranslationResult>(
                s => reverse ? new(s, "zh", "en") : new(s), r => session.Submit(r, streaming), r => batch.Submit(r, streaming),
                r => new(r.Text, r.TokenIds, r.SourceTokenCount, r.InputTokenCount, r.CacheCount, r.ForcedEos));
            break;
        }
    }
}
if (loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0 ||
    scheduler.ActiveCompute != 0 || scheduler.HighWaterCompute > permits)
    throw new InvalidOperationException("Unreleased resources or exceeded CPU budget.");

async Task Measure<TRequest, TResult>(Func<string, TRequest> request,
    Func<TRequest, InferenceTask<TResult>> single, Func<TRequest[], InferenceTask<IReadOnlyList<TResult>>> batch,
    Func<TResult, Output> convert)
{
#if ROUND6
    if (queued) throw new InvalidOperationException("Timeline requires streaming.");
    await Timeline.Measure(args[4], args[0], process, request, single, batch, convert, count);
#else
    if (queued)
    {
        async Task<Output[]> RunReady(string[] sources)
        {
            if (sources.Length == 1)
            {
                var result = await single(request(sources[0])).Completion;
                return [convert(Get(result))];
            }
            var batchResult = await batch(sources.Select(request).ToArray()).Completion;
            return Get(batchResult).Select(convert).ToArray();
        }
#if DECODER_CASES
        await DocumentCases.Measure(args[4], reverse, count, RunReady);
#elif DECODER_LENGTH
        await QueuedBatch.Measure(args[4], args[0], process, RunReady, count);
#else
        await QueuedBatch.Measure(args[4], args[0], process, RunReady);
#endif
        return;
    }
    string[][] groups = args.Length == 5
        ? File.ReadLines(args[4]).Select(line => JsonSerializer.Deserialize<string[]>(line)!).ToArray()
        : [
            ["Save changes?"],
            ["The train arrives at noon.", "Check the order number.", "The door is closed."],
            ["Do not restart the server on port 8080."]
        ];
    for (int round = 0; round <= rounds; round++)
    {
        string warmup = Environment.GetEnvironmentVariable("DECODER_WARMUP") ?? (reverse ? "早上好。" : "Good morning.");
        string[][] scheduled = round == 0 ? [[warmup]] : groups;
        for (int i = 0; i < scheduled.Length; i++)
        {
            string[] sources = scheduled[(i + Math.Max(0, round - 1)) % scheduled.Length];
            int size = sources.Length;
            var ids = sources.Select(_ => new List<int>()).ToArray();
            double[] first = new double[size];
            long before = GC.GetTotalAllocatedBytes(true);
            TimeSpan cpu = process.TotalProcessorTime;
            long start = Stopwatch.GetTimestamp();
            double Now() => Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            void Track(int row, int id)
            {
                if (id == -1) return;
                if (ids[row].Count == 0) first[row] = Now();
                ids[row].Add(id);
            }
            Output[] outputs;
            if (size == 1)
            {
                var task = single(request(sources[0]));
                await foreach (var e in task.Events)
                    if (!e.IsTerminal) Track(0, int.Parse(e.Delta!));
                outputs = [convert(Get(await task.Completion))];
            }
            else
            {
                var task = batch(sources.Select(request).ToArray());
                await foreach (var e in task.Events)
                {
                    if (e.IsTerminal) continue;
                    var delta = e.Delta!.Split(',');
                    for (int j = 0; j < size; j++) Track(j, int.Parse(delta[j]));
                }
                outputs = Get(await task.Completion).Select(convert).ToArray();
            }
            double ms = Now(), cpuMs = (process.TotalProcessorTime - cpu).TotalMilliseconds;
            long allocated = GC.GetTotalAllocatedBytes(true) - before;
            process.Refresh();
            for (int j = 0; j < size; j++)
            {
                var item = outputs[j];
                if (!item.Ids.Skip(item.Prompt).SequenceEqual(ids[j]) || item.Cache != item.Ids.Count - 1)
                    throw new InvalidDataException($"Streaming or cache mismatch in row {j}.");
            }
            Console.WriteLine(JsonSerializer.Serialize(new
            {
                round, size, ms, cpuMs, first, allocated, process.WorkingSet64, process.PeakWorkingSet64,
                scheduler.HighWaterCompute, sources, outputs
            }));
        }
    }
#endif
}
#if !ROUND6
static T Get<T>(InferenceResult<T> result) => result.Status == InferenceTaskStatus.Completed
    ? result.Output! : throw new InvalidOperationException(result.Error?.Message);

#endif
record Output(string Text, IReadOnlyList<int> Ids, int Source, int Prompt, int Cache, bool ForcedEos);
