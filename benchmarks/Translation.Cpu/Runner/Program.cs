using System.Collections.Concurrent;
using System.Diagnostics;
using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;
using System.Text.Encodings.Web;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Models.Translation.Hunyuan;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;
using Maomi.LLM.Runtime.Models.Translation.M2M100;
using Maomi.LLM.Runtime.Models.Translation.Marian;
using Maomi.LLM.Runtime.Models.Translation.Plamo;
using Maomi.LLM.Runtime.Models.Translation.QingYi;

if (args.Length < 7)
    throw new ArgumentException("family weights input.jsonl warmup.jsonl output.json clients workers [affinity=85] [beam=2] [cores=4] [default|shared|replicas|pool]");
string family = args[0], path = args[1];
int clients = int.Parse(args[5]), workers = int.Parse(args[6]);
int affinity = args.Length > 7 ? int.Parse(args[7]) : 85;
int beam = args.Length > 8 ? int.Parse(args[8]) : 2;
int cores = args.Length > 9 ? int.Parse(args[9]) : 4;
if (clients < 1 || workers < 1 || workers > clients || cores < 1) throw new ArgumentOutOfRangeException(nameof(args));
using var process = Process.GetCurrentProcess();
if (affinity != 0 && (OperatingSystem.IsWindows() || OperatingSystem.IsLinux()))
    process.ProcessorAffinity = affinity;
var json = new JsonSerializerOptions { PropertyNamingPolicy = JsonNamingPolicy.CamelCase, Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping };
Input[] Read(string file) => File.ReadLines(file).Select(line => JsonSerializer.Deserialize<Input>(line, json)!).ToArray();
var inputs = Read(args[2]);
var warm = Read(args[3]);
if (inputs.Length == 0 || warm.Length == 0 || inputs.Select(x => x.Id).Distinct().Count() != inputs.Length ||
    warm.Select(x => x.Text).Intersect(inputs.Select(x => x.Text)).Any()) throw new InvalidDataException("Empty or overlapping split / duplicate IDs.");
ThreadPool.GetMinThreads(out int min, out int io);
ThreadPool.SetMinThreads(Math.Max(min, clients + workers + cores), io);
var load = Stopwatch.StartNew();
string layout = args.Length > 10 ? args[10] : "default";
using var engine = new Engine(family, path, workers, cores, beam, layout);
load.Stop();
process.Refresh();
long loaded = process.WorkingSet64;
var cold = Stopwatch.StartNew();
var first = engine.Translate(0, warm[0]);
cold.Stop();
for (int i = 1; i < Math.Max(workers, warm.Length); i++) engine.Translate(i % workers, warm[i % warm.Length]);
var pool = new ConcurrentQueue<int>(Enumerable.Range(0, workers));
using var permits = new SemaphoreSlim(workers, workers);
var results = new Measurement[inputs.Length];
using var start = new ManualResetEventSlim();
using var ready = new CountdownEvent(clients);
int next = -1;
var lanes = Enumerable.Range(0, clients).Select(_ => Task.Factory.StartNew(() =>
{
    ready.Signal();
    start.Wait();
    while (true)
    {
        int index = Interlocked.Increment(ref next);
        if (index >= inputs.Length) break;
        var input = inputs[index];
        long sent = Stopwatch.GetTimestamp();
        permits.WaitAsync().GetAwaiter().GetResult();
        if (!pool.TryDequeue(out var lane)) throw new InvalidOperationException();
        long admitted = Stopwatch.GetTimestamp();
        Output? output = null;
        string status;
        try
        {
            output = engine.Translate(lane, input);
            status = output.Limit ? "limit" : string.IsNullOrWhiteSpace(output.Text) ? "empty" : "ok";
        }
        catch (Exception e) { status = e.GetType().Name + " " + e.Message; }
        finally { pool.Enqueue(lane); permits.Release(); }
        results[index] = new(input.Id, input.Group, input.Source, input.Target, input.Text.EnumerateRunes().Count(),
            Stopwatch.GetElapsedTime(sent, admitted).TotalMilliseconds, Stopwatch.GetElapsedTime(sent).TotalMilliseconds, status, output);
    }
}, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default)).ToArray();
ready.Wait();
process.Refresh();
var cpu = process.TotalProcessorTime;
long allocated = GC.GetTotalAllocatedBytes(true);
var wall = Stopwatch.StartNew();
start.Set();
Task.WaitAll(lanes);
wall.Stop();
long allocatedBytes = GC.GetTotalAllocatedBytes(true) - allocated;
process.Refresh();
double cpuMs = (process.TotalProcessorTime - cpu).TotalMilliseconds;
var ok = results.Where(x => x.Status == "ok").OrderBy(x => x.Ms).ToArray();
double? P(double p) => ok.Length == 0 ? null : ok[(int)Math.Ceiling(ok.Length * p) - 1].Ms;
double seconds = wall.Elapsed.TotalSeconds;
var highWater = engine.HighWater;
var permitPeaks = engine.PermitPeaks;
long rss = process.WorkingSet64;
long peak = process.PeakWorkingSet64;
engine.Dispose();
process.Refresh();
var summary = new
{
    family, path, clients, workers, affinity, cores, beam, runtime = Environment.Version.ToString(),
    avx2 = Avx2.IsSupported, vnni = AvxVnni.IsSupported, fma = Fma.IsSupported, avx512 = Avx512F.IsSupported,
    adapter = engine.AdapterName,
    runner = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(typeof(Engine).Assembly.Location))),
    assembly = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(engine.AssemblyPath))),
    input = Path.GetFileName(args[2]), loadMs = load.Elapsed.TotalMilliseconds, firstMs = cold.Elapsed.TotalMilliseconds,
    first, loaded, peak, rss, allocatedBytes, cpuMs, seconds, layout, permitPeaks,
    afterDispose = process.WorkingSet64, remainingBudget = engine.Reserved,
    busyCores = cpuMs / 1000 / seconds, count = inputs.Length, success = ok.Length, rate = ok.Length / seconds,
    charsPerSecond = ok.Sum(x => x.Chars) / seconds, tokensPerSecond = ok.Sum(x => x.Output!.Generated) / seconds,
    p50 = P(.5), p95 = P(.95), p99 = P(.99), budgetPeak = highWater
};
File.WriteAllText(args[4], JsonSerializer.Serialize(new { summary, results }, json));
Console.WriteLine(JsonSerializer.Serialize(summary, json));
return ok.Length == 0 ? 2 : 0;

record Input(string Id, string Group, string Source, string Target, string Text);
record Output(string Text, int SourceTokens, int InputTokens, int Generated, bool Limit, IReadOnlyList<int>? Ids);
record Measurement(string Id, string Group, string Source, string Target, int Chars, double QueueMs, double Ms, string Status, Output? Output);

sealed class Engine : IDisposable
{
    private readonly Stack<IDisposable> _owned = new();
    private readonly Func<Input, Output>[] _calls;
    private readonly ModelLoader? _loader;
    private readonly List<MemoryBudget> _budgets = new();
    public long? HighWater => _budgets.Count == 0 ? _loader?.Budget.HighWaterBytes : _budgets.Sum(b => b.HighWaterBytes);
    public long? Reserved => _budgets.Count == 0 ? _loader?.Budget.ReservedBytes : _budgets.Sum(b => b.ReservedBytes);
    public int[] PermitPeaks => _loader is null
        ? _budgets.Select(b => b.CpuScheduler.HighWaterCompute).ToArray()
        : [_loader.Budget.CpuScheduler.HighWaterCompute];
    public string AdapterName { get; } = "Adapter";
    public string AssemblyPath { get; }

    public Engine(string family, string path, int workers, int cores, int beam, string layout)
    {
        _calls = new Func<Input, Output>[workers];
        if (family == "qingyi")
        {
            if (layout is not ("default" or "shared" or "replicas")) throw new ArgumentException(layout);
            int replicas = layout == "replicas" ? workers : 1;
            if (cores % replicas != 0) throw new ArgumentException("Each replica needs an equal CPU budget.");
            var models = new QingYiTranslator[replicas];
            try
            {
                for (int i = 0; i < replicas && layout != "default"; i++)
                {
                    int slots = layout == "shared" ? workers : 1;
                    var budget = new MemoryBudget((208L + (slots - 1) * 28L) << 20, slots, cores / replicas);
                    _budgets.Add(budget);
                    _owned.Push(budget.CpuScheduler);
                }
                if (layout == "default") models[0] = QingYiTranslationRuntime.Load(path);
                else Parallel.For(0, replicas, i => models[i] = QingYiTranslationRuntime.LoadWithBudget(path, _budgets[i]));
            }
            catch
            {
                foreach (var replica in models) replica?.Dispose();
                Dispose();
                throw;
            }
            foreach (var replica in models) _owned.Push(replica);
            AssemblyPath = models[0].GetType().Assembly.Location;
            for (int i = 0; i < workers; i++)
            {
                var translator = models[i % replicas];
                _calls[i] = item =>
                {
                    var r = translator.Run(item.Text, item.Source, item.Target, new() { BeamSize = beam });
                    return new(r.Text, r.SourceTokenCount, r.SourceTokenCount, r.GeneratedTokenCount, r.ReachedTokenLimit, null);
                };
            }
            return;
        }
        ModelAdapter adapter = family switch
        {
#if BATCHED_MARIAN
            "marian" when path.EndsWith("-f32.gguf", StringComparison.OrdinalIgnoreCase) => MarianTranslationRuntime.BatchedAdapter,
#endif
#if PACKED_MARIAN
            "marian" when path.EndsWith("-f16.gguf", StringComparison.OrdinalIgnoreCase) => MarianTranslationRuntime.PackedAdapter,
#endif
            "marian" => MarianTranslationRuntime.Adapter,
#if BATCHED_M2M
            "small100" or "m2m100" => M2M100TranslationRuntime.BatchedAdapter,
#elif PACKED_M2M
            "small100" or "m2m100" => M2M100TranslationRuntime.PackedAdapter,
#else
            "small100" or "m2m100" => M2M100TranslationRuntime.Adapter,
#endif
            "plamo" => PlamoTranslationRuntime.Adapter,
            "hunyuan" => HunyuanTranslationRuntime.Adapter,
            "index" => IndexTranslateRuntime.Adapter,
            _ => throw new ArgumentException(family)
        };
#if BATCHED_M2M
        if (adapter == M2M100TranslationRuntime.BatchedAdapter) AdapterName = nameof(M2M100TranslationRuntime.BatchedAdapter);
#elif PACKED_M2M
        if (adapter == M2M100TranslationRuntime.PackedAdapter) AdapterName = nameof(M2M100TranslationRuntime.PackedAdapter);
#endif
#if BATCHED_MARIAN
        if (adapter == MarianTranslationRuntime.BatchedAdapter) AdapterName = nameof(MarianTranslationRuntime.BatchedAdapter);
#endif
#if PACKED_MARIAN
        if (adapter == MarianTranslationRuntime.PackedAdapter) AdapterName = nameof(MarianTranslationRuntime.PackedAdapter);
#endif
        AssemblyPath = adapter.GetType().Assembly.Location;
        _loader = new(new() { MaxControlledBytes = 8L << 30, MaxCpuConcurrency = cores }, adapters: new(adapter));
        _owned.Push(_loader.CpuScheduler);
        var model = _loader.Load(path);
        _owned.Push(model);
        int threads = Math.Max(1, cores / workers);
        if (layout == "pool")
        {
            try
            {
                if (family is not ("marian" or "small100" or "m2m100"))
                    throw new ArgumentException("This pool measures Marian and M2M100 translation sessions.");
                CreatePool(model, family, workers, cores, threads);
                return;
            }
            catch
            {
                Dispose();
                throw;
            }
        }
        for (int i = 0; i < workers; i++)
        {
            IDisposable session = family switch
            {
#if PACKED_MARIAN || BATCHED_MARIAN
                "marian" => model.CreateMarianTranslationSession(new() { MaxProjectionThreads = threads }),
#else
                "marian" => model.CreateMarianTranslationSession(),
#endif
                "small100" or "m2m100" => model.CreateM2M100TranslationSession(new() { MaxProjectionThreads = threads }),
                "plamo" => model.CreatePlamoTranslationSession(new() { MaxProjectionThreads = threads }),
                "hunyuan" => model.CreateHunyuanTranslationSession(new() { MaxProjectionThreads = threads }),
                "index" => model.CreateIndexTranslateTranslationSession(new() { MaxProjectionThreads = threads }),
                _ => throw new ArgumentException(family)
            };
            _owned.Push(session);
            _calls[i] = item => Run(session, item);
        }
    }

    private sealed class AsyncLease(IAsyncDisposable lease) : IDisposable
    {
        public void Dispose() => lease.DisposeAsync().AsTask().GetAwaiter().GetResult();
    }

    private void CreatePool(LoadedModel model, string family, int workers, int cores, int threads)
    {
        var runtime = model.CreateInferenceRuntime(new()
        {
            WorkerCount = Math.Min(cores, workers), MaxSessions = workers, MaxQueuedTasks = workers,
            MaxOperationStateBytes = 96L << 20, UseDedicatedWorkers = true
        });
        _owned.Push(new AsyncLease(runtime));
        for (int i = 0; i < workers; i++)
        {
            if (family == "marian")
            {
                var session = runtime.CreateMarianTranslationSession(model, new() { MaxProjectionThreads = threads });
                _owned.Push(new AsyncLease(session));
                _calls[i] = item =>
                {
                    if (item.Source != "en" || item.Target != "zh") throw new ArgumentException("Marian en-zh only");
                    var r = session.Submit(item.Text).Completion.GetAwaiter().GetResult();
                    var m = r.Output ?? throw new InvalidOperationException($"{r.Status}: {r.Error}");
                    return new(m.Text, m.SourceTokenCount, m.InputTokenCount, m.GeneratedTokenCount, m.ReachedTokenLimit, m.GeneratedTokenIds);
                };
            }
            else
            {
                var session = runtime.CreateM2M100TranslationSession(model, new() { MaxProjectionThreads = threads });
                _owned.Push(new AsyncLease(session));
                _calls[i] = item =>
                {
                    var r = session.Submit(new(item.Text, item.Source, item.Target)).Completion.GetAwaiter().GetResult();
                    var t = r.Output ?? throw new InvalidOperationException($"{r.Status}: {r.Error}");
                    return new(t.Text, t.SourceTokenCount, t.SourceTokenCount, t.GeneratedTokenCount, t.ReachedTokenLimit, t.GeneratedTokenIds);
                };
            }
        }
    }

    private static string PlamoLanguage(string code) => code == "zh" ? "zh-hans" : code;
    private static Output Run(IDisposable session, Input item)
    {
        switch (session)
        {
            case MarianTranslationSession marian:
                if (item.Source != "en" || item.Target != "zh") throw new ArgumentException("Marian en-zh only");
                var m = marian.Run(item.Text);
                return new(m.Text, m.SourceTokenCount, m.InputTokenCount, m.GeneratedTokenCount, m.ReachedTokenLimit, m.GeneratedTokenIds);
            case M2M100TranslationSession multi:
                var t = multi.Run(new(item.Text, item.Source, item.Target));
                return new(t.Text, t.SourceTokenCount, t.SourceTokenCount, t.GeneratedTokenCount, t.ReachedTokenLimit, t.GeneratedTokenIds);
            case PlamoTranslationSession plamo:
                var p = plamo.Run(new(item.Text, PlamoLanguage(item.Source), PlamoLanguage(item.Target)));
                return new(p.Text, p.SourceTokenCount, p.InputTokenCount, p.GeneratedTokenCount, p.ReachedTokenLimit, p.GeneratedTokenIds);
            case HunyuanTranslationSession hunyuan:
                var h = hunyuan.Run(new(item.Text, item.Source, item.Target));
                return new(h.Text, h.SourceTokenCount, h.InputTokenCount, h.GeneratedTokenCount, h.ReachedTokenLimit, h.GeneratedTokenIds);
            case IndexTranslateTranslationSession index:
                var x = index.Run(new(item.Text, item.Source, item.Target));
                return new(x.Text, x.SourceTokenCount, x.InputTokenCount, x.GeneratedTokenCount, x.ReachedTokenLimit, x.GeneratedTokenIds);
            default: throw new InvalidOperationException();
        }
    }
    public Output Translate(int lane, Input item) => _calls[lane](item);
    public void Dispose()
    {
        while (_owned.TryPop(out var resource)) resource.Dispose();
    }
}
