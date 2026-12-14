using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Formats.Gguf;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV3;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV5;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;

internal static partial class MultiModelValidation
{
    internal static void Check(bool value, string message) { if (!value) throw new InvalidDataException(message); }
    internal static string Hash(string path) { using var stream = File.OpenRead(path); return Convert.ToHexStringLower(SHA256.HashData(stream)); }
    internal static void Reject(Action action, EngineError expected)
    { try { action(); } catch (EngineException e) when (e.Code == expected) { return; } throw new InvalidDataException($"Expected {expected}."); }
    private static readonly CpuKernelOptions Policy = new()
    {
        AllowFp32Accumulation = Environment.GetEnvironmentVariable("MAOMI_FP32") == "1",
        Fma = Environment.GetEnvironmentVariable("MAOMI_DISABLE_FMA") == "1" ? FmaMode.Disabled : FmaMode.Auto
    };

    internal static ModelLoader Loader(int cpu = 2) => new(new() { CpuKernels = Policy,
            MaxControlledBytes = 512L * 1024 * 1024, MaxCpuConcurrency = cpu },
        adapters: new ModelAdapterRegistry(PpOcrV3Runtime.Adapter, PpOcrV5Runtime.Adapter, PpOcrV6Runtime.Adapter, PpOcrV4Runtime.Adapter));
    internal static async Task<int> Run(string[] args)
    {
        var options = new Dictionary<string, string>(StringComparer.Ordinal);
        for (int i = 0; i < args.Length; i += 2)
        {
            if (i + 1 >= args.Length || args[i] is not ("--assets" or "--report" or "--iterations" or "--only" or "--scope") || !options.TryAdd(args[i], args[i + 1]))
                throw new ArgumentException("--assets directory --report file [--iterations 3] [--only profile] [--scope full|smoke]");
        }
        string assets = Path.GetFullPath(options["--assets"]), reportPath = Path.GetFullPath(options["--report"]);
        int iterations = options.TryGetValue("--iterations", out string? number) ? int.Parse(number) : 3;
        Check(iterations is >= 1 and <= 100, "Iteration bound.");
        bool full = options.GetValueOrDefault("--scope", "full") switch { "full" => true, "smoke" => false, _ => throw new ArgumentException("Invalid scope.") };
        var kernels = CpuKernelDispatch.Prepare(Policy);
        string arithmetic = $"{kernels.Mode} FMA={kernels.UsesFma} FP32={kernels.UsesFp32Fma}";
        Console.WriteLine($"CPU kernel policy {arithmetic}");
        Check(Policy.Fma != FmaMode.Disabled || !kernels.UsesFp32Fma && !kernels.UsesFma, "Disabled FMA selected.");
        List<ModelMeasurement> measurements = [];
        foreach (string pinPath in ModelPins(assets))
        {
            using var pinDoc = JsonDocument.Parse(File.ReadAllBytes(pinPath)); var pin = pinDoc.RootElement;
            string profile = pin.GetProperty("profile").GetString()!;
            if (options.TryGetValue("--only", out string? only) && profile != only) continue;
            PaddleCtcModule module = pin.GetProperty("architecture").GetString() switch
            { "maomippocrv3" => PpOcrV3Runtime.Module, "maomippocrv5" => PpOcrV5Runtime.Module, "maomippocrv6" => PpOcrV6Runtime.Module, _ => throw new InvalidDataException("Unknown model family.") };
            measurements.Add(await ValidateModel(module, pin, iterations, full, Path.GetDirectoryName(reportPath)!));
        }
        Check(measurements.Count > 0, "No selected models.");
        if (full && !options.ContainsKey("--only")) await CrossFamily(assets);
        var report = new ValidationReport("PASS", DateTimeOffset.UtcNow.ToString("O"), RuntimeInformation.FrameworkDescription,
            RuntimeFeature.IsDynamicCodeSupported, arithmetic,
            "Shared developer CPU load; observations do not establish isolated capacity or stable speedup.", measurements.ToArray());
        Directory.CreateDirectory(Path.GetDirectoryName(reportPath)!);
        File.WriteAllText(reportPath, JsonSerializer.Serialize(report, ReportJson.Default.ValidationReport));
        Console.WriteLine($"PASS models={measurements.Count} cases={measurements.Sum(m => m.Cases.Length)} DynamicCode={RuntimeFeature.IsDynamicCodeSupported} final_resources=0");
        return 0;
    }
    internal static IEnumerable<string> ModelPins(string assets) => Directory.EnumerateDirectories(assets)
        .Select(directory => Path.Combine(directory, "pins.json")).Where(File.Exists).Order(StringComparer.Ordinal);

    private static async Task<ModelMeasurement> ValidateModel(PaddleCtcModule module, JsonElement pin, int iterations, bool full, string outputRoot)
    {
        string path = pin.GetProperty("modelPath").GetString()!, profile = pin.GetProperty("profile").GetString()!;
        Check(new FileInfo(path).Length == pin.GetProperty("modelBytes").GetInt64() && Hash(path) == pin.GetProperty("modelSha256").GetString(), "Model bytes/SHA.");
        using var oracle = JsonDocument.Parse(File.ReadAllBytes(pin.GetProperty("oraclePath").GetString()!));
        var cases = oracle.RootElement.GetProperty("cases").EnumerateArray().ToArray(); Check(cases.Length == 12, "Original twelve cases required.");
        var loader = Loader(); List<CaseMeasurement> results = []; double loadMs, firstMs = 0; long resident, idle, warmBytes;
        double[] warm = new double[iterations];
        try
        {
            using (var model = TimedLoad(loader, path, out loadMs))
            {
                resident = loader.Budget.ReservedBytes;
                if (full) NegativeModel(loader, path, profile, outputRoot, resident);
                var raw = loader.Inspect(Path.Combine(Path.GetDirectoryName(path)!, "original.onnx"));
                Check(raw.Capability.Compute != SupportStatus.Supported && loader.Budget.ReservedBytes == resident, "Original ONNX falsely admitted/leaked.");
                await using (var runtime = new InferenceRuntime(loader.Budget, new() { WorkerCount = 2, MaxSessions = 4, MaxQueuedTasks = 4, MaxTerminalRecords = 2 }))
                {
                    var trace = new OracleObserver(); var session = module.CreateSession(runtime, model, observer: trace);
                    var fast = module.CreateSession(runtime, model);
                    using var borrowed = module.CreateRecognitionSession(model);
                    int fastBytes = module.CreateProgram(model).WorkspaceBytes;
                    int traceBytes = module.CreateProgram(model, trace).WorkspaceBytes;
                    if (profile is "maomi.ppocrv5.mobile.rec.f32.v1" or "maomi.ppocrv6.tiny.rec.bench.f32.v1")
                    {
                        bool v5 = profile.StartsWith("maomi.ppocrv5", StringComparison.Ordinal);
                        int expectedTrace = v5 ? 5948512 : 2294400;
                        if (loader.Kernels.UsesFp32Fma) expectedTrace += v5 ? 983040 : 368640;
                        Check(traceBytes == expectedTrace && fastBytes == (v5 ? 2995200 : 1336320), "Layout or trace budget drift.");
                    }
                    if (profile.StartsWith("maomi.ppocrv3.", StringComparison.Ordinal))
                        Check(fastBytes == 3486720 && traceBytes == (loader.Kernels.UsesFp32Fma ? 4469760 : 3486720),
                            "V3 channels-last plan or trace budget drift.");
                    Check(fastBytes <= traceBytes, "Fused workspace exceeded trace capacity.");
                    Console.WriteLine($"Workspace {profile} optimized={fastBytes} traced={traceBytes}");
                    idle = loader.Budget.ReservedBytes;
                    foreach (var item in full ? cases : cases.Take(1))
                    {
                        trace.Set(item);
                        var snapshot = Snapshot(module, item, poisonSource: true);
                        long start = Stopwatch.GetTimestamp();
                        var task = session.Submit(snapshot, new() { RequestId = item.GetProperty("key").GetString() });
                        var completed = await task.Completion;
                        double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                        Check(completed.Status == InferenceTaskStatus.Completed && completed.Output is not null, $"Task failed {profile}: {completed.Error}");
                        Check(task.Snapshot.SessionId == session.SessionId && task.Snapshot.ModelInstanceId == model.InstanceId && session.Snapshot.CachedTokenCount == 0, "Task identity/KV.");
                        var output = completed.Output!; var expected = item.GetProperty("decoded");
                        Check(trace.Nodes == pin.GetProperty("nodeCount").GetInt32() && trace.InputMaxAbs <= 1e-6 && trace.OutputMaxAbs <= 1e-4,
                            $"Complete input/probability gate failed for {profile}, nodes={trace.Nodes}, input={trace.InputMaxAbs}, probabilities={trace.OutputMaxAbs}.");
                        Check(output.Text == expected.GetProperty("text").GetString() && output.CharacterIds.SequenceEqual(expected.GetProperty("character_ids").EnumerateArray().Select(v => v.GetInt32())), "CTC IDs/text parity.");
                        var selected = expected.GetProperty("selected_probabilities").EnumerateArray().Select(v => v.GetSingle()).ToArray();
                        Check(output.Probabilities.Count == selected.Length && Math.Abs(output.MeanConfidence - expected.GetProperty("confidence").GetSingle()) <= 1e-4, "CTC confidence/count.");
                        for (int i = 0; i < selected.Length; i++) Check(Math.Abs(output.Probabilities[i] - selected[i]) <= 1e-4, "Selected CTC probabilities.");
                        var optimized = await fast.Submit(snapshot).Completion;
                        var borrowedOutput = new WarmInput(module, item).Borrow(borrowed);
                        Check(borrowedOutput.Text == output.Text && borrowedOutput.CharacterIds.SequenceEqual(output.CharacterIds) &&
                            borrowedOutput.Probabilities.SequenceEqual(output.Probabilities) && borrowedOutput.MeanConfidence == output.MeanConfidence,
                            "Borrowed recognition disagrees with the traced path.");
                        Check(optimized.Status == InferenceTaskStatus.Completed && optimized.Output is { } actual &&
                            actual.Text == output.Text && actual.CharacterIds.SequenceEqual(output.CharacterIds) &&
                            actual.Probabilities.SequenceEqual(output.Probabilities) && actual.MeanConfidence == output.MeanConfidence,
                            $"Optimized CTC mismatch for {profile} / {item.GetProperty("key")}.");
                        string truth = item.GetProperty("truth").GetProperty("text").GetString()!;
                        results.Add(new(item.GetProperty("key").GetString()!, item.GetProperty("format").GetString()!, truth, output.Text,
                            Distance(truth, output.Text), truth.EnumerateRunes().Count(), trace.InputMaxAbs, trace.OutputMaxAbs, output.MeanConfidence));
                        if (firstMs == 0) firstMs = ms;
                        Console.WriteLine($"PASS {profile} {results[^1].Key}/{results[^1].Format} values={trace.ExpectedOutput!.Length} input_max_abs={trace.InputMaxAbs:R} output_max_abs={trace.OutputMaxAbs:R} text=[{output.Text}]");
                    }
                    // Untimed warmup. Measured requests include owned snapshot copy + admission + full recognition.
                    trace.Clear(); var warmInput = new WarmInput(module, cases[0]);
                    await fast.Submit(warmInput.Copy()).Completion;
                    long before = GC.GetTotalAllocatedBytes(true);
                    for (int i = 0; i < iterations; i++)
                    {
                        long t = Stopwatch.GetTimestamp();
                        var completed = await fast.Submit(warmInput.Copy()).Completion;
                        Check(completed.Status == InferenceTaskStatus.Completed, "Warm request failed.");
                        warm[i] = Stopwatch.GetElapsedTime(t).TotalMilliseconds;
                    }
                    warmBytes = GC.GetTotalAllocatedBytes(true) - before;
                    runtime.TrimIdleResources();
                    Check(loader.Budget.ReservedBytes == idle && runtime.RetainedInputBytes == 0 && loader.CpuScheduler.ActiveCompute == 0, "Idle task resources leaked.");
                    if (full)
                    {
                        await warmInput.CheckQueuedBorrow(loader, borrowed);
                        await Lifecycle(module, loader, model, runtime, cases, trace, session);
                    }
                }
                Check(loader.Budget.ReservedBytes == resident && loader.Budget.ActiveSessions == 0, "Runtime/session resources leaked.");
            }
            Check(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0 && loader.CpuScheduler.ActiveCompute == 0, "Final model/CPU ledger.");
            return new(profile, path, Hash(path), loader.Kernels.Mode.ToString(), loadMs, firstMs, warm, warmBytes,
                resident, idle, loader.Budget.HighWaterBytes, 0, 0, 0, results.ToArray());
        }
        finally { loader.CpuScheduler.Dispose(); }
    }
    private static LoadedModel TimedLoad(ModelLoader loader, string path, out double ms)
    { long t = Stopwatch.GetTimestamp(); var model = loader.Load(path); ms = Stopwatch.GetElapsedTime(t).TotalMilliseconds; return model; }
    private static void NegativeModel(ModelLoader loader, string source, string profile, string outputRoot, long resident)
    {
        using var stream = File.OpenRead(source); var document = GgufReader.Read(stream);
        byte[] content = File.ReadAllBytes(source); string directory = Path.Combine(outputRoot, "negative"); Directory.CreateDirectory(directory);
        string path = Path.Combine(directory, profile + ".gguf");
        int dataOffset = checked((int)(document.DataOffset + document.Tensors[0].RelativeOffset));
        content[dataOffset] ^= 1; File.WriteAllBytes(path, content);
        Reject(() => { using var unexpected = loader.Load(path); }, EngineError.InvalidModelSchema);
        Check(loader.Budget.ReservedBytes == resident && loader.Budget.ActiveSessions == 0, "Weight mutation reached mapping/admission.");
        content[dataOffset] ^= 1;
        string plan = (string)document.Metadata["maomi.execution_plan"].Value; byte[] planBytes = Encoding.UTF8.GetBytes(plan);
        int at = content.AsSpan().IndexOf(planBytes); Check(at >= 0, "Embedded frozen plan not found.");
        content[at] ^= 1; File.WriteAllBytes(path, content);
        Reject(() => { using var unexpected = loader.Load(path); }, EngineError.InvalidModelSchema);
        Check(loader.Budget.ReservedBytes == resident && loader.Budget.ActiveSessions == 0, "Plan mutation leaked admission.");
        Console.WriteLine($"PASS negative {profile} weight_and_plan_sha_rejected_before_mapping resources_unchanged");
    }
    internal static PaddleCtcImageSnapshot Snapshot(PaddleCtcModule module, JsonElement item, bool poisonSource = false)
    {
        string rawPath = item.GetProperty("rawPath").GetString()!;
        Check(Hash(rawPath) == item.GetProperty("rawSha256").GetString(), "Original pixel SHA.");
        byte[] raw = File.ReadAllBytes(rawPath), backing = poisonSource ? new byte[raw.Length + 65536] : raw;
        if (poisonSource) raw.CopyTo(backing, 0);
        int width = item.GetProperty("width").GetInt32(), height = item.GetProperty("height").GetInt32(), stride = item.GetProperty("stride").GetInt32();
        var format = item.GetProperty("format").GetString() == "Gray8" ? ImagePixelFormat.Gray8 : ImagePixelFormat.Rgb24;
        var view = new ImageView(backing, width, height, stride, format);
        var snapshot = module.CopyImage(in view);
        Check(snapshot.PixelBytes == width * height * (int)format, "Snapshot copied padding/tail.");
        if (poisonSource) backing.AsSpan().Clear();
        return snapshot;
    }
    private sealed class WarmInput
    {
        private readonly PaddleCtcModule _module;
        private readonly byte[] _pixels;
        private readonly int _width, _height, _stride;
        private readonly ImagePixelFormat _format;
        internal WarmInput(PaddleCtcModule module, JsonElement entry)
        {
            _module = module; string path = entry.GetProperty("rawPath").GetString()!;
            Check(Hash(path) == entry.GetProperty("rawSha256").GetString(), "Warm fixture SHA."); _pixels = File.ReadAllBytes(path);
            _width = entry.GetProperty("width").GetInt32(); _height = entry.GetProperty("height").GetInt32(); _stride = entry.GetProperty("stride").GetInt32();
            _format = entry.GetProperty("format").GetString() == "Gray8" ? ImagePixelFormat.Gray8 : ImagePixelFormat.Rgb24;
        }
        internal PaddleCtcImageSnapshot Copy()
        { var image = new ImageView(_pixels, _width, _height, _stride, _format); return _module.CopyImage(in image); }
        internal async Task CheckQueuedBorrow(ModelLoader loader, IOcrRecognitionSession session)
        {
            var cpu = loader.CpuScheduler;
            using var held = new CountdownEvent(cpu.MaxConcurrency);
            using var release = new ManualResetEventSlim();
            using var stop = new CancellationTokenSource();
            var holders = Enumerable.Range(0, cpu.MaxConcurrency).Select(_ =>
                Task.Factory.StartNew(() => cpu.Execute(token =>
                {
                    held.Signal();
                    release.Wait(token);
                }), CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default)).ToArray();
            try
            {
                Check(held.Wait(TimeSpan.FromSeconds(10)), "Failed to occupy CPU permits.");
                var queued = Task.Factory.StartNew(() => RunBorrowed(session, stop.Token),
                    CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
                try
                {
                    Check(SpinWait.SpinUntil(() => cpu.QueuedOperations == 1, TimeSpan.FromSeconds(10)), "Borrow did not queue.");
                    Reject(() => RunBorrowed(session, new CancellationToken(true)), EngineError.SessionBusy);
                }
                finally
                {
                    stop.Cancel();
                    try { await queued.WaitAsync(TimeSpan.FromSeconds(10)); throw new InvalidOperationException("Queued borrow ran."); }
                    catch (OperationCanceledException e) when (e.CancellationToken == stop.Token) { }
                }
                Check(cpu.QueuedOperations == 0, "Cancelled borrow retained its ticket.");
            }
            finally
            {
                release.Set();
                await Task.WhenAll(holders);
            }
            RunBorrowed(session, default);
            Check(cpu.ActiveCompute == 0, "Borrowed retry leaked a permit.");
        }
        private OcrRecResult RunBorrowed(IOcrRecognitionSession session, CancellationToken ct)
        {
            var view = new ImageView(_pixels, _width, _height, _stride, _format);
            return session.Run(in view, ct);
        }
        internal OcrRecResult Borrow(IOcrRecognitionSession session)
        {
            var image = new ImageView(_pixels, _width, _height, _stride, _format);
            try { session.Run(in image, new(true)); throw new InvalidOperationException("Cancelled image was accepted."); }
            catch (OperationCanceledException) { }
            return session.Run(in image);
        }
    }
    internal static float[] Floats(JsonElement descriptor)
    {
        string path = descriptor.GetProperty("path").GetString()!;
        Check(Hash(path) == descriptor.GetProperty("sha256").GetString(), "Independent tensor SHA.");
        byte[] bytes = File.ReadAllBytes(path); Check(bytes.Length == descriptor.GetProperty("bytes").GetInt32() && bytes.Length % 4 == 0, "Tensor extent.");
        return MemoryMarshal.Cast<byte, float>(bytes).ToArray();
    }
    private static int Distance(string a, string b)
    {
        var x = a.EnumerateRunes().ToArray(); var y = b.EnumerateRunes().ToArray(); int[] row = Enumerable.Range(0, y.Length + 1).ToArray();
        for (int i = 1; i <= x.Length; i++) { int previous = row[0]; row[0] = i; for (int j = 1; j <= y.Length; j++) { int old = row[j]; row[j] = Math.Min(Math.Min(row[j] + 1, row[j - 1] + 1), previous + (x[i - 1] == y[j - 1] ? 0 : 1)); previous = old; } }
        return row[^1];
    }
    internal sealed class OracleObserver : PaddleCtcObserver
    {
        internal float[]? ExpectedInput, ExpectedOutput;
        internal double InputMaxAbs, OutputMaxAbs; internal int Nodes;
        internal Action<int>? RowAction, NodeAction; internal Action? AfterAction, PublishAction;
        internal void Set(JsonElement entry) { ExpectedInput = Floats(entry.GetProperty("input")); ExpectedOutput = Floats(entry.GetProperty("probabilities")); Nodes = 0; }
        internal void Clear() { ExpectedInput = null; ExpectedOutput = null; RowAction = null; NodeAction = null; AfterAction = null; PublishAction = null; Nodes = 0; }
        public override void Input(ReadOnlySpan<float> values) => InputMaxAbs = Error(values, ExpectedInput);
        public override void Probabilities(ReadOnlySpan<float> values) => OutputMaxAbs = Error(values, ExpectedOutput);
        public override void Node(string name, ReadOnlySpan<float> values) { Nodes++; NodeAction?.Invoke(Nodes); }
        public override void Row(int row) => RowAction?.Invoke(row);
        public override void AfterPreprocess() => AfterAction?.Invoke();
        public override void BeforePublish() => PublishAction?.Invoke();
        private static double Error(ReadOnlySpan<float> actual, float[]? expected)
        {
            if (expected is null) return 0;
            Check(actual.Length == expected.Length, "Tensor shape mismatch."); double max = 0;
            for (int i = 0; i < actual.Length; i++) { Check(float.IsFinite(actual[i]), "Nonfinite native tensor."); max = Math.Max(max, Math.Abs(actual[i] - (double)expected[i])); }
            return max;
        }
    }
}

internal sealed record CaseMeasurement(string Key, string Format, string Truth, string Text, int Edits, int TruthCharacters, double InputMaxAbs, double ProbabilityMaxAbs, float MeanConfidence);
internal sealed record ModelMeasurement(string Profile, string Model, string ModelSha256, string PreparedDispatch, double LoadMs, double FirstMs, double[] WarmMs,
    long WarmManagedBytes, long ResidentBytes, long IdleRuntimeAndSessionBytes, long ControlledHighWaterBytes, long ReservedAfterDispose, int SessionsAfterDispose, int CpuAfterDispose, CaseMeasurement[] Cases);
internal sealed record ValidationReport(string Status, string Timestamp, string Framework, bool DynamicCode, string ActualOcrArithmetic, string PerformanceScope, ModelMeasurement[] Models);
[JsonSourceGenerationOptions(WriteIndented = true, PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase)]
[JsonSerializable(typeof(ValidationReport))]
internal partial class ReportJson : JsonSerializerContext;
