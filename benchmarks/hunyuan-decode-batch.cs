#:property PublishAot=false
#:property IsAotCompatible=false
#:property PublishTrimmed=false
#:property EnableTrimAnalyzer=false
#:project ../src/Maomi.LLM.Runtime.Translation.Hunyuan/Maomi.LLM.Runtime.Translation.Hunyuan.csproj
#:project ../src/Maomi.LLM.Runtime.Translation.Plamo/Maomi.LLM.Runtime.Translation.Plamo.csproj
#:project ../src/Maomi.LLM.Runtime.Translation.IndexTranslate/Maomi.LLM.Runtime.Translation.IndexTranslate.csproj
using System.Diagnostics;
using System.Globalization;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
#if INDEX_TRANSLATE
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;
using TranslationRequest = Maomi.LLM.Runtime.Models.Translation.IndexTranslate.IndexTranslateTranslationRequest;
using TranslationResult = Maomi.LLM.Runtime.Models.Translation.IndexTranslate.IndexTranslateTranslationResult;
using Family = Maomi.LLM.Runtime.Models.Translation.IndexTranslate.IndexTranslateRuntime;
#elif PLAMO
using Maomi.LLM.Runtime.Models.Translation.Plamo;
using TranslationRequest = Maomi.LLM.Runtime.Models.Translation.Plamo.PlamoTranslationRequest;
using TranslationResult = Maomi.LLM.Runtime.Models.Translation.Plamo.PlamoTranslationResult;
using Family = Maomi.LLM.Runtime.Models.Translation.Plamo.PlamoTranslationRuntime;
#else
using Maomi.LLM.Runtime.Models.Translation.Hunyuan;
using TranslationRequest = Maomi.LLM.Runtime.Models.Translation.Hunyuan.HunyuanTranslationRequest;
using TranslationResult = Maomi.LLM.Runtime.Models.Translation.Hunyuan.HunyuanTranslationResult;
using Family = Maomi.LLM.Runtime.Models.Translation.Hunyuan.HunyuanTranslationRuntime;
#endif

if (args.Length != 3 && args is not [_, _, _, "batch"])
    throw new ArgumentException("Expected export-dir permits rounds [batch].");
CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
int permits = int.Parse(args[1]), rounds = int.Parse(args[2]);
ArgumentOutOfRangeException.ThrowIfLessThan(rounds, 1);
if (OperatingSystem.IsWindows() && Environment.GetEnvironmentVariable("TRANSLATION_CPU_MASK") is string mask)
    Process.GetCurrentProcess().ProcessorAffinity = nint.Parse(mask);

var loader = new ModelLoader(new() { MaxCpuConcurrency = permits, MaxControlledBytes = 6L << 30 },
    adapters: new ModelAdapterRegistry(Family.Adapter));
using var cpu = loader.CpuScheduler;
using (var model = loader.Load(Path.Combine(args[0], "model.safetensors")))
{
    await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 3, MaxSessions = 4, MaxOperationStateBytes = 105L << 20, StreamBufferCapacity = 192 });
#if INDEX_TRANSLATE
    var sessions = Enumerable.Range(0, 3).Select(_ => runtime.CreateIndexTranslateTranslationSession(model)).ToArray();
    await using var batch = runtime.CreateIndexTranslateTranslationBatchSession(model);
#elif PLAMO
    var sessions = Enumerable.Range(0, 3).Select(_ => runtime.CreatePlamoTranslationSession(model)).ToArray();
    await using var batch = runtime.CreatePlamoTranslationBatchSession(model);
#else
    var sessions = Enumerable.Range(0, 3).Select(_ => runtime.CreateHunyuanTranslationSession(model)).ToArray();
    await using var batch = runtime.CreateHunyuanTranslationBatchSession(model);
#endif
    TranslationRequest[] requests = [
        new("The morning train was delayed by heavy snow. Passengers can exchange their tickets at the station."),
        new("The city library will reopen next month after repairs to the roof and the main reading room."),
        new("Please take the next bus to the airport. Your ticket is valid until midnight tonight.")];
    Console.WriteLine("permits,size,round,mode,group_ms,first_ms,all_first_ms,decode_span_ms,generated,peak");
    foreach (int size in new[] { 2, 3 })
    {
        var input = requests[..size];
        TranslationResult[]? reference = null;
        string[] modes = args.Length == 4 ? ["batch"] : ["serial", "concurrent", "batch"];
        for (int round = 0; round <= rounds; round++)
        for (int k = 0; k < modes.Length; k++)
        {
            string mode = modes[(round + (round % 2 == 0 ? k : modes.Length - 1 - k)) % modes.Length];
            var first = new double[size];
            var result = new TranslationResult[size];
            var stream = input.Select(_ => new List<int>()).ToArray();
            var options = new InferenceSubmissionOptions { Streaming = true };
            long start = Stopwatch.GetTimestamp();
            double Now() => Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            void Record(int i, int id)
            {
                if (id == -1) return;
                if (stream[i].Count == 0) first[i] = Now();
                stream[i].Add(id);
            }
            async Task Run(int i)
            {
                var t = sessions[i].Submit(input[i], options);
                await foreach (var e in t.Events)
                    if (!e.IsTerminal) Record(i, int.Parse(e.Delta!));
                result[i] = Get(await t.Completion);
            }
            if (mode == "serial")
            {
                for (int i = 0; i < size; i++) await Run(i);
            }
            else if (mode == "concurrent") await Task.WhenAll(Enumerable.Range(0, size).Select(Run));
            else
            {
                var t = batch.Submit(input, options);
                await foreach (var e in t.Events)
                {
                    if (e.IsTerminal) continue;
                    var ids = e.Delta!.Split(',');
                    for (int i = 0; i < size; i++) Record(i, int.Parse(ids[i]));
                }
                result = Get(await t.Completion).ToArray();
            }
            double elapsed = Now();
            reference ??= result;
            for (int i = 0; i < size; i++)
            {
                var a = reference[i];
                var b = result[i];
                if (b.ForcedEos || a.Text != b.Text || !a.TokenIds.SequenceEqual(b.TokenIds) ||
                    !b.GeneratedTokenIds.SequenceEqual(stream[i]) || first[i] <= 0 || a.CacheCount != b.CacheCount)
                    throw new InvalidDataException($"Mismatch {mode} row {i}");
            }
            if (cpu.HighWaterCompute > permits) throw new InvalidDataException("CPU budget");
            if (round == 0 && k == 0)
                foreach (var r in result)
                {
                    Console.Error.WriteLine($"{size}: {r.InputTokenCount}/{r.GeneratedTokenCount} {r.Text}");
                    if (args.Length == 4)
                        Console.Error.WriteLine($"cache={r.CacheCount} ids={string.Join(' ', r.TokenIds)}");
                }
            if (round > 0)
            {
                // Only batch has a common decode start, after the last prompt has been processed.
                string decode = mode == "batch" ? (elapsed - first.Max()).ToString("F3") : "";
                Console.WriteLine($"{permits},{size},{round},{mode},{elapsed:F3},{first.Min():F3},{first.Max():F3},{decode},{result.Sum(r => r.GeneratedTokenCount)},{cpu.HighWaterCompute}");
            }
        }
    }
    foreach (var s in sessions) await s.DisposeAsync();
}
if (loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0 || cpu.ActiveCompute != 0)
    throw new InvalidOperationException("Unreleased model resources.");

static T Get<T>(InferenceResult<T> result) => result.Status == InferenceTaskStatus.Completed
    ? result.Output! : throw new InvalidOperationException(result.Error?.Message);
