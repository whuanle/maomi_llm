using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Kernels.Scalar;
using Maomi.LLM.Runtime.State;
using Maomi.LLM.Runtime.Models.Translation.Marian;

namespace Maomi.LLM.RealModel.Tests;

internal static class TranslationTests
{
    private static void Require(bool condition, string message) { if (!condition) throw new InvalidDataException(message); }
    internal static void Run(RealAssetContext context)
    {
        CheckMarianQ8(context);
        Require(Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(context.Asset("translation/tokenizer-golden.json")))) == "7ac71cf38d1693507b09b04179144708503d54173e38ec63353632b7ec864a86", "Frozen tokenizer golden hash.");
        Require(Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(context.Asset("translation-native/manifest.json")))) == "22ce4a0aae590c2622aa1818048b2fd0acc9bad1869c78c493cf5a235467bd21", "Frozen packed numeric manifest hash.");
        using var golden = JsonDocument.Parse(File.ReadAllText(context.Asset("translation/tokenizer-golden.json")));
        using var manifest = JsonDocument.Parse(File.ReadAllText(context.Asset("translation-native/manifest.json")));
        using var original = JsonDocument.Parse(File.ReadAllText(context.Asset("translation/reference-fixture.json")));
        foreach (string precision in new[] { "f32", "f16", "q8_0" })
        {
            string path = context.Model($"opus-mt-en-zh/gguf/maomi-marian-en-zh-{precision}.gguf");
            RealAssetContext.VerifyFile(path, precision == "f32" ? 314507360 : precision == "f16" ? 159865952 : 87377792, precision == "f32" ? "a699f3469067079dc1fe20f6431bd7853ef3a2feb9ecf9bcab5179f8a1be5e63" : precision == "f16" ? "a341c486ce21b26f81f62b5ec3223d00132ad08342e3119c6e6befb8ad335fbd" : "5abeccb151d6778d8cb632367d038fc7b8d345af469a573833185afaf637a2b2");
            foreach (CpuKernelMode mode in new[] { CpuKernelMode.Scalar, CpuKernelMode.Auto })
            {
                var loader = ModuleComposition.CreateLoader(new() { MaxControlledBytes = 512L * 1024 * 1024, CpuKernels = new() { Mode = mode, Fma = FmaMode.Disabled } });
                using (var model = loader.Load(path))
                {
                    using (var lease = model.AcquireSessionLease(MarianTranslationRuntime.Instance))
                    {
                        lease.WithConstants((constants, _) =>
                        {
                            int cases = 0;
                            foreach (var row in golden.RootElement.EnumerateArray())
                            {
                                string text = row.GetProperty("text").GetString()!;
                                Require(constants.Tokenizer.Normalize(text) == row.GetProperty("normalized").GetString(), $"Normalizer mismatch case {cases}");
                                Require(constants.Tokenizer.Pieces(text).SequenceEqual(row.GetProperty("pieces").EnumerateArray().Select(p => p.GetString()!)), $"Unigram piece strings mismatch case {cases}");
                                Require(constants.Tokenizer.Encode(text).SequenceEqual(row.GetProperty("model_ids").EnumerateArray().Select(v => v.GetInt32())), $"Tokenizer mismatch case {cases}"); cases++;
                            }
                            Require(cases == 66, "Expected 66 independent tokenizer goldens.");
                            Require(constants.Tokenizer.Encode(string.Join(' ', Enumerable.Repeat("hello", 510))).Length == 512, "Exact 512 source-token bound.");
                            Require(constants.Tokenizer.Encode(new string(' ', 65536)).SequenceEqual(new[] { 5, 0 }), "Exact source byte bound must allow whitespace that normalizes away.");
                            RequireThrows<EngineException>(() => constants.Tokenizer.Encode(new string(' ', 65537)));
                            RequireThrows<EngineException>(() => constants.Tokenizer.Encode(string.Join(' ', Enumerable.Repeat("hello", 512))));
                            RequireThrows<System.Text.EncoderFallbackException>(() => constants.Tokenizer.Encode("\ud800"));
                            RequireThrows<EngineException>(() => constants.Tokenizer.Normalize(new string('\ufdfa', 9000)));
                            string expanding = new string('\ufdfa', 6000);
                            int expandedBytes = System.Text.Encoding.UTF8.GetByteCount(constants.Tokenizer.Normalize(expanding));
                            string exactNormalized = expanding + new string('x', 262144 - expandedBytes);
                            Require(System.Text.Encoding.UTF8.GetByteCount(constants.Tokenizer.Normalize(exactNormalized)) == 262144, "Exact normalized UTF8 bound.");
                            RequireThrows<EngineException>(() => constants.Tokenizer.Normalize(exactNormalized + "x"));
                            foreach (string reference in new[] { "F32", "F16", "Q8_0" })
                            {
                                using var outputs = JsonDocument.Parse(File.ReadAllText(context.Asset($"translation/reference-{reference}.json")));
                                foreach (var row in outputs.RootElement.GetProperty("translations").EnumerateArray())
                                    Require(constants.Tokenizer.Decode(row.GetProperty("output_ids").EnumerateArray().Select(v => v.GetInt32()).ToArray()) == row.GetProperty("output").GetString(), "Independent detokenizer output mismatch.");
                            }
                            if (precision == "f32" && mode == CpuKernelMode.Scalar)
                            {
                                string rules = context.Asset("translation-native/normalizer-goldens.jsonl");
                                Require(Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(rules))) == "f1088457dacfb0ff0bbf968960f041d41f98a38ce28c77284228c1d13f08c8a3", "All-rules golden SHA mismatch.");
                                int count = 0;
                                foreach (string line in File.ReadLines(rules))
                                {
                                    using var row = JsonDocument.Parse(line);
                                    Require(constants.Tokenizer.Normalize(row.RootElement[0].GetString()!) == row.RootElement[1].GetString(), $"Normalizer rule {count} mismatch."); count++;
                                }
                                Require(count == 224679, "Incomplete normalization rule coverage.");
                                context.Output.WriteLine("PASS translation all 224679 independent SentencePiece normalization rules and 168 detokenizer outputs");
                            }
                        }, 0);
                    }
                    var trace = new Trace(context, precision, precision == "f32" ? original.RootElement : manifest.RootElement.GetProperty("precisions").GetProperty(precision));
                    using var session = MarianTranslationSession.Create(model, new(), trace);
                    var first = session.Run("Hello, world!");
                    Require(first.TokenIds.SequenceEqual(new[] { 65000, 8, 4402, 2072, 873, 13356, 0 }), "Hello greedy token sequence mismatch.");
                    Require(first.Text == "世间之旅", "Hello baseline text mismatch.");
                    Require(trace.Checked == 7, "Missing numeric checkpoints/full-prefix recomputation.");
                    using var cancelled = new CancellationTokenSource(); cancelled.Cancel();
                    RequireThrows<OperationCanceledException>(() => session.Run("Hello, world!", cancelled.Token));
                    // Mid-compute cancellation must not contaminate subsequent cache reuse.
                    using var running = new CancellationTokenSource(TimeSpan.FromMilliseconds(20));
                    RequireThrows<OperationCanceledException>(() => session.Run("Hello, world!", running.Token));
                    Require(session.Run("Hello, world!").TokenIds.SequenceEqual(first.TokenIds), "Cache reuse after cancellation changed output.");
                    RequireThrows<EngineException>(() => session.Run(new string('x', 65537)));
                    using (var limited = model.CreateMarianTranslationSession(new() { MaxNewTokens = 1 }))
                    { var result = limited.Run("Hello, world!"); Require(result.ReachedTokenLimit && result.TokenIds.SequenceEqual(new[] { 65000, 0 }), "Forced EOS contract."); }
                    if (precision == "f32" && mode == CpuKernelMode.Auto) { BusyAndDispose(model); InferenceLifecycle(model, loader); }
                    if (mode == CpuKernelMode.Auto)
                    {
                        const string alternate = "Good morning!";
                        using var retained = model.CreateMarianTranslationSession(new() { RetainedKvBlocks = 1 });
                        Require(retained.Run("Hello, world!").TokenIds.SequenceEqual(first.TokenIds), "Initial retained generation.");
                        using var fresh = model.CreateMarianTranslationSession();
                        Require(retained.Run(alternate).TokenIds.SequenceEqual(fresh.Run(alternate).TokenIds), "Different source after KV reset.");
                        RequireThrows<OperationCanceledException>(() => retained.Run(alternate, cancelled.Token));
                        Require(retained.Run("Hello, world!").TokenIds.SequenceEqual(first.TokenIds), "KV reset after cancellation.");
                    }
                    using (var survivor = model.CreateMarianTranslationSession())
                    {
                        model.Dispose(); RequireThrows<EngineException>(() => model.CreateMarianTranslationSession());
                        Require(survivor.Run("Hello, world!").Text == first.Text, "Admitted session must retain closed model.");
                    }
                }
                Require(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0, "Translation unload leaked budget/session.");
                loader.CpuScheduler.Dispose(); context.Output.WriteLine($"PASS translation {precision}/{mode}: 66 tokenizer goldens, 6 numeric tensors, cached sequence, cancellation/reuse/lifetime; max numeric error={Trace.MaximumError:G6}");
            }
        }
        foreach (string source in new[] { "opus-mt-en-zh/pytorch_model.bin", "nllb-200-distilled-600m/pytorch_model.bin", "hy-mt2-1.8b/model.safetensors" })
        {
            var loader = ModuleComposition.CreateLoader(new() { MaxControlledBytes = 512L * 1024 * 1024 });
            RequireThrows<EngineException>(() => loader.Load(context.Model(source)));
            Require(loader.Budget.ReservedBytes == 0, "Source rejection leaked reservation."); loader.CpuScheduler.Dispose();
            context.Output.WriteLine($"PASS translation source rejected without claiming inference support: {source}");
        }
        CheckPackedDecoder(context, manifest.RootElement.GetProperty("precisions").GetProperty("f16"));
        var full = CheckBatchedVocabulary(context, MarianTranslationRuntime.BatchedAdapter).GetAwaiter().GetResult();
        var filtered = CheckBatchedVocabulary(context, MarianTranslationRuntime.FilteredAdapter).GetAwaiter().GetResult();
        for (int i = 0; i < full.Length; i++)
            Require(full[i].Text == filtered[i].Text && full[i].TokenIds.SequenceEqual(filtered[i].TokenIds),
                $"Filtered Marian single-row translation {i} changed.");
        CorruptTokenizerBlobs(context);
        // The former failure budget now admits Q8 with the smaller scratch.
        var compact = ModuleComposition.CreateLoader(new() { MaxControlledBytes = 160L * 1024 * 1024 });
        using (compact.CpuScheduler)
        using (var model = compact.Load(context.Model("opus-mt-en-zh/gguf/maomi-marian-en-zh-q8_0.gguf")))
        using (var session = model.CreateMarianTranslationSession())
        {
            Require(new MarianTranslationProgram(model).WorkspaceBytes <= 1024 * 1024, "Marian scratch regression.");
            Require(session.Run("Hello, world!").Text == "世间之旅", "Compact Q8 budget changed the result.");
        }
        Require(compact.Budget.ReservedBytes == 0 && compact.Budget.ActiveSessions == 0, "Compact Q8 unload leak.");
        var boundedLoader = ModuleComposition.CreateLoader(new() { MaxControlledBytes = 144L * 1024 * 1024 });
        using (var boundedModel = boundedLoader.Load(context.Model("opus-mt-en-zh/gguf/maomi-marian-en-zh-q8_0.gguf")))
        {
            long reserved = boundedLoader.Budget.ReservedBytes;
            using var boundedSession = boundedModel.CreateMarianTranslationSession();
            long idle = boundedLoader.Budget.ReservedBytes;
            try { boundedSession.Run("Hello, world!"); throw new InvalidDataException("Unbudgeted task admitted."); }
            catch (EngineException error) { Require(error.Code == EngineError.BudgetExceeded, "Expected workspace budget failure."); }
            Require(boundedLoader.Budget.ReservedBytes == idle && boundedLoader.Budget.ActiveSessions == 1, "Task resource failure leaked admission.");
            boundedSession.Dispose();
            Require(boundedLoader.Budget.ReservedBytes == reserved && boundedLoader.Budget.ActiveSessions == 0, "Failed task/session close leaked admission.");
        }
        Require(boundedLoader.Budget.ReservedBytes == 0, "Budget rejection/unload leak."); boundedLoader.CpuScheduler.Dispose();
    }
    private static async Task<MarianTranslationResult[]> CheckBatchedVocabulary(
        RealAssetContext context, Maomi.LLM.Runtime.Extensibility.ModelAdapter adapter)
    {
        MarianTranslationResult[] baseline = [];
        var loader = new ModelLoader(new() { MaxControlledBytes = 1L << 30, MaxCpuConcurrency = 2 },
            adapters: new Maomi.LLM.Runtime.Extensibility.ModelAdapterRegistry(adapter));
        using var scheduler = loader.CpuScheduler;
        foreach (string layout in new[] { "f16", "q8_0", "f32" })
        {
            string path = context.Model($"opus-mt-en-zh/gguf/maomi-marian-en-zh-{layout}.gguf");
            using var model = loader.Load(path);
            var profile = (MarianProfile)model.Descriptor.ValidatedProfile!;
            Require(profile.BatchVocabulary == (layout == "f32" && model.Kernels.Mode == CpuKernelMode.Avx2),
                "Batched vocabulary enabled on an unsupported layout.");
            using var direct = model.CreateMarianTranslationSession();
            Require(direct.Run("Hello, world!").TokenIds.SequenceEqual(new[] { 65000, 8, 4402, 2072, 873, 13356, 0 }),
                "Batched adapter single-sentence fallback.");
            if (layout != "f32") continue;

            string[] texts =
            [
                "The server uses TCP port 8080.", "Please do not delete the backup.", "Check the invoice again.",
                "Wait for all connections to close before shutting down the server.",
                "Keep the original settings when you restart the computer.", "Hello, world!",
                "Have you ever been to Canada?", "The train will arrive at 19:40 on Friday."
            ];
            baseline = texts.Select(text => direct.Run(text)).ToArray();
            await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 2, MaxQueuedTasks = 16 });
            var sessions = texts.Select((_, i) => runtime.CreateMarianTranslationSession(model,
                new() { MaxProjectionThreads = 1, MaxNewTokens = i == 7 ? 2 : 160 })).ToArray();
            var tasks = sessions.Select((session, i) => session.Submit(i == 0
                ? string.Join(" ", Enumerable.Repeat(texts[0], 10)) : texts[i],
                new() { Streaming = i is 0 or 1 })).ToArray();
            var streamed = new List<int>();
            var reader = Task.Run(async () =>
            {
                await foreach (var item in tasks[1].Events)
                    if (!item.IsTerminal && int.TryParse(item.Delta, out int token)) streamed.Add(token);
            });
            await foreach (var item in tasks[0].Events)
            {
                if (!item.IsTerminal && int.TryParse(item.Delta, out _)) tasks[0].Cancel();
            }
            var completed = await Task.WhenAll(tasks.Select(task => task.Completion)).WaitAsync(TimeSpan.FromSeconds(60));
            await reader;
            Require(completed[0].Status == InferenceTaskStatus.Cancelled && completed[0].Output is null &&
                sessions[0].Snapshot.CachedTokenCount == 0, "Cancelled row retained output or KV.");
            for (int i = 1; i < 7; i++)
            {
                var output = completed[i].Output;
                Require(completed[i].Status == InferenceTaskStatus.Completed && output is not null &&
                    output.TokenIds.SequenceEqual(baseline[i].TokenIds) && output.Text == baseline[i].Text,
                    $"Sibling row {i} changed during cancellation.");
            }
            Require(streamed.SequenceEqual(baseline[1].GeneratedTokenIds), "Batched stream mixed or lost IDs.");
            Require(completed[7].Output is { ReachedTokenLimit: true, GeneratedTokenCount: 2 } limited &&
                limited.GeneratedTokenIds[^1] == 0, "Forced EOS in batched row.");
            var retry = await sessions[0].Submit(texts[0]).Completion;
            Require(retry.Output is { } restored && restored.TokenIds.SequenceEqual(baseline[0].TokenIds),
                "Retry after grouped cancellation.");
            var timeout = await sessions[0].Submit(texts[1], new() { Timeout = TimeSpan.Zero }).Completion;
            Require(timeout.Status == InferenceTaskStatus.TimedOut && sessions[0].Snapshot.CachedTokenCount == 0,
                "Timeout rollback in batched session.");
            foreach (var session in sessions) await session.DisposeAsync();
        }
        Require(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0 &&
            scheduler.ActiveCompute == 0 && scheduler.HighWaterCompute <= 2, "Batched admission or unload leaked resources.");
        context.Output.WriteLine("PASS Marian batched vocabulary: layout fallback, 8 sessions, mixed lengths, streamed IDs, cancellation, EOS, timeout, retry, unload");
        Require(baseline.Length == 8, "Missing Marian F32 reference rows.");
        return baseline;
    }

    private static void CheckMarianQ8(RealAssetContext context)
    {
        var random = new Random(812);
        int count = 0;
        foreach (var cpu in new[] { CpuKernelDispatch.Prepare(), CpuKernelDispatch.Prepare(new() { Fma = FmaMode.Disabled }),
            CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Scalar }) })
        foreach ((int rows, int width, int columns) in new[] { (1, 512, 13), (1, 2048, 9),
            (1, 512, 32), (1, 2048, 64), (2, 512, 512),
            (3, 512, 2048), (7, 2048, 512) })
        {
            var weights = new byte[columns * width / 32 * 34];
            random.NextBytes(weights);
            ushort[] scales = [0, 0x8000, 1, 0x83ff, 0x400, 0xa156, 0x3111, 0x7bff];
            for (int b = 0; b < weights.Length / 34; b++)
                System.Buffers.Binary.BinaryPrimitives.WriteUInt16LittleEndian(weights.AsSpan(b * 34), scales[b % scales.Length]);
            float[] input = Enumerable.Range(0, rows * width).Select(_ => random.NextSingle() - .5f).ToArray();
            float[] output = new float[columns * rows], expected = new float[columns * rows];
            bool Project(ReadOnlySpan<byte> w, Span<float> result, CancellationToken ct) => rows == 1
                ? MarianQ8.TryProject(cpu, w, input, result, ct)
                : MarianQ8.TryEncode(cpu, w, input, result, rows, ct);
            if (!Project(weights, output, default))
            {
                Require(cpu.Mode != CpuKernelMode.Avx2 && output.All(v => v == 0), "Unexpected Q8 fallback.");
                continue;
            }
            Require(MappedLinear.TryEncoded(cpu, WeightEncoding.Q8_0, weights, input, expected, rows), "Missing Q8 reference.");
            long start = GC.GetAllocatedBytesForCurrentThread();
            Project(weights, output, default);
            Require(GC.GetAllocatedBytesForCurrentThread() == start, "Marian Q8 heap allocation.");
            Require(MemoryMarshal.AsBytes(output.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(expected.AsSpan())), "Marian Q8 projection changed.");
            RequireThrows<OperationCanceledException>(() => Project(weights, output, new(true)));
            RequireThrows<ArgumentException>(() => Project(weights.AsSpan(1), output, default));
            RequireThrows<ArgumentException>(() => Project(weights, MemoryMarshal.Cast<byte, float>(weights.AsSpan())[..output.Length], default));
            count++;
        }
        context.Output.WriteLine($"PASS Marian Q8 projection parity, allocation and guards on {count} AVX2 shapes/modes plus fallback");
    }
    private static void InferenceLifecycle(LoadedModel model, ModelLoader loader)
    {
        using var trace = new StageTrace();
        var program = new MarianTranslationProgram(model, new(), trace);
        var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 1, MaxQueuedTasks = 4, StreamBufferCapacity = 1 });
        var raw = runtime.CreateSession(model, MarianTranslationRuntime.Adapter, program,
            new() { KvCacheLayout = new(6, 8, 64, 160, KvCacheElementType.Float32) });
        try
        {
            foreach (var checkpoint in new[] { "encoder-embedding-position", "decoder-first-hidden", "BeforePublish", "Disposed" })
            {
                raw.ResetSession(); long revision = raw.Snapshot.Revision;
                trace.Arm(checkpoint);
                var task = raw.Submit("Hello, world!");
                Require(trace.Entered.Wait(TimeSpan.FromSeconds(30)), $"Checkpoint absent: {checkpoint}");
                Require(raw.Snapshot.Busy && raw.Snapshot.CachedTokenCount == 0, "Uncommitted KV exposed.");
                RequireThrows<EngineException>(() => raw.ResetSession());
                RequireThrows<EngineException>(() => raw.Submit("different source"));
                task.Cancel(); trace.Release.Set();
                var failed = task.Completion.GetAwaiter().GetResult();
                Require(failed.Status == InferenceTaskStatus.Cancelled && failed.Output is null, "Checkpoint cancellation must suppress publication.");
                Require(raw.Snapshot.Revision == revision && raw.Snapshot.CachedTokenCount == 0, "Cancellation committed KV/revision.");
                trace.Disarm();
                var retry = raw.Submit("Hello, world!").Completion.GetAwaiter().GetResult();
                Require(retry.Status == InferenceTaskStatus.Completed && retry.Output!.Text == "世间之旅", "Cancellation retry contaminated.");
                Require(raw.Snapshot.CachedTokenCount == retry.Output!.GeneratedTokenCount, "KV count must equal Forward inputs, excluding final sampled EOS.");
            }
            raw.ResetSession();
            var timed = raw.Submit("Hello, world!", new() { Timeout = TimeSpan.Zero }).Completion.GetAwaiter().GetResult();
            Require(timed.Status == InferenceTaskStatus.TimedOut && raw.Snapshot.CachedTokenCount == 0, "Timeout rollback.");
            var slow = raw.Submit("Hello, world!", new() { Streaming = true }).Completion.GetAwaiter().GetResult();
            Require(slow.Error?.Reason == InferenceFailureReason.SlowConsumer && raw.Snapshot.CachedTokenCount == 0, "Slow consumer rollback.");
            var invalid = raw.Submit("\ud800").Completion.GetAwaiter().GetResult();
            Require(invalid.Status == InferenceTaskStatus.Failed && raw.Snapshot.CachedTokenCount == 0, "Exception rollback.");
            Require(raw.Submit("Hello, world!").Completion.GetAwaiter().GetResult().Status == InferenceTaskStatus.Completed, "Exception recovery.");
            trace.Arm("decoder-first-hidden");
            var closing = runtime.CreateSession(model, MarianTranslationRuntime.Adapter, program,
                new() { KvCacheLayout = new(6, 8, 64, 160, KvCacheElementType.Float32) });
            var closingTask = closing.Submit("Hello, world!");
            try
            {
                Require(trace.Entered.Wait(TimeSpan.FromSeconds(30)), "Active session close checkpoint absent.");
                var drain = closing.DisposeAsync().AsTask();
                Require(!drain.IsCompleted && closing.Snapshot.Closing, "Session close released an executing fragment.");
                trace.Release.Set(); drain.GetAwaiter().GetResult();
                Require(closingTask.Completion.GetAwaiter().GetResult().Status == InferenceTaskStatus.Cancelled, "Session close did not cancel/drain.");
            }
            finally { trace.Release.Set(); closing.DisposeAsync().AsTask().GetAwaiter().GetResult(); trace.Disarm(); }
            contextlessSnapshotCheck();
            void contextlessSnapshotCheck()
            {
                var ids = new List<int> { 65000, 8, 0 };
                var snapshot = new MarianTranslationResult("text", ids, 2, 2, false); ids.Clear();
                Require(snapshot.TokenIds.SequenceEqual(new[] { 65000, 8, 0 }) && snapshot.GeneratedTokenIds.SequenceEqual(new[] { 8, 0 }), "Result aliases mutable input.");
            }
        }
        finally { trace.Release.Set(); runtime.DisposeAsync().AsTask().GetAwaiter().GetResult(); }
        Require(runtime.ActiveTaskCount == 0 && runtime.SessionCount == 0 && runtime.RetainedInputBytes == 0, "Core runtime did not drain.");
        Require(loader.Budget.ActiveSessions == 1, "Only the surrounding synchronous session should retain a lease.");
    }
    private sealed class StageTrace : ITranslationTrace, IDisposable
    {
        internal readonly ManualResetEventSlim Entered = new(), Release = new();
        private string? _target;
        internal void Arm(string target) { Entered.Reset(); Release.Reset(); _target = target; }
        internal void Disarm() => _target = null;
        private void Visit(string name) { if (_target == name) { Entered.Set(); if (!Release.Wait(TimeSpan.FromSeconds(30))) throw new TimeoutException("Test checkpoint release timed out."); } }
        public void Tokens(ReadOnlySpan<int> ids) { }
        public void Values(string name, ReadOnlySpan<float> values) => Visit(name);
        public void Checkpoint(MarianTranslationCheckpoint checkpoint, int computedTokens) => Visit(checkpoint.ToString());
        public void Dispose() { Entered.Dispose(); Release.Dispose(); }
    }
    private static void CheckPackedDecoder(RealAssetContext context, JsonElement fixture)
    {
        var loader = new ModelLoader(new() { MaxControlledBytes = 512L << 20, MaxCpuConcurrency = 2 },
            adapters: new Maomi.LLM.Runtime.Extensibility.ModelAdapterRegistry(MarianTranslationRuntime.PackedAdapter));
        using var scheduler = loader.CpuScheduler;
        using (var model = loader.Load(context.Model("opus-mt-en-zh/gguf/maomi-marian-en-zh-f16.gguf")))
        {
            var profile = (MarianProfile)model.Descriptor.ValidatedProfile!;
            Require(profile.PackDecoder == (model.Kernels.Mode == CpuKernelMode.Avx2 && model.Kernels.UsesFma),
                "Marian compact CPU policy.");
            var trace = new Trace(context, "f16", fixture);
            using var session = MarianTranslationSession.Create(model, new(), trace);
            var result = session.Run("Hello, world!");
            Require(trace.Checked == 7 && result.TokenIds.SequenceEqual(new[] { 65000, 8, 4402, 2072, 873, 13356, 0 }),
                "Marian compact prefix and logits.");
            context.Output.WriteLine($"PASS Marian F16 packed={profile.PackDecoder}, seven checkpoints and complete greedy IDs");
        }
        Require(loader.Budget.ReservedBytes == 0 && scheduler.ActiveCompute == 0, "Marian compact release.");
    }

    private static void CorruptTokenizerBlobs(RealAssetContext context)
    {
        string source = context.Model("opus-mt-en-zh/gguf/maomi-marian-en-zh-q8_0.gguf");
        string temporary = Path.Combine(Path.GetTempPath(), $"maomi-translation-corrupt-{Guid.NewGuid():N}.gguf");
        var loader = ModuleComposition.CreateLoader(new() { MaxControlledBytes = 512L * 1024 * 1024 });
        var descriptor = loader.Inspect(source);
        try
        {
            File.Copy(source, temporary);
            foreach (var tensor in descriptor.Document!.Tensors.Where(t => t.Name.StartsWith("tokenizer.", StringComparison.Ordinal)))
            {
                long offset = checked((long)(descriptor.Document.DataOffset + tensor.RelativeOffset)); byte original;
                using (var stream = new FileStream(temporary, FileMode.Open, FileAccess.ReadWrite, FileShare.None))
                { stream.Position = offset; original = (byte)stream.ReadByte(); stream.Position = offset; stream.WriteByte((byte)(original ^ 0xff)); }
                var inspected = loader.Inspect(temporary);
                Require(inspected.ValidatedProfile is null && inspected.Capability.Issues.Any(i => i.Code == EngineError.InvalidModelSchema && i.ObjectName == tensor.Name), $"Corrupt tokenizer accepted: {tensor.Name}");
                RequireThrows<EngineException>(() => loader.Load(temporary));
                Require(loader.Budget.ReservedBytes == 0, "Corrupt model failed to roll back.");
                using (var stream = new FileStream(temporary, FileMode.Open, FileAccess.Write, FileShare.None))
                { stream.Position = offset; stream.WriteByte(original); }
            }
            context.Output.WriteLine("PASS translation all 13 tokenizer tensor corruptions rejected before constant construction");
        }
        finally { if (File.Exists(temporary)) File.Delete(temporary); loader.CpuScheduler.Dispose(); }
    }
    private static void RequireThrows<T>(Action action) where T : Exception
    { try { action(); } catch (T) { return; } throw new InvalidDataException($"Expected {typeof(T).Name}"); }
    private static void BusyAndDispose(LoadedModel model)
    {
        using var trace = new BlockingTrace();
        var session = MarianTranslationSession.Create(model, new(), trace);
        Task<MarianTranslationResult> active = Task.Run(() => session.Run("Hello, world!"));
        Task? disposing = null;
        try
        {
            Require(trace.Entered.Wait(TimeSpan.FromSeconds(30)), "Translation operation did not reach checkpoint.");
            try { session.Run("another input"); throw new InvalidDataException("Concurrent Run accepted."); }
            catch (EngineException error) { Require(error.Code == EngineError.SessionBusy, "Expected SessionBusy."); }
            using var started = new ManualResetEventSlim();
            disposing = Task.Run(() => { started.Set(); session.Dispose(); });
            Require(started.Wait(TimeSpan.FromSeconds(30)) && !disposing.IsCompleted, "Dispose failed to wait for active translation.");
        }
        finally { trace.Release.Set(); active.GetAwaiter().GetResult(); disposing?.GetAwaiter().GetResult(); session.Dispose(); }
        Require(active.Result.Text == "世间之旅" && active.Result.GeneratedTokenIds.SequenceEqual(new[] { 8, 4402, 2072, 873, 13356, 0 }), "Retained output after concurrent Dispose changed.");
        try { session.Run("Hello"); throw new InvalidDataException("Disposed session accepted input."); }
        catch (EngineException error) { Require(error.Code == EngineError.Disposed, "Disposed session error."); }
    }
    private sealed class BlockingTrace : ITranslationTrace, IDisposable
    {
        internal readonly ManualResetEventSlim Entered = new(), Release = new();
        public void Tokens(ReadOnlySpan<int> ids) { Entered.Set(); Release.Wait(); }
        public void Values(string name, ReadOnlySpan<float> values) { }
        public void Dispose() { Entered.Dispose(); Release.Dispose(); }
    }
    private sealed class Trace(RealAssetContext context, string precision, JsonElement record) : ITranslationTrace
    {
        internal int Checked;
        internal static double MaximumError;
        private float[]? _cached;
        public void Tokens(ReadOnlySpan<int> ids) => Require(ids.SequenceEqual(new[] { 5, 3828, 2, 431, 50, 0 }), "Hello source token IDs.");
        public void Values(string name, ReadOnlySpan<float> values)
        {
            if (name == "decoder-second-logits") _cached = values.ToArray();
            if (name == "decoder-second-full-logits")
            {
                Require(_cached is not null && _cached.Length == values.Length, "Cached logits absent for full-prefix comparison.");
                double max = 0; for (int i = 0; i < values.Length; i++) max = Math.Max(max, Math.Abs((double)values[i] - _cached![i]));
                Require(max <= .003, $"Full-prefix vs cached decoder mismatch: {max}");
                name = "decoder-second-logits";
            }
            var entry = precision == "f32" ? record.GetProperty(name == "decoder-second-logits" ? "second_step_logits" : name.Replace('-', '_')) : record.GetProperty("arrays").GetProperty(name);
            byte[] bytes = File.ReadAllBytes(context.Asset((precision == "f32" ? "translation/" : "translation-native/") + entry.GetProperty("file").GetString()));
            Require(Convert.ToHexStringLower(SHA256.HashData(bytes)) == entry.GetProperty("sha256").GetString(), "Numeric reference SHA mismatch.");
            var expected = MemoryMarshal.Cast<byte, float>(bytes); Require(expected.Length == values.Length, "Numeric tensor length.");
            double error = 0;
            for (int i = 0; i < values.Length; i++) { Require(float.IsFinite(values[i]), "Nonfinite activation."); error = Math.Max(error, Math.Abs((double)values[i] - expected[i])); }
            Require(error <= .003, $"{precision}/{name} maxabs={error} exceeds .003."); MaximumError = Math.Max(MaximumError, error);
            if (Checked < 7) Checked++;
        }
    }
}

