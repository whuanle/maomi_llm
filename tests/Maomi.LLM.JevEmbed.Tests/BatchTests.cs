using System.Runtime.InteropServices;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

namespace Maomi.LLM.JevEmbed.Tests;

internal static class BatchTests
{
    internal static void Run(string folder, JevEmbedSpec spec, string mode, TestReport report)
    {
        bool gguf = report.Suite is "batch-gguf" or "batch-int8-gguf";
        bool int8 = report.Suite is "batch-int8" or "batch-int8-gguf";
        string prefix = Path.GetFileName(folder) + "/" + report.Suite + "/";
        string file = Assets.Child(folder, gguf ? "maomi/jevembed-f32.gguf" : "model.safetensors");
        string modelHash = gguf ? Assets.HashFile(file) : spec.SourceHash;
        if (gguf)
            Program.Require(modelHash == (spec.IsQwen3
                ? "1948bb187efb3b4dd0b973966e90ff28220b311b7e9c1e1fcc11c2589f850308"
                : "1b6e35a33b87f39e3748312456bf3674f01b0c19a6afa5221074d985fab729b9"), "Frozen model hash differs.");
        var adapters = new ModelAdapterRegistry(JevEmbedRuntime.Qwen2Int8Adapter, JevEmbedRuntime.Qwen3Int8Adapter);
        var loader = int8 ? new ModelLoader(Program.Options(mode), adapters: adapters) : Program.Loader(mode);
        using var scheduler = loader.CpuScheduler;
        if (int8 && !JevInt8Projection.Supported(loader.Kernels))
        {
            Program.Check(report, prefix + "unsupported", () =>
            {
                Program.Engine(EngineError.UnsupportedInstructionSet, () => loader.Load(file).Dispose());
                Program.Require(loader.Budget.ReservedBytes == 0, "Unsupported INT8 model retained a reservation.");
            });
            return;
        }
        byte[]?[]? panels = null;
        using (var model = loader.Load(file))
        using (var session = model.CreateJevEmbedSession())
        {
            report.Models.Add(new() { Profile = model.Descriptor.ValidatedProfile!.ProfileName!, ModelHash = modelHash,
                ActualGemm = loader.Kernels.Mode + "; FMA=" + loader.Kernels.UsesFma,
                Arithmetic = int8 ? "AVX-VNNI INT8 FFN at 128+ except final causal layer" : Program.Arithmetic(loader),
                SchedulerConcurrency = scheduler.MaxConcurrency });
            long reserved = loader.Budget.ReservedBytes;
            if (int8)
                Program.Check(report, prefix + "int8-admission", () =>
                {
                    var profile = (JevEmbedProfile)model.Descriptor.ValidatedProfile!;
                    Program.Require(profile.Int8 && profile.ConstantBytes >= JevInt8Projection.ResidentBytes(spec) &&
                        profile.ProfileName == spec.Profile + ".ffn-int8-128.v1" &&
                        profile.SessionWorkspaceBytes >= (ulong)profile.Buffers.CapacityBytes &&
                        profile.Buffers.CapacityBytes - profile.Buffers.Int8Offset ==
                            JevEmbedSpec.MaxTokens * spec.Intermediate / JevInt8Projection.Group * JevInt8Projection.Activation,
                        "Missing INT8 reservation.");
                    using (var lease = model.AcquireSessionLease(spec.IsQwen3 ? JevEmbedRuntime.Qwen3Int8 : JevEmbedRuntime.Qwen2Int8))
                        lease.WithConstants((c, _) => panels = c.Packed, 0);
                    Program.Require(panels is { } slots && slots.Length == profile.Tensors.Count && slots.All(x => x == null),
                        "Expected empty INT8 slots after load and session creation.");
                    Program.Engine(EngineError.UnsupportedProfile, () =>
                        model.AcquireSessionLease(spec.IsQwen3 ? JevEmbedRuntime.Qwen3 : JevEmbedRuntime.Qwen2).Dispose());
                    Program.Require(loader.Budget.ReservedBytes == reserved, "Cross-adapter lease leaked.");
                });
            // Each ASCII digit is its own Qwen piece. Include EOS in the lengths.
            int[] lengths = [1, 11, 12, 31, 32, 127, 128, 129];
            var texts = lengths.Select((n, i) => new string((char)('0' + i), n - 1)).ToArray();
            string overflow = new('9', 1024);
            var singles = new Dictionary<string, EmbeddingResult>();
            void RecordSingle(string text)
            {
                var result = session.Run(text);
                Program.Require(result.TokenCount == text.Length + 1 && !result.Truncated, "Unexpected boundary input.");
                singles.Add(text, result);
            }

            void Compare(IReadOnlyList<string> inputs, IReadOnlyList<EmbeddingResult> results)
            {
                Program.Require(inputs.Count == results.Count, "Incorrect batch size.");
                for (int i = 0; i < inputs.Count; i++)
                {
                    var expected = singles[inputs[i]];
                    var actual = results[i];
                    Program.Require(actual.TokenCount == expected.TokenCount && actual.Truncated == expected.Truncated &&
                        actual.Vector.Count == spec.Hidden && MemoryMarshal.AsBytes(actual.Vector.ToArray().AsSpan())
                            .SequenceEqual(MemoryMarshal.AsBytes(expected.Vector.ToArray().AsSpan())),
                        $"Batch result {i} differs from single inference at {expected.TokenCount} tokens.");
                }
            }

            const int firstWide = 6;
            foreach (string text in texts[..firstWide]) RecordSingle(text);
            byte[]?[]? prepared = null;
            if (int8)
            {
                int expected = (spec.Layers - (spec.Causal ? 1 : 0)) * 3;
                int panelBytes = spec.Hidden * spec.Intermediate / JevInt8Projection.Group * JevInt8Projection.Column;
                Program.Check(report, prefix + "int8-short-stays-empty", () =>
                {
                    Program.Require(panels!.All(x => x == null), "Short single inference packed INT8 weights.");
                    // More than 128 tokens in total, but every document is below the threshold.
                    string[] shortBatch = [texts[5], texts[1]];
                    Compare(shortBatch, session.RunBatch(shortBatch));
                    Program.Require(panels!.All(x => x == null), "Short batch packed INT8 weights.");
                });
                Program.Check(report, prefix + "int8-cancel-first-pack", () =>
                {
                    var slots = panels!;
                    using var stop = new CancellationTokenSource();
                    var running = Task.Factory.StartNew(() => session.Run(texts[firstWide], stop.Token),
                        CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
                    // Observe publication directly. Scheduler admission alone can precede tokenization.
                    bool started = SpinWait.SpinUntil(() =>
                    {
                        for (int i = 0; i < slots.Length; i++)
                            if (Volatile.Read(ref slots[i]) != null) return true;
                        return running.IsCompleted;
                    }, TimeSpan.FromSeconds(30));
                    stop.Cancel();
                    Program.Throws<OperationCanceledException>(() =>
                        running.WaitAsync(TimeSpan.FromSeconds(30)).GetAwaiter().GetResult());
                    int published = slots.Count(x => x != null);
                    Program.Require(started && published > 0 && published < expected &&
                        slots.All(x => x == null || x.Length == panelBytes), "Did not interrupt partial INT8 preparation.");
                    Program.Require(loader.Budget.ReservedBytes == reserved && loader.Budget.ActiveSessions == 1 &&
                        scheduler.ActiveCompute == 0 && scheduler.QueuedOperations == 0, "Cancelled preparation leaked resources.");
                    var retained = slots.ToArray();
                    Compare([texts[1]], [session.Run(texts[1])]);
                    Program.Require(retained.SequenceEqual(slots), "Short recovery changed the partially packed model.");
                });
                Program.Check(report, prefix + "int8-concurrent-first-pack", () =>
                {
                    using var other = model.CreateJevEmbedSession();
                    var slots = panels!;
                    var retained = slots.ToArray();
                    using var interrupted = model.CreateJevEmbedSession();
                    using var stop = new CancellationTokenSource();
                    using var start = new Barrier(3);
                    using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(60));
                    string input = texts[firstWide];
                    Task<EmbeddingResult> Launch(Func<EmbeddingResult> run) => Task.Factory.StartNew(() =>
                    {
                        start.SignalAndWait(timeout.Token);
                        return run();
                    }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
                    var single = Launch(() => session.Run(input, timeout.Token));
                    var batch = Launch(() => other.RunBatch([input], timeout.Token)[0]);
                    var cancelled = Launch(() => interrupted.Run(input, stop.Token));
                    // Interrupt one participant after publication resumes. The other
                    // two must finish even if the cancelled session owned a matrix.
                    bool resumed = SpinWait.SpinUntil(() =>
                    {
                        for (int i = 0; i < slots.Length; i++)
                            if (retained[i] == null && Volatile.Read(ref slots[i]) != null) return true;
                        return false;
                    }, TimeSpan.FromSeconds(30));
                    stop.Cancel();
                    var pair = Task.WhenAll(single, batch).WaitAsync(TimeSpan.FromSeconds(75)).GetAwaiter().GetResult();
                    Program.Throws<OperationCanceledException>(() =>
                        cancelled.WaitAsync(TimeSpan.FromSeconds(30)).GetAwaiter().GetResult());
                    Program.Require(resumed, "No more INT8 matrices published during concurrent recovery.");
                    for (int i = 0; i < slots.Length; i++)
                        Program.Require(retained[i] == null || ReferenceEquals(retained[i], slots[i]),
                            $"Retry replaced previously published panel {i}.");
                    prepared = slots.ToArray();
                    Program.Require(slots.Count(x => x != null) == expected &&
                        slots.All(x => x == null || x.Length == panelBytes), "Incorrect packed panel count or size.");
                    RecordSingle(input);
                    Compare([input, input], pair);
                });
            }
            foreach (string text in texts[firstWide..])
                if (!singles.ContainsKey(text)) RecordSingle(text);

            Program.Check(report, prefix + "mixed-lengths-order-and-ownership", () =>
            {
                var first = session.RunBatch(texts);
                Compare(texts, first);
                var reverse = texts.Reverse().ToArray();
                Compare(reverse, session.RunBatch(reverse));
                string[] repeated = [texts[3], texts[4], texts[3], texts[4], texts[2], texts[0]];
                Compare(repeated, session.RunBatch(repeated));
                Compare(texts, first);
            });
            Program.Check(report, prefix + "invalid-and-strict-recovery", () =>
            {
                Program.Throws<ArgumentNullException>(() => session.RunBatch(null!));
                Program.Throws<ArgumentNullException>(() => session.RunBatch([texts[1], null!]));
                Program.Throws<ArgumentOutOfRangeException>(() => session.RunBatch([]));
                Program.Throws<ArgumentOutOfRangeException>(() => session.RunBatch([.. texts, "x"]));
                Program.Throws<ArgumentException>(() => session.RunBatch([texts[1], "\uD800"]));
                using var strict = model.CreateJevEmbedSession(new() { RejectTruncation = true });
                Program.Engine(EngineError.InputLimitExceeded, () => strict.RunBatch([texts[2], overflow]));
                Compare([texts[2]], strict.RunBatch([texts[2]]));
            });
            Program.Check(report, prefix + "truncation-and-arena-rollover", () =>
            {
                // Eight requests fit individually. Six 128s and two 129s exceed the arena by two tokens.
                string[] boundary = [texts[6], texts[7], texts[6], texts[6], texts[6], texts[6], texts[6], texts[7]];
                Compare(boundary, session.RunBatch(boundary));
                var truncated = session.Run(overflow);
                Program.Require(truncated.TokenCount == 1024 && truncated.Truncated, "Expected per-document truncation.");
                singles.Add(overflow, truncated);
                // The 1024-token item needs a full arena. Its neighbours must survive the split.
                string[] inputs = [texts[2], overflow, texts[1]];
                Compare(inputs, session.RunBatch(inputs));
            });
            Program.Check(report, prefix + "cancel-exclusive-reuse", () =>
            {
                Program.Throws<OperationCanceledException>(() => session.RunBatch(texts, new CancellationToken(true)));
                using var stop = new CancellationTokenSource();
                var running = Task.Factory.StartNew(() => session.RunBatch(texts, stop.Token),
                    CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
                try
                {
                    Program.Require(SpinWait.SpinUntil(() => scheduler.ActiveCompute != 0 || running.IsCompleted,
                        TimeSpan.FromSeconds(15)) && !running.IsCompleted, "Could not observe running batch.");
                    Program.Engine(EngineError.SessionBusy, () => session.Run(texts[0]));
                    Program.Engine(EngineError.SessionBusy, () => session.RunBatch([texts[1]]));
                }
                finally
                {
                    stop.Cancel();
                    Program.Throws<OperationCanceledException>(() => running.GetAwaiter().GetResult());
                }
                Program.Require(scheduler.ActiveCompute == 0 && scheduler.QueuedOperations == 0, "Batch did not drain.");
                string[] pair = [texts[2], texts[1]];
                Compare(pair, session.RunBatch(pair));
                Compare([texts[0]], [session.Run(texts[0])]);
            });
            Program.Check(report, prefix + "independent-sessions", () =>
            {
                using var other = model.CreateJevEmbedSession();
                string[] a = [texts[2], texts[4]], b = [texts[4], texts[1]];
                if (int8) { a = [texts[6], texts[7]]; b = [texts[7], texts[6]]; }
                Parallel.Invoke(() => Compare(a, session.RunBatch(a)), () => Compare(b, other.RunBatch(b)));
            });
            if (int8)
                Program.Check(report, prefix + "int8-panel-reuse", () =>
                {
                    // Compare each array by identity, including after the independent session was disposed.
                    Program.Require(prepared != null && prepared.SequenceEqual(panels!),
                        "A published INT8 panel was replaced or dropped.");
                    prepared = null;
                });
            Program.Check(report, prefix + "admission", () =>
                Program.Require(loader.Budget.ReservedBytes == reserved && loader.Budget.ActiveSessions == 1 &&
                    scheduler.HighWaterCompute <= scheduler.MaxConcurrency && scheduler.ActiveCompute == 0 &&
                    scheduler.QueuedOperations == 0, "Unexpected batch session or compute budget."));
        }
        Program.Check(report, prefix + "dispose", () =>
            Program.Require((!int8 || panels?.All(x => x == null) == true) &&
                loader.Budget.ActiveSessions == 0 && loader.Budget.ReservedBytes == 0 &&
                scheduler.ActiveCompute == 0 && scheduler.QueuedOperations == 0, "Batch resources leaked."));
    }
}
