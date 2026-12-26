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
                    Program.Require(panels?.Count(x => x != null) == (spec.Layers - (spec.Causal ? 1 : 0)) * 3,
                        "Incorrect packed panel count.");
                    Program.Engine(EngineError.UnsupportedProfile, () =>
                        model.AcquireSessionLease(spec.IsQwen3 ? JevEmbedRuntime.Qwen3 : JevEmbedRuntime.Qwen2).Dispose());
                    Program.Require(loader.Budget.ReservedBytes == reserved, "Cross-adapter lease leaked.");
                });
            // Each ASCII digit is its own Qwen piece. Include EOS in the lengths.
            int[] lengths = [1, 11, 12, 31, 32, 127, 128, 129];
            var texts = lengths.Select((n, i) => new string((char)('0' + i), n - 1)).ToArray();
            string overflow = new('9', 1024);
            var singles = new Dictionary<string, EmbeddingResult>();
            foreach (var text in texts)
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
