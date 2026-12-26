using System.Runtime.InteropServices;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

namespace Maomi.LLM.JevEmbed.Tests;

internal static class MappedTests
{
    internal static void Run(string folder, JevEmbedSpec spec, string mode, TestReport report)
    {
        bool gguf = report.Suite == "mapped-gguf";
        string file = Assets.Child(folder, gguf ? "maomi/jevembed-f32.gguf" : "model.safetensors");
        string modelHash = gguf ? Assets.HashFile(file) : spec.SourceHash;
        if (gguf)
            Program.Require(modelHash == (spec.IsQwen3
                ? "1948bb187efb3b4dd0b973966e90ff28220b311b7e9c1e1fcc11c2589f850308"
                : "1b6e35a33b87f39e3748312456bf3674f01b0c19a6afa5221074d985fab729b9"), "Frozen model hash differs.");

        var directory = Directory.CreateTempSubdirectory("jevembed-int8-");
        try
        {
            string path = Path.Combine(directory.FullName, "weights.int8");
            string prefix = Path.GetFileName(folder) + "/" + report.Suite + "/";
            TestWeights(file, modelHash, spec, mode, path, prefix, report);
        }
        finally { directory.Delete(recursive: true); }
    }

    private static void TestWeights(string file, string modelHash, JevEmbedSpec spec, string mode,
        string path, string prefix, TestReport report)
    {
        void Check(string name, Action action) => Program.Check(report, prefix + name, action);
        void OnlyWeights() => Program.Require(Directory.EnumerateFileSystemEntries(Path.GetDirectoryName(path)!)
            .SequenceEqual([path]), "Expected only the exported weights in the temporary directory.");

        var adapter = spec.IsQwen3 ? JevEmbedRuntime.CreateQwen3Int8Adapter(path) : JevEmbedRuntime.CreateQwen2Int8Adapter(path);
        var registry = new ModelAdapterRegistry(adapter);
        var mapped = new ModelLoader(Program.Options(mode), adapters: registry);
        using var scheduler = mapped.CpuScheduler;
        Check("unsupported-no-fallback", () =>
        {
            var unsupported = new ModelLoader(Program.Options("scalar"), adapters: registry);
            using var cpu = unsupported.CpuScheduler;
            Program.Engine(EngineError.UnsupportedInstructionSet, () => unsupported.Load(file).Dispose());
            RequireReleased(unsupported);
        });
        if (!JevInt8Projection.Supported(mapped.Kernels))
        {
            Check("unsupported", () =>
            {
                Program.Engine(EngineError.UnsupportedInstructionSet, () => mapped.Load(file).Dispose());
                RequireReleased(mapped);
            });
            return;
        }

        void RequireRejected(string? invalidField)
        {
            try { mapped.Load(file).Dispose(); }
            catch (EngineException ex) when (invalidField is null
                ? ex.Code == EngineError.IoError && ex.InnerException is IOException && ex.ObjectName == path
                : ex.Code == EngineError.InvalidModelSchema && ex.ObjectName == invalidField)
            {
                RequireReleased(mapped);
                return;
            }
            throw new InvalidOperationException("Invalid INT8 file accepted or silently replaced.");
        }
        Check("missing-no-fallback", () => RequireRejected(null));

        // The two source formats must export the same headerless FFN panels.
        long size = spec.IsQwen3 ? 262766592 : 323592192;
        string hash = spec.IsQwen3
            ? "2ec4fa37b5da3d46b71f0b2a85e113fc86ee1c2d9941cd1e93dab34acecd6b94"
            : "536b4c35c7684c97858b8cbb9aa40ecc7d919a5ae774285d0435fc02ae521f64";
        var ordinaryAdapter = spec.IsQwen3 ? JevEmbedRuntime.Qwen3Int8Adapter : JevEmbedRuntime.Qwen2Int8Adapter;
        var ordinary = new ModelLoader(Program.Options(mode), adapters: new ModelAdapterRegistry(ordinaryAdapter));
        // Each digit is one token. EOS takes the second text exactly to the INT8 threshold.
        const string shortText = "1234567";
        string longText = new('8', 127);
        EmbeddingResult shortResult, longResult;
        using (ordinary.CpuScheduler)
        using (var model = ordinary.Load(file))
        {
            void CheckExportBudget() => Program.Require(ordinary.Budget.ActiveSessions == 0 &&
                ordinary.Budget.ReservedBytes == model.ControlledBytes, "Export leaked its lease or budget.");

            Check("export-pre-cancelled", () =>
            {
                Program.Throws<OperationCanceledException>(() =>
                    JevEmbedRuntime.ExportInt8Weights(model, path, new CancellationToken(true)));
                Program.Require(!Directory.EnumerateFileSystemEntries(Path.GetDirectoryName(path)!).Any(),
                    "Cancelled export left files behind.");
                CheckExportBudget();
            });
            Check("export-session-budget", () =>
            {
                var reservations = new List<IDisposable>();
                try
                {
                    for (int i = 0; i < ordinary.Budget.SessionCapacity; i++)
                        reservations.Add(ordinary.Budget.ReserveSession(0));
                    Program.Engine(EngineError.BudgetExceeded, () => JevEmbedRuntime.ExportInt8Weights(model, path));
                    Program.Require(!Directory.EnumerateFileSystemEntries(Path.GetDirectoryName(path)!).Any(),
                        "Refused export created a file.");
                }
                finally { foreach (var token in reservations) token.Dispose(); }
                CheckExportBudget();
            });
            Check("export-cancel-after-create", () =>
            {
                using var stop = new CancellationTokenSource(TimeSpan.FromSeconds(30));
                var running = Task.Factory.StartNew(() => JevEmbedRuntime.ExportInt8Weights(model, path, stop.Token),
                    CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
                string dir = Path.GetDirectoryName(path)!;
                bool observed = SpinWait.SpinUntil(() =>
                    Directory.EnumerateFiles(dir).Any() || running.IsCompleted, TimeSpan.FromSeconds(30));
                stop.Cancel();
                Program.Throws<OperationCanceledException>(() =>
                    running.WaitAsync(TimeSpan.FromSeconds(30)).GetAwaiter().GetResult());
                Program.Require(observed && !Directory.EnumerateFileSystemEntries(dir).Any(),
                    "Cancelled export retained a temporary file.");
                CheckExportBudget();
            });
            Check("export-no-overwrite", () =>
            {
                byte[] marker = [1, 2, 3];
                File.WriteAllBytes(path, marker);
                try
                {
                    Program.Throws<IOException>(() => JevEmbedRuntime.ExportInt8Weights(model, path));
                    OnlyWeights();
                    Program.Require(Assets.Read(path, marker.Length).SequenceEqual(marker), "Existing destination changed.");
                    CheckExportBudget();
                }
                finally { File.Delete(path); }
            });
            Check("export", () =>
            {
                JevEmbedRuntime.ExportInt8Weights(model, path);
                OnlyWeights();
                Program.Require(new FileInfo(path).Length == size && Assets.HashFile(path) == hash,
                    "Exported INT8 payload differs from the frozen weights.");
                CheckExportBudget();
                using var lease = model.AcquireSessionLease((JevEmbedAdapter)ordinaryAdapter);
                lease.WithConstants(static (c, _) => Program.Require(c.Mapped is null &&
                    c.Packed is { } slots && slots.All(panel => panel is null),
                    "Export populated the ordinary model's lazy INT8 cache."), 0);
            });
            if (!File.Exists(path)) return;
            using var session = model.CreateJevEmbedSession();
            shortResult = session.Run(shortText);
            longResult = session.Run(longText);
        }
        Check("source-dispose", () => RequireReleased(ordinary));

        // Corrupt the private export in place. Restore the exact byte before testing valid reuse.
        int last;
        using (var stream = File.Open(path, FileMode.Open, FileAccess.ReadWrite, FileShare.None))
        {
            stream.Position = size - 1;
            last = stream.ReadByte();
            Program.Require(last >= 0, "Cannot read final weight byte.");
            stream.SetLength(size - 1);
        }
        Check("reject-truncated", () => RequireRejected("int8.length"));
        using (var stream = File.Open(path, FileMode.Append)) stream.WriteByte((byte)(last ^ 1));
        Check("reject-same-length-corruption", () =>
        {
            Program.Require(new FileInfo(path).Length == size, "Corrupt fixture has wrong size.");
            RequireRejected("int8.sha256");
        });
        using (var stream = File.OpenWrite(path))
        {
            stream.Position = size - 1;
            stream.WriteByte((byte)last);
        }

        if (file.EndsWith(".gguf", StringComparison.Ordinal))
            Check("reject-gguf-learned-weights", () => NegativeSchema.Run(file, spec, mapped, learnedOnly: true));

        using (var model = mapped.Load(file))
        using (var session = model.CreateJevEmbedSession())
        {
            var profile = (JevEmbedProfile)model.Descriptor.ValidatedProfile!;
            report.Models.Add(new() { Profile = profile.ProfileName, ModelHash = modelHash, ReferenceHash = hash,
                ActualGemm = mapped.Kernels.Mode + "; FMA=" + mapped.Kernels.UsesFma,
                Arithmetic = "Mapped AVX-VNNI INT8 FFN at 128+ except final causal layer",
                SchedulerConcurrency = scheduler.MaxConcurrency });
            long reserved = mapped.Budget.ReservedBytes;
            Check("short-and-long-bitwise", () =>
            {
                Compare(shortResult, session.Run(shortText), shortText.Length + 1, spec.Hidden);
                Compare(longResult, session.Run(longText), longText.Length + 1, spec.Hidden);
            });
            Check("mapped-no-repack", () =>
            {
                Program.Require(profile.Int8 && profile.ProfileName == spec.Profile + ".ffn-int8-128.v1" &&
                    ReferenceEquals(profile.Adapter, adapter) && profile.ConstantBytes >= (ulong)size,
                    "Expected the mapped INT8 profile and weight reservation.");
                Program.Engine(EngineError.UnsupportedProfile, () => JevEmbedRuntime.ExportInt8Weights(model, path + ".copy"));
                using var lease = model.AcquireSessionLease(profile.Adapter);
                lease.WithConstants(static (c, _) => Program.Require(c.Mapped is not null && c.Packed is null,
                    "Expected mapped weights without managed panels after long inference."), 0);
            });
            Check("mapped-identity", () =>
            {
                var clone = spec.IsQwen3 ? JevEmbedRuntime.CreateQwen3Int8Adapter(path) :
                    JevEmbedRuntime.CreateQwen2Int8Adapter(path);
                Program.Engine(EngineError.UnsupportedProfile, () =>
                    model.AcquireSessionLease((JevEmbedAdapter)clone).Dispose());
                Program.Engine(EngineError.UnsupportedProfile, () =>
                    JevEmbedRuntime.ExportInt8Weights(model, path));
                Program.Require(mapped.Budget.ActiveSessions == 1 && mapped.Budget.ReservedBytes == reserved,
                    "Unexpected mapped lease.");
            });
            Check("concurrent-sessions", () =>
            {
                using var other = model.CreateJevEmbedSession();
                Parallel.Invoke(
                    () => Compare(longResult, session.Run(longText), longText.Length + 1, spec.Hidden),
                    () =>
                    {
                        var batch = other.RunBatch([longText, shortText]);
                        Compare(longResult, batch[0], longText.Length + 1, spec.Hidden);
                        Compare(shortResult, batch[1], shortText.Length + 1, spec.Hidden);
                    });
            });
            Check("lease-survives-close", () =>
            {
                model.Dispose();
                Program.Engine(EngineError.ModelClosing, () => model.CreateJevEmbedSession().Dispose());
                Compare(longResult, session.Run(longText), longText.Length + 1, spec.Hidden);
                Program.Require(mapped.Budget.ActiveSessions == 1 && mapped.Budget.ReservedBytes == reserved,
                    "Closing the model changed the live session budget.");
            });
        }
        Check("mapped-dispose", () =>
        {
            RequireReleased(mapped);
            OnlyWeights();
            using var exclusive = File.Open(path, FileMode.Open, FileAccess.ReadWrite, FileShare.None);
            Program.Require(exclusive.Length == size, "Mapping changed the weight file.");
        });
    }

    private static void Compare(EmbeddingResult expected, EmbeddingResult actual, int tokens, int hidden) =>
        Program.Require(expected.TokenCount == tokens && actual.TokenCount == tokens &&
            !expected.Truncated && !actual.Truncated && actual.Vector.Count == hidden &&
            MemoryMarshal.AsBytes(actual.Vector.ToArray().AsSpan())
                .SequenceEqual(MemoryMarshal.AsBytes(expected.Vector.ToArray().AsSpan())),
            $"Mapped result at {tokens} tokens differs from ordinary INT8.");

    private static void RequireReleased(ModelLoader loader) =>
        Program.Require(loader.Budget.ActiveSessions == 0 && loader.Budget.ReservedBytes == 0 &&
            loader.CpuScheduler.ActiveCompute == 0 && loader.CpuScheduler.QueuedOperations == 0,
            "Model, session or compute budget leaked.");
}
