using System.Runtime.InteropServices;
using System.Text;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

namespace Maomi.LLM.JevEmbed.Tests;

// Optional document regression against the independent FP32 eager run.
// Pin the source order, including the two warmup rows excluded by the reference.
internal static class DocumentTests
{
    internal static void Run(string folder, JevEmbedSpec spec, string mode, string data, TestReport report)
    {
        string id = Path.GetFileName(folder);
        const string sourceHash = "9e261141ef98e937221964076834fb7961c0feefb99a843ad152e0c015dec358";
        string referenceHash = spec.IsQwen3 ? "71b82207a4bcc05de6c028dbc6fc8eed7fcb572c472d64bde0bc2ab49a7157dc"
                                             : "fde80044c7df0570b89b70468ba3aec8e0f813bfe40a3940d6e0663aeae7d075";
        string[] lines = Encoding.UTF8.GetString(Assets.Read(
            Assets.Child(data, $"base-{id}-doc-w4c8-r0.tsv"), 1024 * 1024, sourceHash)).Split('\n');
        int[] lengths = [74, 393, 177, 100];
        byte[] blob = Assets.Read(Assets.Child(data, $"torch-{id}-doc-t4b1-r0.bin"),
            lengths.Length * spec.Hidden * sizeof(float), referenceHash);
        string file = Assets.Child(folder, "model.safetensors");
        string modelHash = Assets.HashFile(file);
        Program.Require(modelHash == spec.SourceHash, "Frozen Safetensors hash differs.");
        var loader = Program.Loader(mode);
        using var scheduler = loader.CpuScheduler;
        report.Models.Add(new() { Profile = spec.Profile, ModelHash = modelHash, ReferenceHash = referenceHash,
            ActualGemm = loader.Kernels.Mode + "; FMA=" + loader.Kernels.UsesFma,
            Arithmetic = Program.Arithmetic(loader), SchedulerConcurrency = scheduler.MaxConcurrency });
        using (var model = loader.Load(file))
        using (var session = model.CreateJevEmbedSession())
        {
            for (int i = 0; i < lengths.Length; i++)
            {
                string[] row = lines[2 + i].Split('\t');
                string key = id + "/document/" + row[0];
                Program.Check(report, key, () =>
                {
                    string input = Encoding.UTF8.GetString(Convert.FromBase64String(row[1]));
                    var result = session.Run(input);
                    Program.Require(!result.Truncated && result.TokenCount == lengths[i], "Token metadata drift.");
                    var vector = result.Vector.ToArray();
                    if (lengths[i] == 393 && (spec.IsQwen3 || mode == "packed"))
                    {
                        // Cancel after an actual layer, then reuse the same session and its arena.
                        var trace = new FullTrace(spec, lengths[i]);
                        using var traced = JevEmbedSession.Create(model, trace: trace);
                        using var stop = new CancellationTokenSource();
                        trace.CancelAfterFirstLayer = stop;
                        Program.Throws<OperationCanceledException>(() => traced.Run(input, stop.Token));
                        Program.Require(stop.IsCancellationRequested && !trace.SawFinal &&
                            scheduler.ActiveCompute == 0 && scheduler.QueuedOperations == 0, "Cancellation did not drain.");
                        trace.CancelAfterFirstLayer = null;
                        var full = traced.Run(input);
                        Program.Require(trace.SawFinal && full.Vector.SequenceEqual(vector),
                            "Recovered full trace differs from the unobserved document.");
                    }
                    var expected = MemoryMarshal.Cast<byte, float>(blob).Slice(i * spec.Hidden, spec.Hidden);
                    var metric = Assets.Compare(vector, expected, key);
                    report.Metrics.Add(metric);
                    Program.Require(metric.MaxAbs <= 1e-4 && metric.Cosine >= .99999 && Math.Abs(metric.Norm - 1) <= 1e-5,
                        "PyTorch vector gate failed.");
                    Console.WriteLine($"DOC {key} {result.TokenCount} {Assets.Hash(MemoryMarshal.AsBytes(vector.AsSpan()))}");
                });
            }
        }
        if (mode == "packed")
            Program.Require(scheduler.HighWaterCompute is > 1 and <= 4, "Unexpected packed CPU usage.");
        Program.Require(loader.Budget.ActiveSessions == 0 && loader.Budget.ReservedBytes == 0 &&
            scheduler.ActiveCompute == 0 && scheduler.QueuedOperations == 0, "Leaked document session or worker.");
    }

    private sealed class FullTrace(JevEmbedSpec spec, int rows) : IJevEmbedTrace
    {
        internal bool SawFinal { get; private set; }
        internal CancellationTokenSource? CancelAfterFirstLayer { get; set; }
        public void Tokens(ReadOnlySpan<int> ids, bool truncated, int originalTotal) { }
        public void Hidden(int index, ReadOnlySpan<float> hidden)
        {
            if (index == 1) CancelAfterFirstLayer?.Cancel();
            if (index == spec.Layers) SawFinal = hidden.Length == rows * spec.Hidden;
        }
    }
}
