using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Translation.Hunyuan;
using Maomi.LLM.Runtime.State;

static partial class Suite
{
    // Focused final-source contract checks, to avoid repeating already frozen numerical/corpus work.
    internal static void NetworkContracts(string export, string references, string evidence)
    {
        if (Directory.Exists(evidence)) throw new IOException("Use a fresh evidence directory.");
        Directory.CreateDirectory(evidence);
        using var index = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(references, "index.json")));
        Check.Equal("61392f8783cd0f464f0be5cadc8da3f750108b41887c2b7c63bfabae734fbec5", FileDigest(Path.Combine(references, "index.json")), "focused frozen index");
        foreach (var entry in index.RootElement.GetProperty("payloads").EnumerateObject()) VerifyFile(Path.Combine(references, entry.Name), entry.Value);
        foreach (var entry in index.RootElement.GetProperty("externalInputsAndTools").EnumerateObject()) VerifyFile(entry.Name, entry.Value);
        using var output = new StreamWriter(Path.Combine(evidence, "outputs.jsonl")) { AutoFlush = true };
        var loader = Loader(HunyuanProfile.ModelDigest);
        using var model = loader.Load(Path.Combine(export, "model.safetensors"));
        SamplerContract();
        Check.Throws<ArgumentOutOfRangeException>(() => new HunyuanTranslationProgram(model, new() { MaxNewTokens = 0 }), "zero generation cap");
        Check.Throws<ArgumentOutOfRangeException>(() => new HunyuanTranslationProgram(model, new() { MaxNewTokens = 161 }), "generation cap above160");
        using (var runtime = new RuntimeOwner(model.CreateInferenceRuntime(new() { StreamBufferCapacity = 32 })))
        {
            var program = new HunyuanTranslationProgram(model, new() { MaxNewTokens = 1 });
            var noCache = runtime.Value.CreateSession(model, HunyuanTranslationRuntime.Adapter, program);
            try
            {
                var result = noCache.Submit(new("Hello")).Completion.GetAwaiter().GetResult();
                Check.Equal(InferenceTaskStatus.Failed, result.Status, "missing Core KV fails closed");
                Check.Equal(EngineError.UnsupportedProfile, result.Error!.Code!.Value, "missing cache code");
            }
            finally { noCache.DisposeAsync().AsTask().GetAwaiter().GetResult(); }
            var manual = runtime.Value.CreateSession(model, HunyuanTranslationRuntime.Adapter, program, new()
            { KvCacheLayout = new(32, 4, 128, 512, KvCacheElementType.Float32) });
            try
            {
                var one = Completed(manual.Submit(new("Hello, world!")));
                var snapshot = manual.Snapshot;
                Check.Equal(28, snapshot.CachedTokenCount, "manual real Core cache");
                var refused = manual.Submit(new("different")).Completion.GetAwaiter().GetResult();
                Check.Equal(InferenceTaskStatus.Failed, refused.Status, "nonempty independent context refused");
                Check.Equal(snapshot.CachedTokenCount, manual.Snapshot.CachedTokenCount, "manual refusal preserves committed cache");
                Check.Equal(snapshot.Revision, manual.Snapshot.Revision, "manual refusal preserves revision");
                Check.Throws<ArgumentOutOfRangeException>(() => manual.ResetSession(-1), "invalid block count");
                Check.Equal(snapshot.Revision, manual.Snapshot.Revision, "invalid reset leaves revision unchanged");
                manual.ResetSession(2);
                Check.Equal(0, manual.Snapshot.CachedTokenCount, "manual idle explicit reset");
                Check.True(snapshot.SequenceId != manual.Snapshot.SequenceId, "retained blocks start an independent sequence");
                Check.Equal(snapshot.Revision + 1, manual.Snapshot.Revision, "revision advances on reset");
                Check.Sequence(one.TokenIds, Completed(manual.Submit(new("Hello, world!"))).TokenIds, "fresh generation on reused blocks");
                manual.ResetSession();
                WriteResult(output, "manual-core", one);
            }
            finally { manual.DisposeAsync().AsTask().GetAwaiter().GetResult(); }
            var streamSession = runtime.Value.CreateHunyuanTranslationSession(model, new() { MaxNewTokens = 3 });
            try
            {
                var task = streamSession.Submit(new("Hello, world!"), new() { Streaming = true });
                var events = new List<InferenceEvent>();
                var consume = Task.Run(async () => { await foreach (var item in task.Events) events.Add(item); });
                var result = Completed(task); consume.WaitAsync(TimeSpan.FromMinutes(2)).GetAwaiter().GetResult();
                Check.Sequence(new[] { 17687, 270, HunyuanProfile.EndId }, result.GeneratedTokenIds, "incremental + forced last input");
                Check.Equal(4, events.Count, "three actual Core yielded deltas + terminal");
                for (int i = 0; i < 3; i++)
                {
                    Check.True(!events[i].IsTerminal, "Core nonterminal yield event");
                    Check.Equal(result.GeneratedTokenIds[i].ToString(System.Globalization.CultureInfo.InvariantCulture), events[i].Delta!, "yield delta");
                    Check.Equal(task.TaskId, events[i].TaskId, "actual Core task identity");
                }
                Check.True(events[^1].IsTerminal, "Core terminal event");
                Check.Equal(30, streamSession.Snapshot.CachedTokenCount, "prompt + two forwarded generated inputs");
                WriteResult(output, "stream-three-fragments", result);
            }
            finally { streamSession.DisposeAsync().AsTask().GetAwaiter().GetResult(); }
        }
        using (var session = model.CreateHunyuanTranslationSession(new() { MaxNewTokens = 5 }))
        {
            var result = session.Run(new("Hello, world!"));
            Check.Equal(HunyuanProfile.EndId, result.GeneratedTokenIds[^1], "natural last EOS");
            Check.True(result.ForcedEos && result.ReachedTokenLimit, "limit processor reported even when unforced choice also EOS");
            Check.Equal("你好，世界！", result.Text, "limit matches natural translation text");
            WriteResult(output, "forced-even-natural-eos", result);
        }
        Console.WriteLine("PASS sampler sign/distinct/tie/nonfinite, limits, manual empty-context/cache preconditions, actual Core yield events and forced-natural-EOS flag");
        NetworkLifecycle(model, output);
        NetworkSync(model);
        model.Dispose(); Check.Equal(0L, loader.Budget.ReservedBytes, "final contract run budget reclaimed");
        Console.WriteLine("PASS final-source contract suite and zero controlled resources");
    }
    private static void SamplerContract()
    {
        float[] values = new float[HunyuanProfile.VocabularySize]; Array.Fill(values, -100f);
        values[1] = 1.04f; values[2] = 1f;
        Check.Equal(2, HunyuanTranslationProgram.Select(values, new[] { 1, 1 }, default), "positive penalty changes greedy result");
        Check.Equal(1.04f / 1.05f, values[1], "distinct repeated positive penalized exactly once");
        Array.Fill(values, -100f); values[1] = -1f; values[2] = -1.04f;
        Check.Equal(2, HunyuanTranslationProgram.Select(values, new[] { 1, 1 }, default), "negative penalty changes greedy result");
        Check.Equal(-1.05f, values[1], "distinct negative penalized once");
        Array.Fill(values, -100f); values[7] = values[9] = 3f;
        Check.Equal(7, HunyuanTranslationProgram.Select(values, [], default), "lowest ID tie");
        values[1000] = float.NaN;
        Check.Throws<ArithmeticException>(() => HunyuanTranslationProgram.Select(values, [], default), "nonfinite rejected outside winner");
    }
}
