using System.Runtime.InteropServices;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Translation.M2M100;

static partial class Suite
{
    internal static void RunNetwork(string modelsRoot, string referenceRoot, bool parallel, bool packed)
    {
        var indexBytes = File.ReadAllBytes(Path.Combine(referenceRoot, "index.json"));
        Check.Equal(IndexSha256, Digest(indexBytes), "reference index SHA-256");
        using var index = JsonDocument.Parse(indexBytes);
        var files = index.RootElement.GetProperty("files");
        foreach (var file in files.EnumerateObject()) VerifyReference(files, referenceRoot, file.Name);
        Check.Equal(53, files.EnumerateObject().Count(), "frozen reference files");
        Console.WriteLine($"Verified 53 files from frozen reference index SHA-256={IndexSha256}");
        foreach (var (profile, sha, depth) in new[] { ("m2m100-418m", LargeSha256, 12), ("small100", SmallSha256, 3) })
        {
            using var fixtureFile = JsonDocument.Parse(File.ReadAllBytes(VerifyReference(files, referenceRoot, profile + "/fixture.json")));
            var fixture = fixtureFile.RootElement;
            var trace = new NumericTrace(fixture, profile, files, referenceRoot);
            var loader = CreateLoader(sha, maxSessions: 1, permits: parallel ? 4 : 1, packed: packed);
            using var model = loader.Load(Path.Combine(modelsRoot, profile, "maomi-m2m100-f32", "model.safetensors"));
            Console.WriteLine($"Loaded {profile} SHA-256={sha}, kernels={model.Kernels.Mode}, FMA={model.Kernels.UsesFma}");
            var request = new M2M100TranslationRequest(Text(fixture, "source"), Text(fixture, "source_language"), Text(fixture, "target_language"));
            Check.Throws<ArgumentOutOfRangeException>(() => model.CreateM2M100TranslationSession(new() { RetainedKvBlocks = -1 }),
                "negative KV retention rejected before session admission");
            var program = new M2M100TranslationProgram(model);
            Check.Equal(0, program.RetainedKvBlocks, "default KV retention");
            Check.Equal((profile == "small100" ? 44L : 80L) * 1024 * 1024, program.OperationStateBytes, "operation allowance");
            Console.WriteLine($"workspace_bytes={program.WorkspaceBytes} operation_state_bytes={program.OperationStateBytes}");
            M2M100TranslationResult result;
            using (var session = M2M100TranslationSession.Create(model, new(), trace))
            {
                result = session.Run(request);
                Check.Equal(result.GeneratedTokenCount, session.Snapshot.CachedTokenCount, "committed cache count");
            }
            var expected = Ids(fixture, "generate_ids");
            Check.Sequence(expected, result.TokenIds, "stock greedy generation");
            Check.Sequence(Ids(fixture, "manual_cached_ids"), result.TokenIds, "manual cached generation");
            Check.Sequence(expected.Skip(1), result.GeneratedTokenIds, "sampled IDs");
            Check.Sequence(expected.SkipLast(1), trace.Cache!, "actual Core forwarded input IDs");
            Check.Equal(Ids(fixture, "input_ids").Length, result.SourceTokenCount, "source count");
            Check.Equal(expected.Length - 1, result.GeneratedTokenCount, "sample count");
            Check.Equal(Text(fixture, "output"), result.Text, "complete decoded text");
            Check.Equal(false, result.ForcedEos, "natural EOS");
            trace.CheckComplete(depth, result.GeneratedTokenCount);
            if (parallel && model.Kernels.Mode == Maomi.LLM.Runtime.Execution.CpuKernelMode.Avx2)
                Check.Equal(true, loader.CpuScheduler.HighWaterCompute is > 1 and <= 4, "parallel execution within CPU budget");
            Check.Equal(0, loader.CpuScheduler.ActiveCompute, "helpers joined");
            Console.WriteLine($"PASS {profile} checkpoints={trace.Count} ids=[{string.Join(',', result.TokenIds)}] text={result.Text}");

            using (var one = model.CreateM2M100TranslationSession(new() { MaxNewTokens = 1, RetainedKvBlocks = 1 }))
            {
                var limited = one.Run(request);
                Check.Sequence(new[] { 2, 2 }, limited.TokenIds, "EOS takes priority over language at max=1");
                Check.Equal(true, limited.ReachedTokenLimit && limited.ForcedEos, "forced limit flag");
                Check.Sequence(limited.TokenIds, one.Run(request).TokenIds, "independent generation after KV reuse");
                Check.Equal(1, one.Snapshot.CachedTokenCount, "short translation caches start token");
            }
            using (var two = model.CreateM2M100TranslationSession(new() { MaxNewTokens = 2, RetainedKvBlocks = 1 }))
            {
                var limited = two.Run(request);
                Check.Sequence(new[] { 2, expected[1], 2 }, limited.TokenIds, "first output followed by forced EOS");
                Check.Equal(true, limited.ReachedTokenLimit && limited.ForcedEos, "two-step limit");
                Check.Equal(2, two.Snapshot.CachedTokenCount, "both decoder inputs cached");
                Check.Sequence(limited.TokenIds, two.Run(request).TokenIds, "forced sequence after KV reuse");
            }
            var alternate = request with { Source = "Good morning!" };
            M2M100TranslationResult other;
            using (var fresh = model.CreateM2M100TranslationSession()) other = fresh.Run(alternate);
            using (var reused = model.CreateM2M100TranslationSession(new() { RetainedKvBlocks = 1 }))
            {
                Check.Sequence(expected, reused.Run(request).TokenIds, "natural generation before reuse");
                Check.Sequence(other.TokenIds, reused.Run(alternate).TokenIds, "different source after reset");
                Check.Throws<OperationCanceledException>(() => reused.Run(request, new CancellationToken(true)),
                    "cancel before reuse");
                Check.Sequence(expected, reused.Run(request).TokenIds, "natural generation after cancellation");
            }
            CheckSynchronousShutdown(model, loader);
            model.Dispose();
            Check.Equal(0L, loader.Budget.ReservedBytes, "all model/runtime/session resources reclaimed");
            CheckResultSnapshots(result, expected, Text(fixture, "output"));
            Console.WriteLine($"PASS {profile} maxNewTokens=1,2 and zero final reserved bytes");
        }
    }

    private static void CheckResultSnapshots(M2M100TranslationResult result, int[] expected, string expectedText)
    {
        // Exercise public casts after every model/session/runtime/operation owner is gone.
        // An Array.AsReadOnly wrapper exposes the owned array through ICollection.SyncRoot.
        TryPublicMutation(result.TokenIds);
        TryPublicMutation(result.GeneratedTokenIds);
        Check.Sequence(expected, result.TokenIds, "immutable complete token snapshot after owner disposal");
        Check.Sequence(expected.Skip(1), result.GeneratedTokenIds, "immutable sampled token snapshot after owner disposal");
        Check.Equal(expectedText, result.Text, "retained text after owner disposal");
        Check.Throws<ArgumentOutOfRangeException>(() => _ = result.GeneratedTokenIds[-1], "sample range hides start token");
        Check.Throws<ArgumentOutOfRangeException>(() => _ = result.TokenIds[result.TokenIds.Count], "token upper bound");
        Check.Equal(expected[^1], result.GeneratedTokenIds[^1], "sample range final token");
        Console.WriteLine("PASS both public token views resist mutation and survive disposal of all owners");

        static void TryPublicMutation(IReadOnlyList<int> ids)
        {
            if (ids is System.Collections.ICollection collection && collection.SyncRoot is int[] backing)
                backing[^1] = -99;
            if (ids is IList<int> mutable)
                Check.Throws<NotSupportedException>(() => mutable[0] = -99, "generic list mutation refused");
            if (ids is System.Collections.IList legacy)
                Check.Throws<NotSupportedException>(() => legacy[0] = -99, "non-generic list mutation refused");
        }
    }

    private sealed class NumericTrace : IM2M100Trace
    {
        private readonly Dictionary<string, float[]> _references = new(StringComparer.Ordinal);
        private readonly HashSet<string> _observed = new(StringComparer.Ordinal);
        private readonly List<(M2M100Checkpoint Checkpoint, int Index)> _stages = new();
        private readonly int[] _source;
        private readonly float _gate;
        private float[]? _secondCachedLogits;
        internal int[]? Cache;
        public bool CaptureValues => true;
        internal int Count => _observed.Count;

        internal NumericTrace(JsonElement fixture, string profile, JsonElement files, string referenceRoot)
        {
            _source = Ids(fixture, "input_ids");
            _gate = fixture.GetProperty("numeric_max_abs_gate").GetSingle();
            Check.Equal(.003f, _gate, "frozen maximum absolute error");
            foreach (var check in fixture.GetProperty("checkpoints").EnumerateObject())
            {
                string path = VerifyReference(files, referenceRoot, profile + "/" + Text(check.Value, "file"));
                var bytes = File.ReadAllBytes(path);
                Check.Equal(Text(check.Value, "sha256"), Digest(bytes), check.Name + " fixture hash");
                _references.Add(check.Name, MemoryMarshal.Cast<byte, float>(bytes).ToArray());
            }
            Check.Equal(19, _references.Count, "frozen checkpoint count");
        }
        public void Values(string name, ReadOnlySpan<float> values)
        {
            var expected = _references[name];
            Check.Equal(true, _observed.Add(name), name + " observed once");
            Check.Equal(expected.Length, values.Length, name + " shape");
            float error = MaxAbsoluteDifference(values, expected);
            string digest = Digest(MemoryMarshal.AsBytes(values));
            Console.WriteLine($"  {name} elements={values.Length} max_abs={error:G9} native_sha256={digest}");
            Check.Equal(true, error <= _gate, name + " exceeds frozen max absolute error");
            if (name == "decoder-second-logits")
            {
                _secondCachedLogits = values.ToArray();
                float diff = MaxAbsoluteDifference(values, _references["decoder-second-full-prefix-logits"]);
                Console.WriteLine($"  native cached vs frozen full prefix max_abs={diff:G9}");
                Check.Equal(true, diff <= _gate, "cached second logits vs frozen full prefix");
            }
            if (name == "decoder-second-full-prefix-logits")
            {
                var cached = _secondCachedLogits ?? throw new InvalidOperationException("Missing cached second logits.");
                float difference = MaxAbsoluteDifference(values, cached);
                Console.WriteLine($"  native cached vs native full prefix max_abs={difference:G9}");
                Check.Equal(true, difference <= _gate, "native second-step cached/full-prefix divergence");
            }
        }

        private static float MaxAbsoluteDifference(ReadOnlySpan<float> actual, ReadOnlySpan<float> expected)
        {
            Check.Equal(expected.Length, actual.Length, "compared buffer length");
            float maximum = 0;
            for (int i = 0; i < actual.Length; i++)
            {
                if (!float.IsFinite(actual[i]) || !float.IsFinite(expected[i]))
                    throw new InvalidOperationException($"Nonfinite checkpoint value at index {i}.");
                maximum = Math.Max(maximum, Math.Abs(actual[i] - expected[i]));
            }
            return maximum;
        }
        public void Tokens(ReadOnlySpan<int> ids) => Check.Sequence(_source, ids.ToArray(), "input IDs");
        public void CachedInputs(ReadOnlySpan<int> ids) => Cache = ids.ToArray();
        public void Checkpoint(M2M100Checkpoint checkpoint, int index) => _stages.Add((checkpoint, index));

        internal void CheckComplete(int depth, int generated)
        {
            Check.Equal(_references.Count, _observed.Count, "all frozen checkpoints");
            var expected = new List<(M2M100Checkpoint, int)> { (M2M100Checkpoint.BeforeEncoder, 0) };
            for (int i = 0; i < 12; i++) expected.Add((M2M100Checkpoint.EncoderLayer, i));
            expected.Add((M2M100Checkpoint.AfterEncoder, 0));
            for (int step = 1; step <= generated; step++)
            {
                for (int i = 0; i < depth; i++) expected.Add((M2M100Checkpoint.DecoderLayer, i));
                expected.Add((M2M100Checkpoint.AfterDecoder, step));
            }
            expected.Add((M2M100Checkpoint.BeforePublish, generated));
            expected.Add((M2M100Checkpoint.Disposed, 0));
            Check.Sequence(expected, _stages, "operation stages");
        }
    }
}
