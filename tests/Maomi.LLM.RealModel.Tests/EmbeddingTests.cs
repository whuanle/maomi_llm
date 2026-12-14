using Maomi.LLM.Runtime.Models.Jev;
using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Models.Embedding.MiniLM;
using System.Runtime.Intrinsics.X86;
using System.Text.Json.Serialization;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Formats.Gguf;

namespace Maomi.LLM.RealModel.Tests;

internal static class EmbeddingTests
{
    private const string ModelSha = "a479633e1b70d61f6cecc720542e0e7aeaa4c7dae021c526a7be855223d6b62f";
    private static void Require(bool condition, string message) { if (!condition) throw new InvalidDataException(message); }
    internal static void Run(RealAssetContext context)
    {
        Dictionary<string, Dictionary<string, float[]>> f32Baseline = new(StringComparer.Ordinal);
        foreach (var precision in new[] { ("f32",91317984L,ModelSha), ("f16",45953920L,"23a31aeead48266a291984c18d4131aed3f921faea97c70926c7721e2a034cf2"), ("q8_0",24689536L,"aa31bceecfaa67751d132597a36c3e7b019f2d7e766490d00f0c960bf1343281") })
            RunPrecision(context, precision.Item1, precision.Item2, precision.Item3, f32Baseline);
    }
    private static void RunPrecision(RealAssetContext context, string precision, long bytes, string sha, Dictionary<string, Dictionary<string, float[]>> f32Baseline)
    {
        bool exact = precision == "f32";
        string path = context.Model($"gguf/minilm-l6-v2-{precision}.gguf");
        RealAssetContext.VerifyFile(path, bytes, sha);
        var reference = RealAssetContext.ReadJson(context.Asset("embedding/reference.json"), EmbeddingJsonContext.Default.EmbeddingReference);
        var manifest = RealAssetContext.ReadJson(context.Asset("embedding/reference-binary/manifest.json"), AssetJsonContext.Default.ArrayEntryArray);
        Require(reference.Records.Length == 31, "Expected all31 frozen records.");
        Dictionary<string, ArrayEntry> arrays = manifest.ToDictionary(x => x.Name, StringComparer.Ordinal);
        float[] F32(string key) { var e = arrays[key]; int size = ReferenceArrays.ValidateShape(e.Path, e.Dtype, e.Shape, e.Bytes); Require(e.Dtype == "<f4", $"Expected F32 {key}"); return ReferenceArrays.ReadF32(context.Asset(e.Path), size, e.Sha256); }
        long[] I64(string key) { var e = arrays[key]; int size = ReferenceArrays.ValidateShape(e.Path, e.Dtype, e.Shape, e.Bytes); Require(e.Dtype == "<i8", $"Expected I64 {key}"); return ReferenceArrays.ReadInt64(context.Asset(e.Path), size, e.Sha256); }
        List<CpuKernelOptions> modes = [new() { Mode = CpuKernelMode.Scalar, Fma = FmaMode.Disabled }, new()];
        if (Avx2.IsSupported) { modes.Add(new() { Mode = CpuKernelMode.Avx2, Fma = FmaMode.Disabled }); if (Fma.IsSupported) modes.Add(new() { Mode = CpuKernelMode.Avx2, Fma = FmaMode.Required }); }
        foreach (var mode in modes)
        {
            ModelLoader loader = ModuleComposition.CreateLoader(Options(mode));
            using LoadedModel model = loader.Load(path);
            Require(model.Descriptor.GetJevProfile() is null, "BERT exposed JEV profile.");
            ExpectEngine(() => _ = model.GetJevProfile(), EngineError.UnsupportedProfile);
            ExpectEngine(() => model.CreateJevSession(), EngineError.UnsupportedProfile);
            Require(loader.Budget.ActiveSessions == 0, "Wrong-kind factory consumed slot.");
            CheckTokenizer(context, model);
            if (mode.Mode == CpuKernelMode.Scalar) { CheckProfile(context, model); if (precision == "q8_0") CheckQuantizationFile(context, path); }
            Trace trace = new() { EnforceHidden = exact };
            using MiniLmEmbeddingSession session = MiniLmEmbeddingSession.Create(model, trace: trace);
            double maxVector = 0, minCosine = 1, minRuntimeF32Cosine = 1, maxHidden = 0;
            string modeKey = $"{mode.Mode}/{mode.Fma}";
            Dictionary<string, float[]> vectors = new(StringComparer.Ordinal);
            foreach (var record in reference.Records)
            {
                trace.ExpectedIds = I64(record.Key + ".ids"); trace.ExpectedHidden = F32(record.Key + ".hidden"); trace.MaximumError = 0;
                Require(record.Ids.Select(x => (long)x).SequenceEqual(trace.ExpectedIds), $"JSON/raw ID mismatch {record.Key}");
                Require(I64(record.Key + ".mask").All(x => x == 1), $"Frozen unpadded mask {record.Key}");
                Require(I64(record.Key + ".types").All(x => x == 0), $"Frozen type IDs {record.Key}");
                trace.LayerExpected = record.Text == "hello world" ? Enumerable.Range(-1, 7).Select(l => F32(l < 0 ? "numpy.embeddings" : $"numpy.layer.{l}")).ToArray() : null;
                EmbeddingResult actual = session.Run(record.Text);
                Require(actual.TokenCount == record.Ids.Length, $"TokenCount {record.Key}");
                Require(actual.Truncated == (record.Ids.Length == 256), $"Truncated flag for frozen reference {record.Key}");
                var expected = F32(record.Key + ".vector");
                float[] vector = actual.Vector.ToArray();
                double error = MaxError(vector, expected); double cosine = Cosine(vector, expected);
                Require(exact ? error <= 1e-4 && cosine >= .99999 : cosine >= (precision == "f16" ? .999 : .995), $"{precision} Vector {record.Key}: error={error:R}, cosine={cosine:R}");
                if (!exact)
                {
                    double runtimeCosine = Cosine(vector, f32Baseline[modeKey][record.Key]);
                    Require(runtimeCosine >= (precision == "f16" ? .999 : .995), $"{precision} actual F32 cosine {record.Key}={runtimeCosine:R}");
                    minRuntimeF32Cosine = Math.Min(minRuntimeF32Cosine, runtimeCosine);
                }
                maxVector = Math.Max(maxVector, error); minCosine = Math.Min(minCosine, cosine); maxHidden = Math.Max(maxHidden, trace.MaximumError);
                vectors.Add(record.Key, vector);
                if (record.Text == "hello world") context.Output.WriteLine($"embedding {precision} first-vector requested={mode.Mode}/{mode.Fma} actual={model.Kernels.Mode}/FMA={model.Kernels.UsesFma}; hello layers={string.Join(',', trace.LayerErrors.Select(x => x.ToString("R")))}; vector_max_abs={error:R}; cosine={cosine:R}");
            }
            int[] hits = new int[3]; int rankingChanges = 0;
            for (int query = 0; query < 12; query++)
            {
                float[] q = vectors[$"query_{query}"];
                var scores = Enumerable.Range(0, 12).Select(doc => Cosine(q, vectors[$"doc_{doc}"])).ToArray();
                int[] ranking = Enumerable.Range(0, 12).OrderByDescending(i => scores[i]).ThenBy(i => i).ToArray();
                double[] expected = reference.Metrics.AllCosine[query];
                Require(expected.Length == 12 && expected.All(double.IsFinite), "Invalid cosine matrix oracle.");
                int[] expectedRanking = Enumerable.Range(0, 12).OrderByDescending(i => expected[i]).ThenBy(i => i).ToArray();
                if (!ranking.SequenceEqual(expectedRanking)) rankingChanges++;
                context.Output.WriteLine($"ranking precision={precision} mode={mode.Mode}/{mode.Fma} query={query} actual={string.Join(',', ranking)} frozen={string.Join(',', expectedRanking)} cosine={string.Join(',', scores.Select(x => x.ToString("R")))}");
                if (exact) { Require(ranking.SequenceEqual(expectedRanking), $"Full ranking changed for query{query}: {string.Join(',', ranking)} vs {string.Join(',', expectedRanking)}"); Require(ranking[0] == reference.Metrics.Top1[query], $"Top1 changed query{query}"); }
                foreach (int k in new[] { 1, 3, 5 }) if (ranking.Take(k).Contains(query)) hits[k == 1 ? 0 : k == 3 ? 1 : 2]++;
            }
            if (exact) Require(hits.All(x => x == 12), "Retrieval recall changed.");
            else Require(1 - hits[0] / 12.0 <= (precision == "f16" ? 0 : .05), $"{precision} Recall@1 drop exceeds frozen gate.");
            if (exact) f32Baseline.Add(modeKey, vectors);
            context.Output.WriteLine($"PASS embedding precision={precision} requested={mode.Mode}/{mode.Fma} actual={model.Kernels.Mode}/FMA={model.Kernels.UsesFma} records=31 vectors=11904 max_component_abs={maxVector:R} min_cosine={minCosine:R} min_runtime_f32_cosine={minRuntimeF32Cosine:R} max_hidden_abs={maxHidden:R} queries=12 full_rankings=12 ranking_changes={rankingChanges} Recall@1/@3/@5={string.Join('/', hits.Select(x => x / 12.0))}");
            context.Output.WriteLine($"embedding memory model_reserved={model.ControlledBytes} worker_scratch_payload={BertBuffers.CapacityBytes} legacy_session_estimate={model.Descriptor.EstimatedSessionWorkspaceBytes} transient_operation_allowance={new MiniLmEmbeddingProgram(model).OperationStateBytes} idle_ledger_after_run={loader.Budget.ReservedBytes}");
            session.Dispose(); model.Dispose(); Require(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0, "Quality run leaked reservation.");
        }
        Lifecycle(context, path);
        MiniLmInferenceTests.Run(context, path);
        context.Output.WriteLine($"PASS embedding precision={precision} all modes={modes.Count}; original records31/mode; independent tokenizer cases12/mode; lifecycle gates passed; no OS/RSS/performance claim");
    }
    private static EngineOptions Options(CpuKernelOptions? kernels = null) => new() { MaxControlledBytes = 512L * 1024 * 1024, CpuKernels = kernels ?? new() };
    private static void CheckTokenizer(RealAssetContext context, LoadedModel model)
    {
        var golden = RealAssetContext.ReadJson(Path.Combine(AppContext.BaseDirectory, "EmbeddingTokenizerGoldens.json"), EmbeddingJsonContext.Default.TokenizerGolden);
        Require(golden.Records.Length == 12, "Independent tokenizer cases missing.");
        RealAssetContext.VerifyFile(context.Model("embedding/tokenizer.json"), new FileInfo(context.Model("embedding/tokenizer.json")).Length, golden.SourceSha256);
        Span<int> ids = stackalloc int[256];
        foreach (var r in golden.Records)
        {
            int count=0; bool truncated=false;
            using(var lease=model.AcquireSessionLease(MiniLmEmbeddingRuntime.Instance)) lease.WithConstants(static (constants,s)=> { s.Count=constants.Tokenizer.Encode(s.Text,s.Ids,false,out s.Truncated,default); },new TokenState(r.Text,ids,ref count,ref truncated));
            Require(ids[..count].SequenceEqual(r.Ids) && truncated == r.Truncated, $"Independent tokenizer IDs/truncation {r.Name}: {string.Join(',', ids[..count].ToArray())}");
            Require(r.Pieces.SequenceEqual(r.Ids.Select(i => (string)((BertProfile)model.Descriptor.ValidatedProfile!).VocabularyItems[i].Value)), $"Independent token pieces {r.Name}");
            if (r.Truncated) ExpectEngine(() => Encode(model, r.Text, true), EngineError.InputLimitExceeded);
            else Require(Encode(model, r.Text, true) == r.Ids.Length, $"Strict nontruncated {r.Name}");
        }
        foreach (string input in new[] { "\ud800", "\udc00", string.Join(' ', Enumerable.Repeat("hello", 255)) + "\ud800" }) Expect<ArgumentException>(() => Encode(model, input));
        ExpectEngine(() => Encode(model, new string('x', 65537)), EngineError.InputLimitExceeded);
        ExpectEngine(() => Encode(model, new string('中', 21846)), EngineError.InputLimitExceeded);
        Require(Encode(model, new string('x', 65536)) == 3, "UTF8 boundary 65536 failed.");
    }
    private static void CheckProfile(RealAssetContext context, LoadedModel model)
    {
        var original = model.Descriptor.Document!; int cases = 0;
        void Check(Dictionary<string, GgufValue> metadata, GgufTensorInfo[] tensors, EngineError expected)
        {
            var document = new GgufDocument(metadata, tensors, [], original.DataOffset, original.KnownWeightBytes, original.Alignment, original.AccountedMetadataBytes);
            List<CapabilityIssue> issues = [];
            Require(ModuleComposition.ValidateBert(document, issues, default) is null && issues.Any(i => i.Code == expected), $"Profile corruption not rejected as {expected}"); cases++;
        }
        foreach (string key in new[] { "maomi.profile", "maomi.source_sha256", "maomi.bert_config", "maomi.tokenizer_rules", "maomi.tensor_map", "maomi.integer_constants", "maomi.pooling", "maomi.max_tokens", "tokenizer.ggml.model", "tokenizer.ggml.tokens", "tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id", "tokenizer.ggml.padding_token_id", "tokenizer.ggml.unknown_token_id" })
        {
            var missing = original.Metadata.ToDictionary(); missing.Remove(key); Check(missing, original.Tensors.ToArray(), EngineError.InvalidModelSchema);
            var wrongType = original.Metadata.ToDictionary(); wrongType[key] = new(GgufValueType.Bool, true); Check(wrongType, original.Tensors.ToArray(), EngineError.InvalidModelSchema);
        }
        foreach (string profile in new[] { "unknown", "maomi.minilm-l6-v2.q4_0.v1", "maomi.minilm-l6-v2.f32.v2" })
        { var m = original.Metadata.ToDictionary(); m["maomi.profile"] = new(GgufValueType.String, profile); Check(m, original.Tensors.ToArray(), EngineError.UnsupportedProfile); }
        var version = original.Metadata.ToDictionary(); version["maomi.schema_version"] = new(GgufValueType.UInt32, 2U); Check(version, original.Tensors.ToArray(), EngineError.UnsupportedProfile);
        foreach (int slot in new[] { 0, 4, 16, 100, 101, 102 })
        {
            var tensors = original.Tensors.ToArray(); var t = tensors[slot];
            tensors[slot] = new(t.Name, t.Dimensions.ToArray(), t.Type == 1 ? 0U : 1U, t.RelativeOffset, t.ElementCount, t.ByteLength, t.DirectoryOffset);
            Check(original.Metadata.ToDictionary(), tensors, EngineError.InvalidModelSchema);
        }
        Check(original.Metadata.ToDictionary(), original.Tensors.Take(102).ToArray(), EngineError.InvalidModelSchema);
        var vocabulary = original.Metadata.ToDictionary(); var token = (string)original.Metadata["maomi.bert_config"].Value;
        vocabulary["maomi.bert_config"] = new(GgufValueType.String, token.Replace("1e-12", "1e-05", StringComparison.Ordinal));
        Check(vocabulary, original.Tensors.ToArray(), EngineError.InvalidModelSchema);
        string precision = (string)original.Metadata["maomi.profile"].Value;
        if (precision != BertProfile.Profile)
        {
            foreach (string key in new[] { "maomi.schema_version", "maomi.storage_policy" })
            { var missing = original.Metadata.ToDictionary(); missing.Remove(key); Check(missing, original.Tensors.ToArray(), EngineError.InvalidModelSchema); }
            var wrongPolicy = original.Metadata.ToDictionary(); wrongPolicy["maomi.storage_policy"] = new(GgufValueType.String,"all-f32"); Check(wrongPolicy, original.Tensors.ToArray(), EngineError.InvalidModelSchema);
        }
        if (precision == BertProfile.Q8Profile)
        {
            var missing = original.Metadata.ToDictionary(); missing.Remove("general.quantization_version"); Check(missing, original.Tensors.ToArray(), EngineError.InvalidModelSchema);
            var wrong = original.Metadata.ToDictionary(); wrong["general.quantization_version"] = new(GgufValueType.UInt32, 1U); Check(wrong, original.Tensors.ToArray(), EngineError.UnsupportedQuantizationVersion);
        }
        context.Output.WriteLine($"PASS embedding profile exact frozen metadata and tensor rejections={cases}; unknown profile/version stays UnsupportedProfile");
    }
    private static int Encode(LoadedModel model,string value,bool strict=false) {
        Span<int> ids=stackalloc int[256]; int count=0; bool truncated=false;
        using(var lease=model.AcquireSessionLease(MiniLmEmbeddingRuntime.Instance)) lease.WithConstants((constants,s)=>s.Count=constants.Tokenizer.Encode(s.Text,s.Ids,strict,out s.Truncated,default),new TokenState(value,ids,ref count,ref truncated)); return count;
    }
    private ref struct TokenState(string text,Span<int> ids,ref int count,ref bool truncated) { internal string Text=text; internal Span<int> Ids=ids; internal ref int Count=ref count; internal ref bool Truncated=ref truncated; }
    private static void CheckQuantizationFile(RealAssetContext context, string path)
    {
        // Dev-only isolated corruption. Preserve every supplied model byte.
        byte[] bytes = File.ReadAllBytes(path);
        byte[] key = System.Text.Encoding.UTF8.GetBytes("general.quantization_version");
        int offset = bytes.AsSpan().IndexOf(key);
        Require(offset >= 0, "Q8 quantization metadata missing.");
        Require(System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(offset + key.Length)) == (uint)GgufValueType.UInt32, "Q8 quantization metadata type changed.");
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(offset + key.Length + 4), 1U);
        string temporary = Path.Combine(Path.GetTempPath(), $"maomi-minilm-q8-corrupt-{Guid.NewGuid():N}.gguf");
        try
        {
            File.WriteAllBytes(temporary, bytes);
            ModelLoader loader = ModuleComposition.CreateLoader(Options());
            var descriptor = loader.Inspect(temporary);
            Require(descriptor.Capability.Compute == SupportStatus.Unsupported && descriptor.Capability.Issues.Any(i => i.Code == EngineError.UnsupportedQuantizationVersion), "Corrupt Q8 version capability was executable.");
            ExpectEngine(() => loader.Load(temporary), EngineError.UnsupportedQuantizationVersion);
            Require(loader.Budget.ReservedBytes == 0, "Wrong quantization version reserved bytes.");
        }
        finally { File.Delete(temporary); }
        context.Output.WriteLine("PASS Q8 actual-file UInt32 version1 rejected UnsupportedQuantizationVersion through ModelLoader inspect/load; ledger0");
    }
    private static void Lifecycle(RealAssetContext context, string path)
    {
        ModelLoader tooSmall = ModuleComposition.CreateLoader(new() { MaxControlledBytes = new FileInfo(path).Length - 1 }); ExpectEngine(() => tooSmall.Load(path), EngineError.BudgetExceeded); Require(tooSmall.Budget.ReservedBytes == 0, "Small budget failure leak.");
        ModelLoader loader = ModuleComposition.CreateLoader(Options()); using LoadedModel model = loader.Load(path); long baseline = loader.Budget.ReservedBytes;
        // Temporary failures now occur inside Core execution, not a lease-owned arena constructor.
        using (var allocationFailure = MiniLmEmbeddingSession.Create(model, checkpoint: new ActionCheckpoint(c =>
            { if (c == EmbeddingCheckpoint.BeforePublish) throw new OutOfMemoryException("injected operation failure"); })))
        {
            ExpectEngine(() => allocationFailure.Run("hello"), EngineError.BudgetExceeded);
            Require(allocationFailure.Snapshot.Revision == 0 && !allocationFailure.Snapshot.Busy, "Operation OOM committed or retained writer.");
        }
        Require(loader.Budget.ActiveSessions == 0 && loader.Budget.ReservedBytes == baseline, "Operation OOM leaked slot/reservation.");
        using (CancellationTokenSource cancelled = new())
        {
            Expect<OperationCanceledException>(() => MiniLmEmbeddingSession.Create(model, checkpoint: new ActionCheckpoint(c => { if (c == EmbeddingCheckpoint.Constructing) cancelled.Cancel(); }), constructionToken: cancelled.Token));
            Require(loader.Budget.ActiveSessions == 0 && loader.Budget.ReservedBytes == baseline, "Constructor cancellation leaked slot/reservation.");
        }
        using MiniLmEmbeddingSession session = model.CreateMiniLmEmbeddingSession();
        model.CpuScheduler.Execute(_ => Expect<InvalidOperationException>(() => session.Run("nested CPU callback")));
        EmbeddingResult retained = session.Run("hello world"); float[] snapshot = retained.Vector.ToArray();
        session.Run("different sentence"); Require(retained.Vector.SequenceEqual(snapshot), "Result snapshot changed after Run.");
        Expect<NotSupportedException>(() => ((IList<float>)retained.Vector)[0] = 1);
        using (CancellationTokenSource cancelled = new()) { cancelled.Cancel(); var ex = Expect<OperationCanceledException>(() => session.Run("hello", cancelled.Token)); Require(ex.CancellationToken == cancelled.Token, "Cancellation token changed."); }
        using (CancellationTokenSource cancelled = new())
        {
            var hook = new ActionCheckpoint(c => { if (c == EmbeddingCheckpoint.BeforePublish) cancelled.Cancel(); });
            using MiniLmEmbeddingSession cancelSession = MiniLmEmbeddingSession.Create(model, checkpoint: hook);
            Expect<OperationCanceledException>(() => cancelSession.Run("hello", cancelled.Token));
            Require(cancelSession.Run("hello").Vector.Count == 384, "Cancellation retry failed.");
        }
        using (var arrived = new ManualResetEventSlim()) using (var release = new ManualResetEventSlim())
        {
            bool enabled = true;
            using MiniLmEmbeddingSession gated = MiniLmEmbeddingSession.Create(model, checkpoint: new ActionCheckpoint(c => { if (enabled && c == EmbeddingCheckpoint.BeforePublish) { arrived.Set(); if (!release.Wait(TimeSpan.FromSeconds(30))) throw new TimeoutException("Embedding checkpoint timeout"); } }));
            Task<EmbeddingResult> active = Task.Run(() => gated.Run("hello"));
            try { Require(arrived.Wait(TimeSpan.FromSeconds(30)), "Run checkpoint not reached."); ExpectEngine(() => gated.Run("racing"), EngineError.SessionBusy); }
            finally { enabled = false; release.Set(); }
            Require(active.GetAwaiter().GetResult().Vector.Count == 384, "Active run failed.");
        }
        using (var entered = new ManualResetEventSlim()) using (var released = new ManualResetEventSlim())
        using (CancellationTokenSource queuedCancel = new())
        using (MiniLmEmbeddingSession queuedSession = model.CreateMiniLmEmbeddingSession())
        {
            Task holder = Task.Run(() => model.CpuScheduler.Execute(_ => { entered.Set(); if (!released.Wait(TimeSpan.FromSeconds(30))) throw new TimeoutException("CPU gate timeout"); }));
            Require(entered.Wait(TimeSpan.FromSeconds(30)), "CPU gate not entered.");
            Task<EmbeddingResult> queued = Task.Run(() => queuedSession.Run("hello", queuedCancel.Token));
            try
            {
                Require(SpinWait.SpinUntil(() => model.CpuScheduler.QueuedOperations == 1, TimeSpan.FromSeconds(30)), "Inference did not enter shared CPU queue.");
                queuedCancel.Cancel(); Expect<OperationCanceledException>(() => queued.GetAwaiter().GetResult());
                Require(model.CpuScheduler.ActiveCompute == 1 && model.CpuScheduler.QueuedOperations == 0, "Queued cancel permit leak.");
            }
            finally { released.Set(); holder.GetAwaiter().GetResult(); }
            Require(queuedSession.Run("hello").Vector.Count == 384, "Queue cancellation retry failed.");
        }
        using (var entered = new ManualResetEventSlim()) using (var release = new ManualResetEventSlim()) using (var disposing = new ManualResetEventSlim())
        {
            var gated = MiniLmEmbeddingSession.Create(model, checkpoint: new ActionCheckpoint(c => { if (c == EmbeddingCheckpoint.BeforePublish) { entered.Set(); if (!release.Wait(TimeSpan.FromSeconds(30))) throw new TimeoutException("Dispose gate timeout"); } }));
            Task<EmbeddingResult> active = Task.Run(() => gated.Run("hello"));
            Require(entered.Wait(TimeSpan.FromSeconds(30)), "Dispose gate not reached.");
            Task dispose = Task.Run(() => { disposing.Set(); gated.Dispose(); });
            try
            {
                Require(disposing.Wait(TimeSpan.FromSeconds(30)), "Dispose not scheduled.");
                bool closed = SpinWait.SpinUntil(() =>
                {
                    try { gated.Run("after close"); return false; }
                    catch (EngineException e) { if (e.Code == EngineError.Disposed) return true; Require(e.Code == EngineError.SessionBusy, "Unexpected disposal race error."); return false; }
                }, TimeSpan.FromSeconds(30));
                Require(closed && !dispose.IsCompleted, "Dispose did not close and wait for active inference.");
            }
            finally { release.Set(); }
            // Closing races successful completion until Core's cancellation decision. Either terminal
            // outcome must be owned and joined; deterministic cancellation is checked in production task tests.
            try { Require(active.GetAwaiter().GetResult().Vector.Count == 384, "Closing corrupted result."); }
            catch (OperationCanceledException) { }
            dispose.GetAwaiter().GetResult();
        }
        // Core explicitly rejects synchronous self-close to avoid joining the executing worker.
        MiniLmEmbeddingSession? reentrant = null;
        reentrant = MiniLmEmbeddingSession.Create(model, checkpoint: new ActionCheckpoint(c => { if (c == EmbeddingCheckpoint.BeforePublish) reentrant!.Dispose(); }));
        Expect<InvalidOperationException>(() => reentrant.Run("hello"));
        Require(reentrant.Snapshot.Revision == 0, "Self-close failure committed.");
        reentrant.Dispose();
        ExpectEngine(() => reentrant.Run("after"), EngineError.Disposed);
        using (MiniLmEmbeddingSession measured = model.CreateMiniLmEmbeddingSession())
        {
            measured.Run("hello world"); long before = GC.GetTotalAllocatedBytes(true); EmbeddingResult result = measured.Run("hello world"); long allocated = GC.GetTotalAllocatedBytes(true) - before;
            context.Output.WriteLine($"embedding managed_run_allocated_bytes={allocated} result_vector_payload_bytes={384 * 4} result_snapshot_count={result.Vector.Count}; managed allocations separate from controlled ledger");
        }
        string maximum = string.Join(' ', Enumerable.Repeat("hello",255));
        using (MiniLmEmbeddingSession measured = model.CreateMiniLmEmbeddingSession())
        {
            long before = GC.GetTotalAllocatedBytes(true); var result = measured.Run(maximum); long allocated = GC.GetTotalAllocatedBytes(true) - before;
            Require(result.TokenCount == 256 && result.Truncated, "Maximum result truncation contract failed.");
            context.Output.WriteLine($"embedding maxT256 managed_run_allocated_bytes={allocated}; result_vector_payload_bytes={384 * 4}; idle ledger={loader.Budget.ReservedBytes}");
        }
        using (MiniLmEmbeddingSession strict = model.CreateMiniLmEmbeddingSession(new() { RejectTruncation = true }))
        {
            ExpectEngine(() => strict.Run(maximum), EngineError.InputLimitExceeded);
            Require(strict.Run("hello").TokenCount == 3, "Strict rejection did not recover operation gate.");
        }
        ModelLoader oneSlot = ModuleComposition.CreateLoader(Options() with { MaxSessions = 1 });
        using (LoadedModel oneModel = oneSlot.Load(path))
        {
            using var admitted = oneModel.CreateMiniLmEmbeddingSession(); long reserved = oneSlot.Budget.ReservedBytes;
            ExpectEngine(() => oneModel.CreateMiniLmEmbeddingSession(), EngineError.BudgetExceeded);
            Require(oneSlot.Budget.ActiveSessions == 1 && oneSlot.Budget.ReservedBytes == reserved, "Slot refusal changed ledger.");
        }
        Require(oneSlot.Budget.ReservedBytes == 0 && oneSlot.Budget.ActiveSessions == 0, "Slot test leaked.");
        // Scratch is admitted at execution. Leave one byte less than task + scratch requires;
        // the lightweight session must succeed, then execution must reject and fully roll back.
        ModelLoader tight = ModuleComposition.CreateLoader(Options());
        using (LoadedModel tightModel = tight.Load(path))
        {
            using var admitted = tightModel.CreateMiniLmEmbeddingSession();
            long idle = tight.Budget.ReservedBytes;
            long taskBytes = 2048 + new MiniLmEmbeddingProgram(tightModel).OperationStateBytes + 24 + "hello".Length * 2;
            using (var competing = tight.Budget.Reserve(tight.Budget.CapacityBytes - idle - taskBytes - BertBuffers.CapacityBytes - 128 + 1))
            {
                long reserved = tight.Budget.ReservedBytes;
                ExpectEngine(() => admitted.Run("hello"), EngineError.BudgetExceeded);
                Require(tight.Budget.ActiveSessions == 1 && tight.Budget.ReservedBytes == reserved && admitted.Snapshot.Revision == 0 && !admitted.Snapshot.Busy,
                    "Execution workspace refusal leaked allowance/writer or committed.");
            }
            Require(admitted.Run("hello").TokenCount == 3, "Workspace refusal did not recover.");
        }
        Require(tight.Budget.ReservedBytes == 0 && tight.Budget.ActiveSessions == 0, "Workspace refusal leaked model/session reservation.");
        model.Dispose(); ExpectEngine(() => model.CreateMiniLmEmbeddingSession(), EngineError.ModelClosing);
        Require(session.Run("hello world").Vector.SequenceEqual(snapshot), "Existing session failed after model close.");
        session.Dispose(); Require(retained.Vector.SequenceEqual(snapshot), "Snapshot invalidated by dispose.");
        Require(loader.Budget.ActiveSessions == 0 && loader.Budget.ReservedBytes == 0 && model.MappingDisposeCount == 1, "Final arena/slot/model reservation leak.");
        context.Output.WriteLine("PASS embedding lifecycle: default-budget rejection, operation OOM/construction cancel rollback, owned readonly result, pre/final cancellation and retry, SessionBusy, queued cancellation/retry, cancelling close/self-close rejection, maxT256 and strict sessions, session/byte admission rollback, closing model, final ledger0");
    }
    private static T Expect<T>(Action action) where T : Exception { try { action(); } catch (T ex) { return ex; } throw new InvalidDataException($"Expected {typeof(T).Name}"); }
    private static void ExpectEngine(Action action, EngineError error) { var actual = Expect<EngineException>(action); Require(actual.Code == error, $"Expected {error}, actual {actual.Code}"); }
    private static double MaxError(ReadOnlySpan<float> actual, ReadOnlySpan<float> expected)
    {
        Require(actual.Length == expected.Length, "Numeric shape mismatch."); double max = 0;
        for (int i = 0; i < actual.Length; i++) { Require(float.IsFinite(actual[i]) && float.IsFinite(expected[i]), $"Nonfinite numeric value {i}"); max = Math.Max(max, Math.Abs((double)actual[i] - expected[i])); }
        Require(double.IsFinite(max), "Nonfinite error."); return max;
    }
    private static double Cosine(ReadOnlySpan<float> left, ReadOnlySpan<float> right)
    {
        Require(left.Length == right.Length, "Cosine shape mismatch."); double dot = 0, a = 0, b = 0;
        for (int i = 0; i < left.Length; i++) { Require(float.IsFinite(left[i]) && float.IsFinite(right[i]), "Nonfinite cosine input"); dot += (double)left[i] * right[i]; a += (double)left[i] * left[i]; b += (double)right[i] * right[i]; }
        double value = dot / Math.Sqrt(a * b); Require(double.IsFinite(value), "Nonfinite cosine."); return value;
    }
    private sealed class Trace : IEmbeddingTrace
    {
        internal long[] ExpectedIds = []; internal float[] ExpectedHidden = []; internal float[][]? LayerExpected;
        internal double MaximumError; internal double[] LayerErrors = new double[7]; internal bool EnforceHidden = true;
        public void Tokens(ReadOnlySpan<int> ids, bool truncated) => Require(ids.ToArray().Select(x => (long)x).SequenceEqual(ExpectedIds), "Runtime token IDs differ from independent raw IDs.");
        public void Hidden(int layer, ReadOnlySpan<float> hidden)
        {
            if (layer == 5) { double e = MaxError(hidden, ExpectedHidden); MaximumError = Math.Max(MaximumError, e); if (EnforceHidden) Require(e <= .001, $"Final hidden max_abs={e:R}"); }
            if (LayerExpected is not null) { double e = MaxError(hidden, LayerExpected[layer + 1]); LayerErrors[layer + 1] = e; if (EnforceHidden) Require(e <= .001, $"Independent NumPy layer{layer} max_abs={e:R}"); }
        }
    }
    private sealed class ActionCheckpoint(Action<EmbeddingCheckpoint> action) : IEmbeddingCheckpoint { public void Visit(EmbeddingCheckpoint c) => action(c); }
}

internal sealed class EmbeddingReference { public EmbeddingRecord[] Records { get; set; } = []; public EmbeddingMetrics Metrics { get; set; } = new(); }
internal sealed class EmbeddingRecord { public string Key { get; set; } = ""; public string Text { get; set; } = ""; public int[] Ids { get; set; } = []; }
internal sealed class EmbeddingMetrics { public int[] Top1 { get; set; } = []; public double[][] AllCosine { get; set; } = []; }
internal sealed class TokenizerGolden { public string SourceSha256 { get; set; } = ""; public TokenizerRecord[] Records { get; set; } = []; }
internal sealed class TokenizerRecord { public string Name { get; set; } = ""; public string Text { get; set; } = ""; public int[] Ids { get; set; } = []; public string[] Pieces { get; set; } = []; public bool Truncated { get; set; } }
[JsonSourceGenerationOptions(PropertyNamingPolicy = JsonKnownNamingPolicy.SnakeCaseLower, MaxDepth = 64, GenerationMode = JsonSourceGenerationMode.Metadata)]
[JsonSerializable(typeof(EmbeddingReference))]
[JsonSerializable(typeof(TokenizerGolden))]
internal partial class EmbeddingJsonContext : JsonSerializerContext;

