using System.Buffers.Binary;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Translation.Hunyuan;
using Maomi.LLM.Runtime.Memory;

try
{
    if (args is ["--projection-benchmark"])
    {
        Suite.MeasureProjections();
        return 0;
    }
    if (args is ["--batch", var root])
    {
        await Suite.CheckBatch(root);
        return 0;
    }
    if (args is ["--q4-weights" or "--q6-weights" or "--q8-weights", var weightsFile])
    {
        Suite.CheckQuantizedWeights(weightsFile, args[0] switch { "--q4-weights" => 12u, "--q6-weights" => 14u, _ => 8u });
        return 0;
    }
    if (args is ["--quant-file", var quantized])
    {
        Suite.CheckQuantizedFile(quantized, "maomihunyuan");
        return 0;
    }
    if (args is ["--quant"])
    {
        Suite.CheckQuantizedProjections();
        return 0;
    }
    if (args is ["--parallel"])
    {
        Suite.CheckParallelProjection();
        return 0;
    }
    if (args is ["--workspace"])
    {
        var b = new HunyuanBuffers(new byte[HunyuanBuffers.Bytes]);
        const int n = HunyuanBuffers.Rows;
        var gate = b.FeedForward(n, false);
        var up = b.FeedForward(n, true);
        Check.True(!gate.Overlaps(up) && !gate.Overlaps(b.Projected(n)), "gate input must survive down projection");
        Check.True(!b.Hidden(HunyuanHidden.Attended, n).Overlaps(b.Projected(n)), "attention projection input");
        Check.True(!up.Overlaps(b.Tile) && !b.CachedValues(HunyuanBuffers.CacheRows).Overlaps(b.Tile), "projection fallback");
        Check.True(!b.Logits.Overlaps(b.Hidden(HunyuanHidden.Normalized, n)) && !b.Logits.Overlaps(b.Tile), "vocabulary projection");
        Check.True(!b.Scores.Overlaps(b.CachedValues(HunyuanBuffers.CacheRows)) && !b.Scores.Overlaps(b.Tile[HunyuanBuffers.CacheRows..]),
            "attention scores fit in the inactive projection tile");
        Check.Equal(35192832, HunyuanBuffers.Bytes, "bounded scratch");
        Check.True(!b.BatchLogits(3).Overlaps(b.Hidden(HunyuanHidden.Normalized, 3)) &&
            !b.BatchLogits(3).Overlaps(b.Tile), "batched output does not overlap final norm or scratch");
        Console.WriteLine("PASS Hunyuan maximum workspace layout");
        return 0;
    }
    if (args.Length == 6 && args[0] == "acceptance-capacity")
    {
        Suite.AcceptanceCapacity(Path.GetFullPath(args[1]), Path.GetFullPath(args[2]), Path.GetFullPath(args[3]), Path.GetFullPath(args[4]), args[5]);
        return 0;
    }
    if (args.Length == 4 && args[0].StartsWith("acceptance-", StringComparison.Ordinal))
    {
        Suite.Acceptance(args[0], Path.GetFullPath(args[1]), Path.GetFullPath(args[2]), Path.GetFullPath(args[3]));
        return 0;
    }
    if (args.Length == 4 && args[0] == "network-contracts")
    {
        Suite.NetworkContracts(Path.GetFullPath(args[1]), Path.GetFullPath(args[2]), Path.GetFullPath(args[3]));
        return 0;
    }
    if (args.Length == 4 && args[0] is "network" or "network-parallel")
    {
        Suite.Network(Path.GetFullPath(args[1]), Path.GetFullPath(args[2]), Path.GetFullPath(args[3]), args[0] == "network-parallel");
        return 0;
    }
    if (args.Length == 3 && args[0] == "numeric")
    {
        Suite.NumericConfig(Path.GetFullPath(args[1]), Path.GetFullPath(args[2]));
        return 0;
    }
    if (args.Length != 4) throw new ArgumentException("Supply export directory, frozen reference directory, unique tokenizer evidence directory and source differential JSON.");
    Suite.Run(Path.GetFullPath(args[0]), Path.GetFullPath(args[1]), Path.GetFullPath(args[2]), Path.GetFullPath(args[3]));
    return 0;
}
catch (Exception error)
{
    Console.Error.WriteLine(error);
    return 1;
}

static partial class Suite
{
    internal static void Run(string export, string references, string evidence, string differentialPath)
    {
        Directory.CreateDirectory(evidence);
        byte[] indexBytes = File.ReadAllBytes(Path.Combine(references, "index.json"));
        Check.Equal("61392f8783cd0f464f0be5cadc8da3f750108b41887c2b7c63bfabae734fbec5", Digest(indexBytes), "reference index");
        using var index = JsonDocument.Parse(indexBytes);
        foreach (var entry in index.RootElement.GetProperty("payloads").EnumerateObject())
            VerifyFile(Path.Combine(references, entry.Name), entry.Value);
        Console.WriteLine("PASS immutable index and every indexed reference payload");
        using var manifest = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(export, "export-manifest.json")));
        Check.Equal(HunyuanProfile.ManifestDigest, FileDigest(Path.Combine(export, "export-manifest.json")), "export manifest");
        foreach (var file in manifest.RootElement.GetProperty("sourceFiles").EnumerateArray())
            VerifyFile(Path.Combine(Directory.GetParent(export)!.FullName, Text(file, "file")), file);
        foreach (var entry in index.RootElement.GetProperty("externalInputsAndTools").EnumerateObject())
            VerifyFile(entry.Name, entry.Value);
        Console.WriteLine("PASS pinned source files, catalog, qualified tools and provenance hashes");
        ConfigTests(export);
        using var golden = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(references, "tokenizer-golden.json")));
        using var boundaries = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(references, "tokenizer-boundaries.json")));
        using var predictions = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(references, "predictions.json")));
        byte[] differentialBytes = File.ReadAllBytes(differentialPath);
        Check.Equal("207a6f9d9ea39eba6b4bf31c1d83b84a8333124bc115e91560162c97a9e19ab3", Digest(differentialBytes), "new source differential fixture SHA");
        using var differential = JsonDocument.Parse(differentialBytes);
        string modelPath = Path.Combine(export, "model.safetensors");
        var loader = Loader(HunyuanProfile.ModelDigest);
        using var owner = loader.Load(modelPath);
        Check.Equal(3592507893UL, owner.Descriptor.FileBytes!.Value, "export bytes");
        Check.Equal("maomihunyuan", owner.Descriptor.Architecture, "architecture");
        Check.Equal("hy-mt3-1.8b", owner.Descriptor.Profile, "profile identity");
        Check.Equal(HunyuanProfile.ConstantAllowance, owner.Descriptor.EstimatedConstantBytes!.Value, "constant allowance");
        Check.Equal(360, owner.Descriptor.Tensors.Count, "tensor count");
        Check.True(!owner.Descriptor.Tensors.Any(t => t.Name == "lm_head.weight"), "no duplicated tied head");
        Console.WriteLine($"PASS loaded exact BF16 export {HunyuanProfile.ModelDigest}, 360 tensors");
        using var lease = owner.AcquireSessionLease(HunyuanTranslationRuntime.Instance);
        HunyuanProfile profile = lease.Profile;
        Check.Equal(0UL, profile.SessionWorkspaceBytes, "foundation workspace");
        CompareManifest(profile, manifest.RootElement.GetProperty("tensors"));
        lease.WithConstants(static (constants, state) =>
        {
            Check.Equal(672 * 128, constants.Cos.Length, "cos table length");
            Check.Equal(672 * 128, constants.Sin.Length, "sin table length");
            Check.Equal(64, constants.InvFrequency.Length, "inv frequency length");
            Check.Equal(1f, constants.Cos[0], "RoPE row zero cos");
            Check.Equal(0f, constants.Sin[0], "RoPE row zero sin");
            Goldens(constants.Tokenizer, state.Golden);
            Boundaries(constants.Tokenizer, state.Boundaries);
            Predictions(constants.Tokenizer, state.Predictions);
            Differential(constants.Tokenizer, state.Differential);
            InvalidInputs(constants.Tokenizer);
        }, (Golden: golden.RootElement, Boundaries: boundaries.RootElement, Predictions: predictions.RootElement, Differential: differential.RootElement));
        WeakReference constantsReference = CaptureConstants(lease);
        owner.Dispose();
        Check.Equal(owner.ControlledBytes, loader.Budget.ReservedBytes, "lease retains model after owner close");
        Check.ThrowsEngine(EngineError.ModelClosing, () => owner.AcquireSessionLease(HunyuanTranslationRuntime.Instance), "closed owner");
        lease.WithConstants(static (constants, _) => Check.Equal("Hello", constants.Tokenizer.Decode(constants.Tokenizer.Encode("Hello")), "lease after owner close"), 0);
        lease.Dispose();
        Check.ThrowsEngine(EngineError.Disposed, () => lease.WithConstants(static (_, _) => { }, 0), "closed lease");
        Check.Equal(0L, loader.Budget.ReservedBytes, "reclaimed resident bytes");
        Check.Equal(0, loader.Budget.ActiveSessions, "reclaimed sessions");
        GC.Collect(); GC.WaitForPendingFinalizers(); GC.Collect();
        // The Core owner may retain the disposed constants shell; every owned large field must be null.
        if (constantsReference.Target is HunyuanConstants disposed)
        {
            Check.Throws<ObjectDisposedException>(() => _ = disposed.Tokenizer, "disposed tokenizer access");
            foreach (var field in typeof(HunyuanConstants).GetFields(BindingFlags.Instance | BindingFlags.NonPublic))
                Check.True(field.GetValue(disposed) is null, "disposed constants releases " + field.Name);
        }
        foreach (var field in typeof(HunyuanProfile).GetFields(BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.DeclaredOnly))
            Check.True(field.FieldType == typeof(Dictionary<string, int>), "profile retains only small slot metadata: " + field.Name);
        Console.WriteLine("PASS model/lease/constants lifetime, descriptor metadata and final zero accounting");
        Admission(modelPath);
        Schemas(export, evidence);
        NumericConfig(export, evidence);
        Console.WriteLine("PASS Task 2 tokenizer foundation; neural inference is not implemented");
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static WeakReference CaptureConstants(ModelLease<HunyuanProfile, HunyuanConstants> lease)
    {
        var box = new StrongBox<WeakReference?>();
        lease.WithConstants(static (constants, holder) => holder.Value = new WeakReference(constants), box);
        return box.Value!;
    }

    private static void CompareManifest(HunyuanProfile profile, JsonElement tensors)
    {
        ulong elements = 0;
        foreach (var spec in tensors.EnumerateObject())
        {
            var tensor = profile.Tensors[profile.Slot(spec.Name)];
            Check.Equal(Text(spec.Value, "dtype"), tensor.SourceDtype, "dtype " + spec.Name);
            Check.Equal(spec.Value.GetProperty("bytes").GetUInt64(), tensor.ByteLength!.Value, "bytes " + spec.Name);
            Check.Sequence(spec.Value.GetProperty("shape").EnumerateArray().Select(x => x.GetUInt64()).Reverse(), tensor.Dimensions, "Core shape " + spec.Name);
            if (tensor.SourceDtype == "BF16") elements += tensor.Dimensions.Aggregate(1UL, (a, b) => a * b);
        }
        Check.Equal(HunyuanProfile.NeuralParameterCount, elements, "unique BF16 parameters");
    }

    private static void Goldens(HunyuanTokenizer tokenizer, JsonElement golden)
    {
        int count = 0;
        foreach (var row in golden.GetProperty("cases").EnumerateArray())
        {
            string source = Text(row, "source"), label = "codec " + count++;
            Check.Equal(Text(row, "normalized"), tokenizer.Normalize(source), label + " identity normalizer");
            int[] ids = tokenizer.Encode(source);
            Check.Sequence(Ids(row, "sourceIds"), ids, label + " source IDs");
            Check.Sequence(row.GetProperty("tokens").EnumerateArray().Select(x => x.GetString()!), ids.Select(tokenizer.Token), label + " tokens");
            Check.Equal(Text(row, "decoded"), tokenizer.Decode(ids), label + " decoded");
            CompareInput(tokenizer, row, label);
            ComparePieces(tokenizer.PreTokenize(source), row.GetProperty("rawPretokenized"), label + " raw pretokenization");
            HunyuanSegment[] segments = tokenizer.Segments(source);
            var wanted = row.GetProperty("segments");
            Check.Equal(wanted.GetArrayLength(), segments.Length, label + " added/ordinary segment count");
            for (int i = 0; i < segments.Length; i++)
            {
                var actual = segments[i]; var expected = wanted[i];
                Check.Equal(Text(expected, "text"), actual.Text, label + " segment text");
                Check.Equal(expected.GetProperty("offsets")[0].GetInt32(), actual.Start, label + " segment scalar start");
                Check.Equal(expected.GetProperty("offsets")[1].GetInt32(), actual.End, label + " segment scalar end");
                if (Text(expected, "kind") == "added") Check.Equal(expected.GetProperty("id").GetInt32(), actual.AddedId!.Value, label + " added id");
                else ComparePieces(actual.Pieces, expected.GetProperty("pretokenized"), label + " ordinary split");
            }
        }
        int decodes = 0;
        foreach (var row in golden.GetProperty("decodeCases").EnumerateArray())
        {
            int[] ids = Ids(row, "ids");
            Check.Equal(Text(row, "skipSpecial"), tokenizer.Decode(ids), "decode skip " + decodes);
            Check.Equal(Text(row, "keepSpecial"), tokenizer.Decode(ids, false), "decode keep " + decodes++);
        }
        int added = 0;
        foreach (var row in golden.GetProperty("addedTokens").EnumerateArray())
        {
            var actual = tokenizer.AddedTokens[added++];
            Check.Equal(row.GetProperty("id").GetInt32(), actual.Id, "added id");
            Check.Equal(Text(row, "content"), actual.Content, "added content");
            Check.Equal(row.GetProperty("special").GetBoolean(), actual.Special, "actual special flag");
            Check.Equal(row.GetProperty("normalized").GetBoolean(), actual.Normalized, "normalized flag");
            Check.Equal(row.GetProperty("single_word").GetBoolean(), actual.SingleWord, "single_word flag");
            Check.Equal(row.GetProperty("lstrip").GetBoolean(), actual.LeftStrip, "lstrip flag");
            Check.Equal(row.GetProperty("rstrip").GetBoolean(), actual.RightStrip, "rstrip flag");
        }
        Check.Equal(818, added, "added inventory");
        Check.Equal(803, tokenizer.AddedTokens.Count(t => t.Special), "true specials");
        Check.Sequence(golden.GetProperty("singleByteIds").EnumerateArray().Select(x => x.ValueKind == JsonValueKind.Null ? -1 : x.GetInt32()), tokenizer.SingleByteIds, "256 nullable byte IDs");
        Check.Equal(18, count, "full codec cases");
        Check.Equal(1079, decodes, "decode cases");
        Console.WriteLine($"PASS {count} full codec/source/prompt/scalar split cases, {decodes} skip+keep decodes, {added} flags, 256 byte IDs");
    }

    private static void ComparePieces(HunyuanPiece[] actual, JsonElement expected, string label)
    {
        Check.Equal(expected.GetArrayLength(), actual.Length, label + " count");
        for (int i = 0; i < actual.Length; i++)
        {
            Check.Equal(expected[i][0].GetString()!, actual[i].Value, label + " bytes " + i);
            Check.Equal(expected[i][1][0].GetInt32(), actual[i].Start, label + " start " + i);
            Check.Equal(expected[i][1][1].GetInt32(), actual[i].End, label + " end " + i);
        }
    }

    private static void CompareInput(HunyuanTokenizer tokenizer, JsonElement row, string label)
    {
        var actual = tokenizer.EncodeInput(Text(row, "source"), Text(row, "sourceLanguage"), Text(row, "targetLanguage"));
        Check.Equal(Text(row, "prompt"), actual.Prompt, label + " rendered prompt");
        Check.Sequence(Ids(row, "sourceIds"), actual.SourceIds, label + " independent raw source IDs");
        Check.Sequence(Ids(row, "promptIds"), actual.PromptIds, label + " whole prompt IDs");
        Check.Equal(Ids(row, "sourceIds").Length, actual.SourceTokenCount, label + " sourceTokenCount");
        Check.Equal(Ids(row, "promptIds").Length, actual.InputCount, label + " inputCount");
    }

    private static void Boundaries(HunyuanTokenizer tokenizer, JsonElement boundary)
    {
        int targets = 0, literals = 0;
        foreach (var row in boundary.GetProperty("languages").EnumerateArray()) CompareInput(tokenizer, row, "language " + targets++);
        foreach (var row in boundary.GetProperty("addedLiteralRecognition").EnumerateArray())
        {
            string value = Text(row, "value");
            Check.Sequence(Ids(row, "standalone"), tokenizer.Encode(value), "standalone literal " + literals);
            Check.Sequence(Ids(row, "adjacent"), tokenizer.Encode("A" + value + value + "B"), "adjacent literal " + literals++);
        }
        CompareInput(tokenizer, boundary.GetProperty("maxPrompt"), "exact 512 formatted prompt");
        var max = boundary.GetProperty("maxPrompt");
        Check.ThrowsEngine(EngineError.InputLimitExceeded,
            () => tokenizer.EncodeInput(Text(max, "source") + " x", Text(max, "sourceLanguage"), Text(max, "targetLanguage")), "513 prompt rejection");
        var raw = boundary.GetProperty("maxRawBytes");
        string limit = string.Concat(Enumerable.Repeat(Text(raw, "repeat"), raw.GetProperty("count").GetInt32()));
        var encoded = tokenizer.EncodeInput(limit, "en", "zh");
        Check.Sequence(Ids(raw, "sourceIds"), encoded.SourceIds, "65536 raw bytes");
        Check.Sequence(Ids(raw, "promptIds"), encoded.PromptIds, "raw cap prompt IDs");
        Check.ThrowsEngine(EngineError.InputLimitExceeded, () => tokenizer.EncodeInput(limit + "\r", "en", "zh"), "65537 raw bytes");
        Check.Equal(102, targets, "target count");
        Check.Equal(818, literals, "literal count");
        Console.WriteLine("PASS 102 target names, 818 standalone/adjacent literals, exact 512/513 and 65536/65537 bounds");
    }

    private static void Predictions(HunyuanTokenizer tokenizer, JsonElement predictions)
    {
        int count = 0;
        foreach (string key in new[] { "translations", "multilingualParityOnly" })
            foreach (var row in predictions.GetProperty(key).EnumerateArray())
            {
                CompareInput(tokenizer, row, "frozen request " + count);
                count++;
            }
        Check.Equal(60, count, "all frozen requests");
        Console.WriteLine("PASS 60 frozen standalone source IDs and full rendered prompt IDs (no inference claim)");
    }

    private static void Differential(HunyuanTokenizer tokenizer, JsonElement differential)
    {
        Check.Equal("7acb83f5b89136597e0d14b788d82917bf2870df94575bf77e12731c4e49c4df", Text(differential, "nativeModuleSha256"), "qualified differential module");
        Check.Equal("2c776c1ea7804dbbfee3a08a054b55970fd3956a4c9882481dfb2662eead7edf", Text(differential, "backendSha256"), "qualified differential backend");
        int count = 0;
        foreach (var row in differential.GetProperty("cases").EnumerateArray())
        {
            string source = Text(row, "source"), label = "differential " + count++;
            int[] ids = tokenizer.Encode(source);
            Check.Sequence(Ids(row, "sourceIds"), ids, label + " IDs");
            Check.Equal(Text(row, "decoded"), tokenizer.Decode(ids), label + " decode");
            ComparePieces(tokenizer.PreTokenize(source), row.GetProperty("rawPretokenized"), label + " raw splits");
            var actual = tokenizer.Segments(source);
            var expected = row.GetProperty("segments");
            Check.Equal(expected.GetArrayLength(), actual.Length, label + " segments");
            for (int i = 0; i < actual.Length; i++)
            {
                Check.Equal(Text(expected[i], "text"), actual[i].Text, label + " segment text " + i);
                Check.Equal(expected[i].GetProperty("offsets")[0].GetInt32(), actual[i].Start, label + " segment start " + i);
                Check.Equal(expected[i].GetProperty("offsets")[1].GetInt32(), actual[i].End, label + " segment end " + i);
                if (Text(expected[i], "kind") == "added")
                    Check.Equal(expected[i].GetProperty("id").GetInt32(), actual[i].AddedId!.Value, label + " added ID " + i);
                else ComparePieces(actual[i].Pieces, expected[i].GetProperty("pretokenized"), label + " ordinary " + i);
            }
        }
        Check.Equal(580, count, "bounded source differential count");
        Console.WriteLine("PASS 580 authenticated fixed-seed Python/tokenizers differential cases: IDs, decode, raw splits and added/ordinary scalar boundaries");
    }

    private static void InvalidInputs(HunyuanTokenizer tokenizer)
    {
        foreach (string text in new[] { "\ud800", "\udfff", "a\ud800z", "\udfff\ud800" })
        {
            Check.Throws<ArgumentException>(() => tokenizer.Encode(text), "strict Unicode");
            Check.Throws<ArgumentException>(() => tokenizer.EncodeInput(text, "en", "zh"), "strict prompt Unicode");
        }
        foreach (string language in new[] { "EN", "zh-tr", "", "en-US", "xx" })
        {
            Check.ThrowsEngine(EngineError.UnsupportedProfile, () => tokenizer.EncodeInput("Hello", language, "zh"), "source language");
            Check.ThrowsEngine(EngineError.UnsupportedProfile, () => tokenizer.EncodeInput("Hello", "en", language), "target language");
        }
        using var canceled = new CancellationTokenSource(); canceled.Cancel();
        foreach (string text in new[] { "", "Hello" })
        {
            Check.Throws<OperationCanceledException>(() => tokenizer.Encode(text, canceled.Token), "canceled encoder");
            Check.Throws<OperationCanceledException>(() => tokenizer.Normalize(text, canceled.Token), "canceled normalizer");
            Check.Throws<OperationCanceledException>(() => tokenizer.PreTokenize(text, canceled.Token), "canceled pretokenizer");
            Check.Throws<OperationCanceledException>(() => tokenizer.Segments(text, canceled.Token), "canceled added recognition");
            Check.Throws<OperationCanceledException>(() => tokenizer.EncodeInput(text, "en", "zh", canceled.Token), "canceled prompt");
        }
        Check.Throws<OperationCanceledException>(() => tokenizer.Decode([], ct: canceled.Token), "canceled empty decoder");
        Check.Throws<OperationCanceledException>(() => tokenizer.Decode([0], ct: canceled.Token), "canceled decoder");
        Check.Throws<ArgumentOutOfRangeException>(() => tokenizer.Decode([-1]), "negative decode ID");
        Check.Throws<ArgumentOutOfRangeException>(() => tokenizer.Decode([120818]), "large decode ID");
        Check.Equal("A\r\nB\rC", tokenizer.Normalize("A\r\nB\rC"), "CR remains in identity normalization");
        Check.Equal("A\nBC", tokenizer.Decode(tokenizer.Encode("A\r\nB\rC")), "CR disappears only in BPE");
        Check.Equal(0, tokenizer.Encode(new string('\r', 65536)).Length, "raw bound precedes disappearing CR");
        Check.True(tokenizer.Encode(string.Concat(Enumerable.Repeat(" x", 600))).Length > 512, "standalone source has no artificial 512 ID cap");
        Check.Throws<OperationCanceledException>(() => new HunyuanTokenizer(ReadOnlyMemory<byte>.Empty, ReadOnlyMemory<byte>.Empty, ReadOnlyMemory<byte>.Empty, canceled.Token), "canceled tokenizer parsing before empty JSON");
        Check.ThrowsEngine(EngineError.InputLimitExceeded, () => tokenizer.Encode(new string('é', 32769)), "UTF8 vs UTF16 bound");
        Console.WriteLine("PASS invalid Unicode, case-sensitive source+target languages, UTF8 bounds and canceled empty/nonempty paths");
    }

    private static void ConfigTests(string export)
    {
        byte[] bytes = File.ReadAllBytes(Path.Combine(export, "config.json"));
        HunyuanProfile.ValidateConfig(bytes, default);
        var original = JsonNode.Parse(bytes)!.AsObject();
        HunyuanProfile.ValidateConfig(Encoding.UTF8.GetBytes(original.ToJsonString()), default);
        foreach (var (name, value) in new (string, JsonNode?)[]
        {
            ("use_cla", JsonValue.Create(true)), ("use_qk_norm", JsonValue.Create(false)),
            ("attention_bias", JsonValue.Create(true)), ("mlp_bias", JsonValue.Create(true)),
            ("tie_word_embeddings", JsonValue.Create(false)), ("hidden_size", JsonValue.Create(2049)),
            ("num_key_value_heads", JsonValue.Create(16)), ("torch_dtype", JsonValue.Create("float32")),
            ("rope_theta", JsonValue.Create(10001)), ("rms_norm_eps", JsonValue.Create(1e-6)),
            ("unsupported", JsonValue.Create(false)), ("bos_token_id", null)
        })
        {
            var node = original.DeepClone().AsObject(); node[name] = value?.DeepClone();
            Check.ThrowsEngine(EngineError.InvalidModelSchema, () => HunyuanProfile.ValidateConfig(Encoding.UTF8.GetBytes(node.ToJsonString()), default), "config " + name);
        }
        var nested = original.DeepClone().AsObject(); nested["rope_scaling"]!["alpha"] = 999;
        Check.ThrowsEngine(EngineError.InvalidModelSchema, () => HunyuanProfile.ValidateConfig(Encoding.UTF8.GetBytes(nested.ToJsonString()), default), "dynamic alpha");
        var identity = original.DeepClone().AsObject(); identity["maomi_hunyuan_profile"]!["version"] = 2;
        Check.ThrowsEngine(EngineError.InvalidModelSchema, () => HunyuanProfile.ValidateConfig(Encoding.UTF8.GetBytes(identity.ToJsonString()), default), "profile version");
        foreach (string malformed in new[] { "{", "[]", "null", Encoding.UTF8.GetString(bytes).Replace("\"use_cla\": false", "\"use_cla\": false,\"use_cla\": false", StringComparison.Ordinal),
            Encoding.UTF8.GetString(bytes).Replace("\"alpha\": 1000.0", "\"alpha\":1000,\"alpha\":1000", StringComparison.Ordinal) })
            Check.ThrowsEngine(EngineError.InvalidModelSchema, () => HunyuanProfile.ValidateConfig(Encoding.UTF8.GetBytes(malformed), default), "malformed/duplicate config");
        using var canceled = new CancellationTokenSource(); canceled.Cancel();
        Check.Throws<OperationCanceledException>(() => HunyuanProfile.ValidateConfig(bytes, canceled.Token), "config cancellation");
        Console.WriteLine("PASS semantic valid config and changed options/profile/duplicates/malformed negative controls");
    }

    private static void Admission(string model)
    {
        // One byte refuses the parser before opening even a missing path.
        var tiny = Loader(capacity: 1);
        Check.ThrowsEngine(EngineError.BudgetExceeded, () => tiny.Load("Z:/missing-hunyuan/model.safetensors"), "parse admission before I/O");
        Check.Equal(0L, tiny.Budget.ReservedBytes, "parse rollback");
        // The default parser reservation is larger than this; calculate a sufficient allowance
        // using a normal loader, then refuse the resident conversion after successful validation.
        var normal = Loader();
        long validation = Math.Max(normal.ParseReservationBytes, normal.SafetensorsParseReservationBytes) + HunyuanTranslationRuntime.Adapter.ValidationAllowanceBytes + 1024 * 1024;
        var refused = Loader(capacity: validation);
        Check.ThrowsEngine(EngineError.BudgetExceeded, () => refused.Load(model), "resident admission after validation");
        Check.Equal(0L, refused.Budget.ReservedBytes, "resident refusal rollback");
        Check.Equal(0, refused.Budget.ActiveSessions, "resident refusal sessions");
        var observer = new ObservingAdapter();
        ModelLoader Observed(long bytes) => new(new EngineOptions
        {
            MaxControlledBytes = bytes,
            // Make the initial generic GGUF guard smaller than the safetensors phases,
            // so these controls distinguish parser and adapter validation admission.
            GgufReadLimits = new() { MaxMetadataBytes = 1024, MaxTensorCount = 0 }
        }, adapters: new ModelAdapterRegistry(observer));
        var parserRefused = Observed(normal.SafetensorsParseReservationBytes - 1);
        Check.ThrowsEngine(EngineError.BudgetExceeded, () => parserRefused.Load(model), "safetensors parser admission");
        Check.Equal(0, observer.Validations, "no validation before parser admission");
        Check.Equal(0L, parserRefused.Budget.ReservedBytes, "safetensors parser rollback");
        var validationRefused = Observed(normal.SafetensorsParseReservationBytes + observer.ValidationAllowanceBytes - 1);
        Check.ThrowsEngine(EngineError.BudgetExceeded, () => validationRefused.Load(model), "adapter validation admission");
        Check.Equal(0, observer.Validations, "no callback before validation allowance");
        Check.Equal(0, observer.Builds, "no constants before validation allowance");
        Check.Equal(0L, validationRefused.Budget.ReservedBytes, "validation allowance rollback");
        var residentRefused = Observed(validation);
        Check.ThrowsEngine(EngineError.BudgetExceeded, () => residentRefused.Load(model), "observed resident admission");
        Check.Equal(1, observer.Validations, "validation before resident conversion");
        Check.Equal(0, observer.Builds, "no constant parsing before resident admission");
        Check.Equal(0L, residentRefused.Budget.ReservedBytes, "observed resident rollback");
        var builderFault = Observed(5L * 1024 * 1024 * 1024);
        observer.BeforeBuild = static () => throw new InvalidOperationException("Injected admitted builder failure");
        Check.Throws<InvalidOperationException>(() => builderFault.Load(model), "admitted builder fault");
        Check.Equal(1, observer.Builds, "builder entered only after admission");
        Check.Equal(0L, builderFault.Budget.ReservedBytes, "builder fault rollback");
        using var canceled = new CancellationTokenSource(); canceled.Cancel();
        Check.Throws<OperationCanceledException>(() => normal.Load(model, canceled.Token), "load cancellation");
        Check.Equal(0L, normal.Budget.ReservedBytes, "cancellation rollback");
        using var duringBuild = new CancellationTokenSource();
        observer.BeforeBuild = duringBuild.Cancel;
        Check.Throws<OperationCanceledException>(() => builderFault.Load(model, duringBuild.Token), "admitted constant construction cancellation");
        Check.Equal(0L, builderFault.Budget.ReservedBytes, "admitted constant cancellation rollback");
        Check.Equal(0, builderFault.Budget.ActiveSessions, "admitted constant cancellation sessions");
        Console.WriteLine("PASS observed parser/validation/resident/constant phases, refusals, builder fault/cancellation rollback and zero ledgers");
    }

    private static void Schemas(string export, string evidence)
    {
        using var fixture = new SparseFixture(export, evidence);
        var loader = Loader();
        fixture.Write();
        var valid = loader.Inspect(fixture.ModelPath);
        Check.True(valid.ValidatedProfile is HunyuanProfile, "valid synthetic BF16 directory with authentic auxiliary bytes");
        var tensorNames = fixture.Header.Select(x => x.Key).Where(x => x != "__metadata__").ToArray();
        string neural = "model.layers.0.self_attn.q_proj.weight";
        void Reject(string label, Action<JsonObject> mutation)
        {
            fixture.Write(mutation);
            var result = loader.Inspect(fixture.ModelPath);
            Check.True(result.ValidatedProfile is null && result.Capability.Issues.Count > 0, "reject " + label);
            Check.Equal(0L, loader.Budget.ReservedBytes, label + " rollback");
        }
        Reject("missing neural tensor", h => h.Remove(neural));
        Reject("extra tied head", h => h["lm_head.weight"] = h[neural]!.DeepClone());
        Reject("BF16 changed to F16", h => h[neural]!["dtype"] = "F16");
        Reject("BF16 changed to F32", h => h[neural]!["dtype"] = "F32");
        Reject("equal-element reversed shape", h => h["model.layers.0.mlp.up_proj.weight"]!["shape"] = new JsonArray(2048, 6144));
        Reject("tensor renamed", h => { h["model.layers.0.self_attn.q_proj.changed"] = h[neural]!.DeepClone(); h.Remove(neural); });
        Reject("bad auxiliary dtype", h => h["maomi.rope.cos"]!["dtype"] = "I32");
        Reject("bad auxiliary shape", h => h["maomi.rope.cos"]!["shape"] = new JsonArray(128, 672));
        fixture.Write(duplicateName: neural);
        Check.True(loader.Inspect(fixture.ModelPath).ValidatedProfile is null, "duplicate tensor name");
        fixture.Write();
        foreach (var auxiliary in HunyuanProfile.Auxiliary)
        {
            fixture.FlipAuxiliary(auxiliary.Name);
            var result = loader.Inspect(fixture.ModelPath);
            Check.True(result.ValidatedProfile is null, "auxiliary SHA mismatch " + auxiliary.Name);
            Check.Equal(0L, loader.Budget.ReservedBytes, "aux digest rollback");
            fixture.FlipAuxiliary(auxiliary.Name);
        }
        fixture.Write();
        File.AppendAllText(Path.Combine(fixture.Root, "export-manifest.json"), " ");
        Check.True(loader.Inspect(fixture.ModelPath).ValidatedProfile is null, "manifest digest mismatch");
        File.Copy(Path.Combine(export, "export-manifest.json"), Path.Combine(fixture.Root, "export-manifest.json"), true);
        for (int auxiliary = 0; auxiliary < HunyuanProfile.Auxiliary.Length; auxiliary++)
        {
            var spec = HunyuanProfile.Auxiliary[auxiliary];
            byte[] data = fixture.AuxiliaryCopy(spec.Name);
            HunyuanConstants.VerifyMappedAuxiliary(data, auxiliary, default);
            // Core's Windows sharing lock excludes writable mappings during load.
            // Exercise the production mapped-span verifier directly with authentic
            // payloads and deterministic corruptions, without bypassing that lock.
            data[0] ^= 1;
            int slot = auxiliary;
            Check.ThrowsEngine(EngineError.InvalidModelSchema, () => HunyuanConstants.VerifyMappedAuxiliary(data, slot, default), "mapped-span verifier corruption " + spec.Name);
            Check.ThrowsEngine(EngineError.InvalidModelSchema, () => HunyuanConstants.VerifyMappedAuxiliary(data.AsSpan(1), slot, default), "mapped-span verifier truncated " + spec.Name);
        }
        fixture.Write();
        // Exact original file is never altered. A synthetic zero-neural fixture cannot pass
        // explicit full-file integrity, even though its structural directory is valid.
        Check.Throws<EngineException>(() => Loader(HunyuanProfile.ModelDigest).Load(fixture.ModelPath), "full-file integrity negative control");
        Console.WriteLine("PASS valid schema plus missing/extra/duplicate/name/dtype/shape, all six validation+mapped-build aux digests, manifest and full-file integrity negatives");
    }

    private static ModelLoader Loader(string? digest = null, long capacity = 5L * 1024 * 1024 * 1024, int workers = 1) =>
        new(new EngineOptions { ExpectedModelSha256 = digest, MaxControlledBytes = capacity, MaxCpuConcurrency = workers },
            adapters: new ModelAdapterRegistry(HunyuanTranslationRuntime.Adapter));
    private static string Text(JsonElement row, string key) => row.GetProperty(key).GetString()!;
    private static int[] Ids(JsonElement row, string key) => row.GetProperty(key).EnumerateArray().Select(x => x.GetInt32()).ToArray();
    private static string Digest(ReadOnlySpan<byte> bytes) => Convert.ToHexStringLower(SHA256.HashData(bytes));
    private static string FileDigest(string path) { using var file = File.OpenRead(path); return Convert.ToHexStringLower(SHA256.HashData(file)); }
    private static void VerifyFile(string path, JsonElement identity)
    {
        Check.Equal(identity.GetProperty("bytes").GetInt64(), new FileInfo(path).Length, "bound bytes " + path);
        Check.Equal(Text(identity, "sha256"), FileDigest(path), "bound SHA " + path);
    }
}

static class Check
{
    internal static void True(bool valid, string label) { if (!valid) throw new InvalidOperationException(label); }
    internal static void Equal<T>(T wanted, T actual, string label)
    {
        if (!EqualityComparer<T>.Default.Equals(wanted, actual)) throw new InvalidOperationException($"{label}: expected {wanted}, actual {actual}");
    }
    internal static void Sequence<T>(IEnumerable<T> wanted, IEnumerable<T> actual, string label)
    {
        using var a = wanted.GetEnumerator(); using var b = actual.GetEnumerator(); int index = 0;
        while (a.MoveNext()) { True(b.MoveNext(), label + " missing at " + index); Equal(a.Current, b.Current, label + " at " + index++); }
        True(!b.MoveNext(), label + " has extra elements");
    }
    internal static T Throws<T>(Action action, string label) where T : Exception
    {
        try { action(); } catch (T error) { return error; }
        throw new InvalidOperationException(label + ": expected " + typeof(T).Name);
    }
    internal static void ThrowsEngine(EngineError code, Action action, string label) => Equal(code, Throws<EngineException>(action, label).Code, label);
}
