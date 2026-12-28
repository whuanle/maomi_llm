using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;
using Maomi.LLM.Runtime.Formats.Safetensors;
using Maomi.LLM.Runtime.Models.Translation.M2M100;

try
{
    if (args is ["--filtered", var weights])
    {
        await Suite.Filtered(weights);
        return 0;
    }
    if (args is ["--parallel"])
    {
        Suite.CheckParallelProjection();
        Suite.CheckEncoderProjection();
        Suite.CheckPackedProjection();
        Suite.CheckDecoderAttention();
        return 0;
    }
    if (args is ["--workspace"])
    {
        byte[] arena = new byte[M2M100Buffers.Bytes];
        const int n = M2M100Profile.MaximumSourceTokens;
        Check.Equal(4 * 1024 * 1024, M2M100Buffers.Bytes, "two source matrices");
        var cross = new float[6 * n * M2M100Profile.HiddenSize];
        var b = new M2M100Buffers(arena, cross, n);
        Check.Equal(false, b.Hidden(HiddenBuffer.Hidden, n).Overlaps(cross), "cross projection output");
        Check.Equal(false, b.Hidden(HiddenBuffer.Normalized, n).Overlaps(cross), "cross projection input");
        Check.Equal(false, b.FeedForward(n).Overlaps(b.Hidden(HiddenBuffer.Normalized, n)), "FC1 input");
        Check.Equal(false, b.FeedForward(n).Overlaps(b.Hidden(HiddenBuffer.Projected, n)), "FC2 result");
        Check.Equal(false, b.Hidden(HiddenBuffer.HeadKey, n).Overlaps(b.Hidden(HiddenBuffer.Attended, n)), "attention key");
        Check.Equal(false, b.Hidden(HiddenBuffer.Merged, n).Overlaps(b.Hidden(HiddenBuffer.Attended, n)), "head merge");
        var d = new M2M100Buffers(arena);
        const int max = M2M100Profile.MaximumNewTokens;
        Check.Equal(false, d.Logits.Overlaps(d.Hidden(HiddenBuffer.Normalized, 2)), "vocabulary projection");
        Check.Equal(false, d.Hidden(HiddenBuffer.HeadValue, max).Overlaps(d.Hidden(HiddenBuffer.HeadKey, max)), "max decoder KV");
        Check.Equal(false, d.Hidden(HiddenBuffer.Projected, n).Overlaps(d.Hidden(HiddenBuffer.Hidden, 2)), "cross diagnostics");
        Console.WriteLine("PASS M2M100 maximum workspace layout");
        return 0;
    }
    if (args.Length < 2) throw new ArgumentException("Supply models root and frozen reference root.");
    string models = Path.GetFullPath(args[0]), reference = Path.GetFullPath(args[1]);
    switch (args.Length > 2 ? args[2] : "tokenizer")
    {
        case "tokenizer" when args.Length <= 3: Suite.Run(models, reference); break;
        case "network" or "network-parallel" or "network-packed" when args.Length == 3:
            Suite.RunNetwork(models, reference, args[2] != "network", args[2] == "network-packed");
            break;
        case "corpus" when args.Length == 5: Suite.RunCorpus(models, reference, args[3], Path.GetFullPath(args[4])); break;
        case "lifecycle" when args.Length == 4: await Suite.Lifecycle(models, reference, args[3]); break;
        case "capacity" when args.Length == 4: Suite.Capacity(models, reference, Path.GetFullPath(args[3])); break;
        default: throw new ArgumentException("Modes: tokenizer, network, network-parallel, network-packed, corpus <profile> <new-jsonl>, lifecycle <profile>, capacity <synthetic-small-dir>.");
    }
    return 0;
}
catch (Exception error)
{
    Console.Error.WriteLine(error);
    return 1;
}

static partial class Suite
{
    private const string IndexSha256 = "d93052973bc67f2bdd454e2bad7cf0faffebfe88dba305531423e84732d6610c";
    private const string LargeSha256 = "d968a61d41cf0367478c16e2f743df5434b8674c73e9c4401ab37fd8c9948771";
    private const string SmallSha256 = "e98a0e0faa43836a6fe97b90fe17e4135b9f15d60c7c08275cf4e456ac073a3d";

    internal static void Run(string modelsRoot, string referenceRoot)
    {
        string indexPath = Path.Combine(referenceRoot, "index.json");
        byte[] bytes = File.ReadAllBytes(indexPath);
        Check.Equal(IndexSha256, Digest(bytes), "reference index SHA-256");
        using var index = JsonDocument.Parse(bytes);
        JsonElement files = index.RootElement.GetProperty("files");
        foreach (string relative in new[] { "sentencepiece/profile.json", "sentencepiece/pieces.json", "sentencepiece/normalizer.charsmap.bin" })
            VerifyReference(files, referenceRoot, relative);
        Console.WriteLine("PASS frozen reference index and shared SentencePiece evidence");

        RunProfile(modelsRoot, referenceRoot, files, "m2m100-418m", LargeSha256, 1946020603UL, 513, 12, 483905536UL);
        RunProfile(modelsRoot, referenceRoot, files, "small100", SmallSha256, 1341312478UL, 279, 3, 332735488UL);
        RunNegativeSchemas(modelsRoot);
        Console.WriteLine("PASS both native F32 profiles (148 tokenizer cases, 32 decode probes, 120 frozen corpus rows), input boundaries, leases and schema rejection");
    }

    private static void RunProfile(string modelsRoot, string referenceRoot, JsonElement files, string profileId,
        string sha256, ulong fileBytes, int tensorCount, int decoderLayers, ulong parameterCount)
    {
        string root = Path.Combine(modelsRoot, profileId, "maomi-m2m100-f32");
        string modelPath = Path.Combine(root, "model.safetensors");
        string goldenPath = VerifyReference(files, referenceRoot, $"{profileId}/tokenizer-golden.json");
        string predictionsPath = VerifyReference(files, referenceRoot, $"{profileId}/predictions.json");
        VerifyReference(files, referenceRoot, $"{profileId}/specials.json");
        using var golden = JsonDocument.Parse(File.ReadAllBytes(goldenPath));
        using var predictions = JsonDocument.Parse(File.ReadAllBytes(predictionsPath));
        using var manifest = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(root, "export-manifest.json")));
        var loader = CreateLoader(sha256);
        // ExpectedModelSha256 verifies the actual full model on the same file handle used for load.
        using var owner = loader.Load(modelPath);
        Check.Equal(fileBytes, owner.Descriptor.FileBytes!.Value, profileId + " loaded file bytes");
        Check.Equal("maomim2m100", owner.Descriptor.Architecture, profileId + " architecture");
        Check.Equal(ModelFileFormat.Safetensors, owner.Descriptor.FileFormat!.Value, profileId + " container");
        Check.Equal(profileId, owner.Descriptor.Profile, profileId + " descriptor identity");
        Console.WriteLine($"PASS {profileId} full model SHA-256 {sha256} ({fileBytes} bytes)");

        using var lease = owner.AcquireSessionLease(M2M100TranslationRuntime.Instance);
        M2M100Profile profile = lease.Profile;
        Check.Equal(tensorCount, profile.Tensors.Count, profileId + " number of tensor slots");
        Check.Equal(decoderLayers, profile.DecoderLayers, profileId + " decoder geometry");
        Check.Equal(parameterCount, profile.NeuralParameterCount, profileId + " unique neural parameter count");
        Check.Equal(profileId != "small100", profile.ForceDecoderLanguage, profileId + " forced language policy");
        Check.Equal(profileId == "small100", profile.EncoderUsesTargetLanguage, profileId + " source prefix policy");
        Check.Equal(0UL, profile.SessionWorkspaceBytes, profileId + " tokenizer-only lease workspace");
        Check.Equal(96 * 1024 * 1024UL, profile.ConstantBytes, profileId + " constant allowance");
        Check.Equal(1, loader.Budget.ActiveSessions, profileId + " active lease");
        CompareManifest(profile, manifest.RootElement.GetProperty("tensors"));
        Console.WriteLine($"PASS {profileId} {tensorCount} validated schema slots ({parameterCount} unique neural parameters)");

        lease.WithConstants(static (constants, state) =>
        {
            Check.Equal(1026 * 1024, constants.PositionEmbeddings.Length, "pinned sinusoid count");
            Check.Equal(1.0f, constants.PositionEmbeddings[512], "row zero cosine component");
            CompareGoldens(constants.Tokenizer, state.Golden);
            CompareCorpus(constants.Tokenizer, state.Predictions);
            TestBounds(constants.Tokenizer, state.Small);
        }, (Golden: golden.RootElement, Predictions: predictions.RootElement, Small: profileId == "small100"));
        Console.WriteLine($"PASS {profileId} normalized text, raw BPE, split pieces, IDs and decoding");

        owner.Dispose();
        Check.Equal(owner.ControlledBytes, loader.Budget.ReservedBytes, profileId + " borrowed constants after owner close");
        Check.ThrowsEngine(EngineError.ModelClosing, () => owner.AcquireSessionLease(M2M100TranslationRuntime.Instance), "owner prevents new leases");
        lease.WithConstants(static (constants, _) => Check.Equal("▁foo", constants.Tokenizer.Normalize("foo"), "active lease after owner close"), 0);
        lease.Dispose();
        Check.Equal(0L, loader.Budget.ReservedBytes, profileId + " final resident reservation");
        Check.Equal(0, loader.Budget.ActiveSessions, profileId + " final active lease count");
        Check.ThrowsEngine(EngineError.Disposed, () => lease.WithConstants(static (_, _) => { }, 0), "closed lease prevents borrowing");
        Console.WriteLine($"PASS {profileId} byte and token limits, Unicode/unknown cases, language isolation and owner reclamation");
    }

    private static void CompareManifest(M2M100Profile profile, JsonElement tensors)
    {
        Check.Equal(profile.Tensors.Count, tensors.EnumerateObject().Count(), "manifest tensor count against schema");
        foreach (JsonProperty row in tensors.EnumerateObject())
        {
            int slot = profile.Slot(row.Name);
            var binding = profile.Tensors[slot];
            Check.Equal(row.Name, binding.Name, "canonical tensor slot");
            Check.Equal(Text(row.Value, "dtype"), binding.SourceDtype, row.Name + " source dtype");
            Check.Equal(row.Value.GetProperty("bytes").GetUInt64(), binding.ByteLength!.Value, row.Name + " byte length");
            Check.Sequence(row.Value.GetProperty("shape").EnumerateArray().Select(value => value.GetUInt64()).Reverse(),
                binding.Dimensions, row.Name + " contiguous-first dimensions");
            if (row.Name.StartsWith("maomi.", StringComparison.Ordinal))
                Check.Equal(Text(row.Value, "sha256"), profile.AuxiliaryDigest(slot), row.Name + " pinned auxiliary digest");
        }
    }

    private static void CompareGoldens(M2M100Tokenizer tokenizer, JsonElement golden)
    {
        JsonElement codes = golden.GetProperty("specials").GetProperty("language_ids");
        Check.Equal(100, codes.EnumerateObject().Count(), "frozen language count");
        foreach (JsonProperty code in codes.EnumerateObject())
            Check.Equal(code.Value.GetInt32(), tokenizer.GetLanguageId(code.Name), code.Name + " language mapping");
        JsonElement cases = golden.GetProperty("cases");
        Check.Equal(74, cases.GetArrayLength(), "frozen tokenizer case count");
        int index = 0;
        foreach (JsonElement row in cases.EnumerateArray())
            CompareSource(tokenizer, row, $"{Text(golden, "profile")} golden {++index}");
        JsonElement decodeCases = golden.GetProperty("decode_cases");
        Check.Equal(16, decodeCases.GetArrayLength(), "frozen decode case count");
        foreach (JsonElement row in decodeCases.EnumerateArray())
        {
            Check.Equal(true, row.GetProperty("skip_special_tokens").GetBoolean(), "frozen skip-special policy");
            int[] ids = Ids(row, "ids");
            Check.Equal(Text(row, "text"), tokenizer.Decode(ids), $"decode [{string.Join(',', ids)}]");
        }
    }

    private static void CompareCorpus(M2M100Tokenizer tokenizer, JsonElement predictions)
    {
        foreach (var (field, count) in new[] { ("translations", 56), ("multilingual", 4) })
        {
            JsonElement rows = predictions.GetProperty(field);
            Check.Equal(count, rows.GetArrayLength(), field + " count");
            int index = 0;
            foreach (JsonElement row in rows.EnumerateArray())
            {
                string label = $"{Text(predictions, "profile")} {field} {++index}";
                CompareSource(tokenizer, row, label);
                Check.Equal(Text(row, "output"), tokenizer.Decode(Ids(row, "output_ids")), label + " frozen sequence decoding");
            }
        }
    }

    private static void CompareSource(M2M100Tokenizer tokenizer, JsonElement row, string label)
    {
        string input = Text(row, "text");
        Check.Equal(Text(row, "normalized"), tokenizer.Normalize(input), label + " normalized");
        Check.Sequence(Words(row, "sp_pieces"), tokenizer.SentencePiecePieces(input), label + " raw BPE");
        Check.Sequence(Words(row, "pieces"), tokenizer.Pieces(input), label + " HF pieces");
        int[] actualIds = tokenizer.Encode(input, Text(row, "source_language"), Text(row, "target_language"));
        Check.Sequence(Ids(row, "input_ids"), actualIds, label + " input IDs");
        Check.Sequence(Ids(row, "attention_mask"), Enumerable.Repeat(1, actualIds.Length), label + " unpadded attention mask");
    }

    private static void TestBounds(M2M100Tokenizer tokenizer, bool small)
    {
        int language = small ? 128102 : 128022;
        Check.Sequence(new[] { language, 2 }, tokenizer.Encode("", "en", "zh"), "empty input");
        Check.Sequence(new[] { language, 2 }, tokenizer.Encode(new string(' ', 65536), "en", "zh"), "64 KiB of spaces");
        Check.ThrowsEngine(EngineError.InputLimitExceeded, () => tokenizer.Encode(new string(' ', 65537), "en", "zh"), "raw byte limit");
        Check.ThrowsEngine(EngineError.InputLimitExceeded, () => tokenizer.Normalize(new string('é', 32769)), "raw limit counts UTF-8 bytes");
        Check.Throws<ArgumentException>(() => tokenizer.Encode("\uD800", "en", "zh"), "unpaired high surrogate");
        Check.Throws<ArgumentException>(() => tokenizer.Encode("\uDC00", "en", "zh"), "unpaired low surrogate");
        Check.Throws<ArgumentException>(() => tokenizer.Encode("", "EN", "zh"), "case-sensitive source language");
        Check.Throws<ArgumentException>(() => tokenizer.Encode("", "en", "zz"), "unsupported target language");
        Check.Throws<ArgumentNullException>(() => tokenizer.Encode(null!, "en", "zh"), "null input");
        Check.Throws<ArgumentNullException>(() => tokenizer.Encode("", null!, "zh"), "null source language");
        Check.Throws<ArgumentNullException>(() => tokenizer.Encode("", "en", null!), "null target language");
        Check.Throws<OperationCanceledException>(() => tokenizer.Encode("word", "en", "zh", new(true)), "tokenizer cancellation");
        Check.Throws<OperationCanceledException>(() => tokenizer.Decode([], new(true)), "empty decode cancellation");
        Check.Throws<ArgumentOutOfRangeException>(() => tokenizer.Decode([128112]), "decode invalid ID");

        Check.Equal(1, tokenizer.Pieces("a").Count, "one-piece boundary word");
        string tokenBoundary = string.Join(' ', Enumerable.Repeat("a", 510));
        Check.Equal(512, tokenizer.Encode(tokenBoundary, "en", "zh").Length, "512 source IDs accepted");
        Check.ThrowsEngine(EngineError.InputLimitExceeded, () => tokenizer.Encode(tokenBoundary + " a", "en", "zh"), "513 source IDs rejected");

        // The pinned map expands U+FDFA to 39 UTF-8 bytes after spaces are escaped.
        string normalizedBoundary = new string('\uFDFA', 6721) + new string('a', 22);
        Check.Equal(262144, Encoding.UTF8.GetByteCount(tokenizer.Normalize(normalizedBoundary)), "262144 normalized UTF-8 bytes accepted");
        Check.ThrowsEngine(EngineError.InputLimitExceeded, () => tokenizer.Normalize(normalizedBoundary + "a"), "262145 normalized UTF-8 bytes rejected");
        Check.ThrowsEngine(EngineError.InputLimitExceeded,
            () => tokenizer.Pieces(new string('\uFDFA', 3360) + "__en__" + new string('\uFDFA', 3360) + new string('a', 57)),
            "normalized byte cap across literal special splits");

        Check.Sequence(new[] { "▁", "𠀀𠀁" }, tokenizer.SentencePiecePieces("𠀀𠀁"), "adjacent unknown scalars form one piece");
        Check.Sequence(new[] { language, 22, 3, 2 }, tokenizer.Encode("𠀀𠀁", "en", "zh"), "ordinary unknown group fallback");
        Check.Sequence(new[] { language, small ? 128111 : 3, 2 }, tokenizer.Encode("<unk>", "en", "zh"), "literal unknown profile mapping");
        for (int reserved = 128104; reserved < 128112; reserved++)
            Check.Equal("", tokenizer.Decode([reserved]), "reserved row skipped");
        Check.Equal(small ? "A " : "A", tokenizer.Decode([58, 22]), "profile-specific trailing whitespace");

        (string Source, string Target, int Prefix)[] routes =
        [
            ("en", "zh", language),
            ("zh", "en", small ? 128022 : 128102),
            ("fr", "ja", small ? 128046 : 128028),
            ("ja", "de", small ? 128020 : 128046)
        ];
        Parallel.For(0, 64, iteration =>
        {
            var route = routes[iteration % routes.Length];
            Check.Sequence(new[] { route.Prefix, 58, 2 }, tokenizer.Encode("A", route.Source, route.Target), "shared tokenizer concurrent languages");
        });
    }

    private static void RunNegativeSchemas(string modelsRoot)
    {
        var loader = CreateLoader();
        string root = Path.Combine(modelsRoot, "small100", "maomi-m2m100-f32");
        string validConfig = File.ReadAllText(Path.Combine(root, "config.json"));
        using var temporary = new TemporaryDirectory();
        string model = Path.Combine(temporary.Path, "test.safetensors");
        string config = Path.Combine(temporary.Path, "config.json");
        WriteMinimalSafetensors(model);
        Reject("{\"model_type\":\"m2m_100\"}", EngineError.UnsupportedProfile, "maomi_m2m100_profile", "raw HF config");
        Reject(EditConfig(validConfig, root => root["maomi_m2m100_profile"]!["version"] = 2), EngineError.UnsupportedProfile, "maomi_m2m100_profile", "wrong export version");
        Reject(EditConfig(validConfig, root => root["maomi_m2m100_profile"]!["source_revision"] = "other"), EngineError.UnsupportedProfile, "maomi_m2m100_profile", "wrong source revision");
        Reject(EditConfig(validConfig, root => root["maomi_m2m100_profile"]!["source_sha256"] = "other"), EngineError.UnsupportedProfile, "maomi_m2m100_profile", "wrong source SHA");
        Reject(EditConfig(validConfig, root => root["maomi_m2m100_profile"]!["precision"] = "F16"), EngineError.UnsupportedProfile, "maomi_m2m100_profile", "wrong export precision");
        Reject(EditConfig(validConfig, root => root["decoder_layers"] = 12), EngineError.InvalidModelSchema, "decoder_layers", "wrong decoder layers");
        Reject(EditConfig(validConfig, root => root["encoder_attention_heads"] = 8), EngineError.InvalidModelSchema, "encoder_attention_heads", "wrong head count");
        Reject(EditConfig(validConfig, root => root["activation_function"] = "gelu"), EngineError.InvalidModelSchema, "activation_function", "wrong activation");
        Reject(EditConfig(validConfig, root => root["max_position_embeddings"] = 512), EngineError.InvalidModelSchema, "max_position_embeddings", "wrong positions");
        Reject(EditConfig(validConfig, root => root["tie_word_embeddings"] = false), EngineError.InvalidModelSchema, "tie_word_embeddings", "untied weights");
        Reject(validConfig, EngineError.InvalidModelSchema, "tensors", "missing required tensors");

        string gguf = Path.Combine(temporary.Path, "test.gguf");
        WriteMinimalGguf(gguf);
        RejectModel(gguf, EngineError.UnsupportedProfile, "maomi_m2m100_profile", "other tensor container");

        // Mutation only targets this independent copy. Source and reference trees remain read-only.
        string original = Path.Combine(root, "model.safetensors");
        string copy = Path.Combine(temporary.Path, "mutated.safetensors");
        File.Copy(original, copy);
        TestCopyCorruption(loader, copy);

        Check.ThrowsEngine(EngineError.InvalidModelSchema, () => new M2M100SentencePiece([0x0a, 0xff], default), "truncated SentencePiece protobuf");
        Console.WriteLine("PASS raw config/container rejection, profile/geometry errors, corrupted auxiliary, wrong neural name, dtype and shape, zero budget after failures");

        void Reject(string json, EngineError code, string name, string label)
        {
            File.WriteAllText(config, json);
            RejectModel(model, code, name, label);
        }

        void RejectModel(string file, EngineError code, string name, string label)
        {
            var error = Check.ThrowsEngine(code, () => loader.Load(file), label);
            Check.Equal(name, error.ObjectName, label + " diagnostic object");
            Check.Equal(0L, loader.Budget.ReservedBytes, label + " released bytes");
            Check.Equal(0, loader.Budget.ActiveSessions, label + " released slots");
        }
    }

    private static void TestCopyCorruption(ModelLoader loader, string copy)
    {
        long auxiliaryOffset;
        byte[] header;
        using (var input = File.OpenRead(copy))
        {
            var document = SafetensorsReader.Read(input);
            var tensor = document.Tensors.Single(t => t.Name == "maomi.tokenizer.spm");
            auxiliaryOffset = checked((long)(document.DataOffset + tensor.RelativeOffset));
            input.Position = 8;
            header = new byte[checked((int)document.DataOffset - 8)];
            input.ReadExactly(header);
        }

        byte originalByte;
        using (var stream = File.Open(copy, FileMode.Open, FileAccess.ReadWrite))
        {
            stream.Position = auxiliaryOffset;
            originalByte = checked((byte)stream.ReadByte());
            stream.Position = auxiliaryOffset;
            stream.WriteByte((byte)(originalByte ^ 1));
        }
        RejectCopy("maomi.tokenizer.spm", "altered SentencePiece bytes");
        ReplaceAt(auxiliaryOffset, [originalByte]);

        int neuralIndex = header.AsSpan().IndexOf("model.shared.weight"u8);
        Check.Equal(true, neuralIndex >= 0, "neural header key exists");
        ReplaceAt(8 + neuralIndex, "model.extra_.weight"u8);
        RejectCopy("model.shared.weight", "unexpected neural name");
        ReplaceAt(8 + neuralIndex, "model.shared.weight"u8);

        int dtypeIndex = neuralIndex + header.AsSpan(neuralIndex).IndexOf("F32"u8);
        Check.Equal(true, dtypeIndex > neuralIndex, "neural header dtype exists");
        ReplaceAt(8 + dtypeIndex, "I32"u8);
        RejectCopy("model.shared.weight", "wrong neural dtype");
        ReplaceAt(8 + dtypeIndex, "F32"u8);

        const string matrix = "model.encoder.layers.0.fc1.weight";
        int matrixIndex = header.AsSpan().IndexOf("model.encoder.layers.0.fc1.weight"u8);
        Check.Equal(true, matrixIndex >= 0, "feed-forward header key exists");
        int shapeIndex = matrixIndex + header.AsSpan(matrixIndex).IndexOf("[4096,1024]"u8);
        Check.Equal(true, shapeIndex > matrixIndex, "feed-forward shape exists");
        ReplaceAt(8 + shapeIndex, "[1024,4096]"u8);
        RejectCopy(matrix, "wrong neural matrix orientation");

        void ReplaceAt(long offset, ReadOnlySpan<byte> replacement)
        {
            using var stream = File.Open(copy, FileMode.Open, FileAccess.Write);
            stream.Position = offset;
            stream.Write(replacement);
        }

        void RejectCopy(string name, string label)
        {
            var inspection = loader.Inspect(copy);
            Check.Equal(SupportStatus.Unsupported, inspection.Capability.Compute, label + " inspect compute");
            var error = Check.ThrowsEngine(EngineError.InvalidModelSchema, () => loader.Load(copy), label);
            Check.Equal(name, error.ObjectName, label + " diagnostic object");
            Check.Equal(0L, loader.Budget.ReservedBytes, label + " released bytes");
            Check.Equal(0, loader.Budget.ActiveSessions, label + " released slots");
        }
    }

    private static string EditConfig(string json, Action<JsonObject> edit)
    {
        var config = JsonNode.Parse(json)!.AsObject();
        edit(config);
        return config.ToJsonString();
    }

    private static void WriteMinimalSafetensors(string path)
    {
        ReadOnlySpan<byte> header = """{"tensor":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"""u8;
        using var output = File.Create(path);
        Span<byte> length = stackalloc byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(length, (ulong)header.Length);
        output.Write(length);
        output.Write(header);
        output.Write(new byte[4]);
    }

    private static void WriteMinimalGguf(string path)
    {
        using var output = new BinaryWriter(File.Create(path));
        output.Write("GGUF"u8);
        output.Write(3U);
        output.Write(0UL);
        output.Write(1UL);
        WriteString("general.architecture");
        output.Write(8U); // GGUF string metadata type
        WriteString("maomim2m100");
        int padding = (int)((32 - output.BaseStream.Position % 32) % 32);
        output.Write(new byte[padding]);

        void WriteString(string value)
        {
            byte[] bytes = Encoding.UTF8.GetBytes(value);
            output.Write((ulong)bytes.Length);
            output.Write(bytes);
        }
    }

    private static ModelLoader CreateLoader(string? digest = null, int maxSessions = 128, int permits = 1, bool packed = false) =>
        new(new EngineOptions { MaxControlledBytes = 3L * 1024 * 1024 * 1024, ExpectedModelSha256 = digest, MaxSessions = maxSessions, MaxCpuConcurrency = permits },
            adapters: new ModelAdapterRegistry(packed ? M2M100TranslationRuntime.PackedAdapter : M2M100TranslationRuntime.Adapter));

    private static string VerifyReference(JsonElement files, string root, string relative)
    {
        JsonElement entry = files.GetProperty(relative);
        string path = Path.Combine(root, relative);
        using var stream = File.OpenRead(path);
        Check.Equal(entry.GetProperty("bytes").GetInt64(), stream.Length, relative + " indexed byte count");
        Check.Equal(Text(entry, "sha256"), Convert.ToHexStringLower(SHA256.HashData(stream)), relative + " indexed SHA-256");
        return path;
    }

    private static string Digest(ReadOnlySpan<byte> data) => Convert.ToHexStringLower(SHA256.HashData(data));
    private static string Text(JsonElement row, string key) => row.GetProperty(key).GetString()!;
    private static string[] Words(JsonElement row, string key) => row.GetProperty(key).EnumerateArray().Select(value => value.GetString()!).ToArray();
    private static int[] Ids(JsonElement row, string key) => row.GetProperty(key).EnumerateArray().Select(v => v.GetInt32()).ToArray();
}

sealed class TemporaryDirectory : IDisposable
{
    internal TemporaryDirectory() => Path = Directory.CreateTempSubdirectory("maomi-m2m100-schema-").FullName;
    internal string Path { get; }

    public void Dispose()
    {
        foreach (string file in Directory.EnumerateFiles(Path)) File.Delete(file);
        Directory.Delete(Path);
    }
}

static class Check
{
    internal static void Equal<T>(T expected, T actual, string name)
    {
        if (!EqualityComparer<T>.Default.Equals(expected, actual))
            throw new InvalidOperationException($"{name}: expected '{expected}', received '{actual}'.");
    }

    internal static void Sequence<T>(IEnumerable<T> expected, IEnumerable<T> actual, string name)
    {
        using var left = expected.GetEnumerator();
        using var right = actual.GetEnumerator();
        int index = 0;
        while (left.MoveNext())
        {
            if (!right.MoveNext()) throw new InvalidOperationException($"{name}: missing expected element {index}.");
            Equal(left.Current, right.Current, $"{name}[{index++}]");
        }
        if (right.MoveNext()) throw new InvalidOperationException($"{name}: unexpected extra element {index}.");
    }

    internal static T Throws<T>(Action action, string name) where T : Exception
    {
        try { action(); }
        catch (T error) { return error; }
        throw new InvalidOperationException($"{name}: expected {typeof(T).Name}.");
    }

    internal static EngineException ThrowsEngine(EngineError code, Action action, string name)
    {
        EngineException error = Throws<EngineException>(action, name);
        Equal(code, error.Code, name + " error code");
        return error;
    }
}
