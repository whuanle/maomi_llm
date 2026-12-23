using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;
#if JEVOS_Q4
using Maomi.LLM.Runtime.Models.Jev.JevOS.Q4;

namespace Maomi.LLM.JevOS.Q4.Tests;
#else
using Maomi.LLM.Runtime.Models.Jev.JevOS;

namespace Maomi.LLM.JevOS.Tests;
#endif

/// <summary>Public-consumer refusal and rollback checks against one private checkpoint copy.</summary>
internal static class CompatibilityTests
{
    internal static int Run(string modelPath)
    {
        modelPath = Path.GetFullPath(modelPath);
        int checks = 0;
        void Check(bool condition, string message)
        { if (!condition) throw new InvalidDataException("Compatibility: " + message); checks++; }
        void Empty(ModelLoader loader, string name)
        {
            Check(loader.Budget.ReservedBytes == 0, name + ": reserved bytes leaked");
            Check(loader.Budget.ActiveSessions == 0, name + ": session slot leaked");
            Check(loader.CpuScheduler.ActiveCompute == 0, name + ": active compute leaked");
            Check(loader.CpuScheduler.QueuedOperations == 0, name + ": queued compute leaked");
        }
        static ModelLoader Loader(EngineOptions? options = null) => new(options ?? JevOsRuntime.CreateEngineOptions(),
            adapters: new ModelAdapterRegistry(JevOsRuntime.Adapter));
        void Refused(ModelLoader loader, string path, string name, EngineError code, string? objectName,
            FormatStatus? format = null, SupportStatus? architecture = null)
        {
            var report = loader.Inspect(path).Capability;
            Check(report.Compute != SupportStatus.Supported, name + ": Inspect advertised execution");
            if (format.HasValue) Check(report.Format == format.Value, name + ": wrong container classification");
            if (architecture.HasValue) Check(report.Architecture == architecture.Value, name + ": wrong architecture classification");
            Check(report.Issues.Any(i => i.Code == code && (objectName is null || i.ObjectName == objectName)),
                name + ": missing precise issue; got " + string.Join(", ", report.Issues.Take(6).Select(i => i.Code + "/" + i.ObjectName)));
            Empty(loader, name + " Inspect");
            try { using var unexpected = loader.Load(path); throw new InvalidDataException(name + ": Load accepted refused model"); }
            catch (EngineException error)
            {
                Check(error.Code == code, name + ": wrong Load code " + error.Code);
                if (objectName is not null) Check(error.ObjectName == objectName, name + ": wrong Load object " + error.ObjectName);
            }
            Empty(loader, name + " Load");
            Console.WriteLine("COMPATIBILITY " + name + ": PASS");
        }
        static string Hash(string path)
        { using var stream = File.OpenRead(path); return Convert.ToHexStringLower(SHA256.HashData(stream)); }
        Check(Hash(modelPath) == JevOsRuntime.ModelSha256, "source checkpoint SHA256 differs");
        string temporaryRoot = Path.GetFullPath(Path.GetTempPath());
        string directory = Path.GetFullPath(Path.Combine(temporaryRoot, "maomi-jevos-compat-" + Guid.NewGuid().ToString("N")));
        Directory.CreateDirectory(directory);
        string copy = Path.Combine(directory, "private-model.gguf");
        try
        {
            // This is the only full checkpoint copy. Each same-size patch is restored in finally.
            File.Copy(modelPath, copy);
            HeaderIndex index = HeaderIndex.Read(copy);
            var loader = Loader(); using var scheduler = loader.CpuScheduler;
            var baseline = loader.Inspect(copy);
            Check(baseline.Capability.Format == FormatStatus.Valid && baseline.Capability.Compute == SupportStatus.Supported,
                "private checkpoint copy is not supported before mutation");
            Empty(loader, "baseline Inspect");
            void Schema(string name, long offset, byte[] replacement, string objectName) => Patch(copy, offset, replacement,
                () => Refused(loader, copy, name, EngineError.InvalidModelSchema, objectName, FormatStatus.Valid, SupportStatus.Supported));
            void Text(string key, string replacement, EngineError code = EngineError.InvalidModelSchema, string? issueObject = null)
            {
                var field = index.Metadata[key]; byte[] bytes = Encoding.UTF8.GetBytes(replacement);
                using (var stream = File.OpenRead(copy))
                { stream.Position = field.Value; using var reader = new BinaryReader(stream); Check(field.Type == 8 && reader.ReadUInt64() == (ulong)bytes.Length, key + ": patch must preserve string size"); }
                Patch(copy, field.Value + 8, bytes, () => Refused(loader, copy, key, code, issueObject ?? key,
                    FormatStatus.Valid, key == "general.architecture" ? SupportStatus.Unsupported : SupportStatus.Supported));
            }
            Text("general.architecture", "other", EngineError.UnsupportedArchitecture);
            Text("general.basename", "other", EngineError.UnsupportedProfile, "jev.prompt_version");
            Text("general.version", "v5", EngineError.UnsupportedProfile, "jev.prompt_version");
            Text("jev.prompt_version", "future", EngineError.UnsupportedProfile);
            Schema("block count", index.Metadata["llama.block_count"].Value, U32(18), "llama.block_count");
            Schema("head count", index.Metadata["llama.attention.head_count"].Value, U32(12), "llama.attention.head_count");
            Schema("rope base", index.Metadata["llama.rope.freq_base"].Value, U32(BitConverter.SingleToUInt32Bits(10000)), "llama.rope.freq_base");
            Patch(copy, index.Metadata["general.file_type"].Value, U32(2), () =>
                Refused(loader, copy, "file quantization", EngineError.UnsupportedProfile, "general.file_type", FormatStatus.Valid, SupportStatus.Supported));
            Patch(copy, index.Metadata["general.quantization_version"].Value, U32(3), () =>
            {
                Refused(loader, copy, "quantization version", EngineError.InvalidModelSchema, "general.quantization_version", FormatStatus.Valid, SupportStatus.Supported);
                Check(loader.Inspect(copy).Capability.Issues.Any(i => i.Code == EngineError.UnsupportedQuantizationVersion && i.ObjectName == "general.quantization_version"), "quantization version execution gate missing");
                Empty(loader, "quantization version second Inspect");
            });
            Schema("tensor shape", index.Tensors["output_norm.weight"].Dimensions, U64(1535), "output_norm.weight");
            Schema("tensor quantization", index.Tensors["output.weight"].Type, U32(2), "output.weight");
            Patch(copy, index.Tensors["output.weight"].Type, U32(99), () =>
                Refused(loader, copy, "unknown tensor type", EngineError.UnsupportedTensorType, "output.weight", FormatStatus.Partial, SupportStatus.Supported));
            const string scalingKey = "llama.rope.scaling.foo";
            var renamed = index.Metadata["general.sampling.top_p"];
            Check(renamed.KeyLength == scalingKey.Length, "unknown scaling key must preserve header size");
            Schema("unknown llama scaling flag", renamed.KeyBytes, Encoding.UTF8.GetBytes(scalingKey), scalingKey);
            Text("tokenizer.ggml.model", "fake", issueObject: "tokenizer.ggml.pre");
            Schema("tokenizer pre", AsciiByte(copy, index.Metadata["tokenizer.ggml.pre"].Value), [63], "tokenizer.ggml.pre");
            Schema("tokenizer token digest", AsciiByte(copy, index.Metadata["tokenizer.ggml.tokens"].FirstArrayValue!.Value), [63], "tokenizer.ggml.tokens");
            Schema("tokenizer merge digest", AsciiByte(copy, index.Metadata["tokenizer.ggml.merges"].FirstArrayValue!.Value), [63], "tokenizer.ggml.merges");
            long tokenType = index.Metadata["tokenizer.ggml.token_type"].FirstArrayValue!.Value;
            uint originalType; using (var stream = File.OpenRead(copy)) { stream.Position = tokenType; using var reader = new BinaryReader(stream); originalType = reader.ReadUInt32(); }
            Schema("tokenizer type digest", tokenType, U32(originalType + 1), "tokenizer.ggml.token_type");
            Schema("tokenizer type wire kind", index.Metadata["tokenizer.ggml.token_type"].Value, U32(4), "tokenizer.ggml.token_type");
            Schema("tokenizer BOS flag", index.Metadata["tokenizer.ggml.add_bos_token"].Value, [0], "tokenizer.ggml.add_bos_token");

            // Directory validation intentionally does not read payload values. A finite-schema
            // checkpoint with a NaN RMS vector reaches the actual constants builder after mapping.
            long norm = checked(index.DataOffset + (long)index.Tensors["output_norm.weight"].RelativeOffset);
            Patch(copy, norm, U32(0x7fc00000), () =>
            {
                Check(loader.Inspect(copy).Capability.Compute == SupportStatus.Supported, "norm payload corruption should reach constants building");
                Empty(loader, "norm NaN Inspect");
                try { using var unexpected = loader.Load(copy); throw new InvalidDataException("Nonfinite RMS constant loaded"); }
                catch (EngineException error) { Check(error.Code == EngineError.InvalidModelSchema && error.ObjectName == "norm", "norm constant failure diagnostic"); }
                Empty(loader, "norm NaN Load");
                // Exclusive reopen below also proves the failed Load released its file/mapping.
                Console.WriteLine("COMPATIBILITY norm NaN constants rollback: PASS");
            });
            using (var exclusive = new FileStream(copy, FileMode.Open, FileAccess.ReadWrite, FileShare.None))
                Check(exclusive.Length == new FileInfo(modelPath).Length, "rollback left checkpoint copy unavailable");
            using (var restored = loader.Load(copy))
            using (var session = restored.CreateJevOsSession())
                Check(session.TokenizePrompt("Hello.").Length > 0, "restored model failed real session creation after constants rollback");
            Empty(loader, "successful reuse after constants rollback");

            using (var cancelled = new CancellationTokenSource())
            {
                cancelled.Cancel();
                try { loader.Inspect(copy, cancelled.Token); throw new InvalidDataException("Pre-cancelled Inspect accepted"); }
                catch (OperationCanceledException error) { Check(error.CancellationToken == cancelled.Token, "Inspect cancellation token changed"); }
                Empty(loader, "pre-cancelled Inspect");
                try { using var unexpected = loader.Load(copy, cancelled.Token); throw new InvalidDataException("Pre-cancelled Load accepted"); }
                catch (OperationCanceledException error) { Check(error.CancellationToken == cancelled.Token, "Load cancellation token changed"); }
                Empty(loader, "pre-cancelled Load");
            }
            void BudgetRefusal(string name, long capacity)
            {
                var constrained = Loader(JevOsRuntime.CreateEngineOptions() with { MaxControlledBytes = capacity });
                using var constrainedScheduler = constrained.CpuScheduler;
                Refused(constrained, copy, name, EngineError.BudgetExceeded, "memory");
            }
            BudgetRefusal("parser admission budget", loader.ParseReservationBytes - 1);
            BudgetRefusal("adapter validation budget", loader.ParseReservationBytes + JevOsRuntime.Adapter.ValidationAllowanceBytes - 1);
            Check(baseline.EstimatedModelBytes > (ulong)(loader.ParseReservationBytes + JevOsRuntime.Adapter.ValidationAllowanceBytes), "resident budget test must pass validation first");
            var residentConstrained = Loader(JevOsRuntime.CreateEngineOptions() with { MaxControlledBytes = checked((long)baseline.EstimatedModelBytes!.Value - 1) });
            using (var residentScheduler = residentConstrained.CpuScheduler)
            {
                Check(residentConstrained.Inspect(copy).Capability.Compute == SupportStatus.Supported, "resident budget should admit directory validation");
                Empty(residentConstrained, "resident admission Inspect");
                try { using var unexpected = residentConstrained.Load(copy); throw new InvalidDataException("Resident budget admitted model"); }
                catch (EngineException error) { Check(error.Code == EngineError.BudgetExceeded && error.ObjectName == "memory", "resident budget diagnostic"); }
                Empty(residentConstrained, "resident admission Load");
                Console.WriteLine("COMPATIBILITY resident admission budget: PASS");
            }

#if JEVOS_Q4
            const uint otherType = 7;
            const uint wrongEmbedding = 2;
#else
            const uint otherType = 15;
            const uint wrongEmbedding = 12;
#endif
            Patch(copy, index.Metadata["general.file_type"].Value, U32(otherType), () =>
                Refused(loader, copy, "other quantization label", EngineError.UnsupportedProfile, "general.file_type", FormatStatus.Valid, SupportStatus.Supported));
            Schema("wrong embedding type", index.Tensors["token_embd.weight"].Type, U32(wrongEmbedding), "token_embd.weight");
            Schema("wrong K-quant layer", index.Tensors["blk.0.attn_v.weight"].Type, U32(12), "blk.0.attn_v.weight");
            string eventFixture = FindFixture();
            Refused(loader, eventFixture, "event JEV wrong adapter", EngineError.UnsupportedArchitecture, "general.architecture", FormatStatus.Valid, SupportStatus.Unsupported);
            string absentPath = Path.Combine(directory, "absent.gguf");
            Refused(loader, absentPath, "not found", EngineError.IoError, absentPath);
            Patch(copy, 0, [0, 0, 0, 0], () => Refused(loader, copy, "corrupt magic", EngineError.InvalidFormat, "header", FormatStatus.Invalid));
            // Truncate only the final test, since restoring the removed payload would require another full copy.
            using (var stream = new FileStream(copy, FileMode.Open, FileAccess.Write, FileShare.None)) stream.SetLength(24);
            Refused(loader, copy, "truncated header", EngineError.TruncatedFile, "metadata key", FormatStatus.Invalid);
            Empty(loader, "final compatibility state");
        }
        finally
        {
            try
            {
                // Recursive cleanup is restricted to the freshly allocated immediate child.
                if (!string.Equals(Path.GetDirectoryName(directory), Path.TrimEndingDirectorySeparator(temporaryRoot), StringComparison.OrdinalIgnoreCase) ||
                    !Path.GetFileName(directory).StartsWith("maomi-jevos-compat-", StringComparison.Ordinal))
                    throw new InvalidOperationException("Refusing cleanup outside the owned temporary directory.");
                Directory.Delete(directory, recursive: true);
            }
            finally { Check(Hash(modelPath) == JevOsRuntime.ModelSha256, "source checkpoint changed during compatibility checks"); }
        }
        return checks;
    }

    private static byte[] U32(uint value) { byte[] bytes = new byte[4]; BinaryPrimitives.WriteUInt32LittleEndian(bytes, value); return bytes; }
    private static byte[] U64(ulong value) { byte[] bytes = new byte[8]; BinaryPrimitives.WriteUInt64LittleEndian(bytes, value); return bytes; }
    private static void Patch(string path, long offset, byte[] replacement, Action test)
    {
        byte[] original = new byte[replacement.Length];
        using (var stream = new FileStream(path, FileMode.Open, FileAccess.ReadWrite, FileShare.None))
        { stream.Position = offset; stream.ReadExactly(original); if (original.SequenceEqual(replacement)) throw new InvalidDataException("Mutation must change bytes."); stream.Position = offset; stream.Write(replacement); }
        try { test(); }
        finally
        {
            using var stream = new FileStream(path, FileMode.Open, FileAccess.ReadWrite, FileShare.None);
            stream.Position = offset; stream.Write(original);
        }
    }
    private static long AsciiByte(string path, long stringValue)
    {
        using var stream = File.OpenRead(path); using var reader = new BinaryReader(stream);
        stream.Position = stringValue; int length = checked((int)reader.ReadUInt64()); long start = stream.Position;
        for (int i = 0; i < length; i++) { byte value = reader.ReadByte(); if (value < 128 && value != 63) return start + i; }
        throw new InvalidDataException("Expected a string with a mutable ASCII byte.");
    }
    private static string FindFixture()
    {
        foreach (string start in new[] { Directory.GetCurrentDirectory(), AppContext.BaseDirectory })
            for (DirectoryInfo? directory = new(start); directory is not null; directory = directory.Parent)
            { string path = Path.Combine(directory.FullName, "tests", "fixtures", "jev", "maomi-jev-reference.gguf"); if (File.Exists(path)) return path; }
        throw new FileNotFoundException("Run compatibility tests from the repository containing tests/fixtures/jev/maomi-jev-reference.gguf.");
    }

    private sealed record MetadataField(long KeyBytes, int KeyLength, long Value, uint Type, long? FirstArrayValue);
    private sealed record TensorField(long Dimensions, long Type, ulong RelativeOffset);
    private sealed class HeaderIndex
    {
        internal readonly Dictionary<string, MetadataField> Metadata = new(StringComparer.Ordinal);
        internal readonly Dictionary<string, TensorField> Tensors = new(StringComparer.Ordinal);
        internal long DataOffset;
        internal static HeaderIndex Read(string path)
        {
            using var stream = File.OpenRead(path); using var reader = new BinaryReader(stream, Encoding.UTF8);
            if (reader.ReadUInt32() != 0x46554747 || reader.ReadUInt32() != 3) throw new InvalidDataException("Expected GGUF v3 checkpoint.");
            ulong tensors = reader.ReadUInt64(), metadata = reader.ReadUInt64();
            HeaderIndex result = new(); uint alignment = 32;
            for (ulong i = 0; i < metadata; i++)
            {
                string key = ReadString(reader, out long keyBytes, out int keyLength);
                uint type = reader.ReadUInt32(); long value = stream.Position; long? first = null;
                if (type == 9)
                {
                    uint elementType = reader.ReadUInt32(); ulong count = reader.ReadUInt64(); first = count == 0 ? null : stream.Position;
                    for (ulong j = 0; j < count; j++) Skip(reader, elementType);
                }
                else Skip(reader, type);
                result.Metadata.Add(key, new(keyBytes, keyLength, value, type, first));
                if (key == "general.alignment") { long next = stream.Position; stream.Position = value; alignment = reader.ReadUInt32(); stream.Position = next; }
            }
            for (ulong i = 0; i < tensors; i++)
            {
                string name = ReadString(reader, out _, out _); uint dimensions = reader.ReadUInt32(); long shape = stream.Position;
                stream.Position += checked(dimensions * 8); long type = stream.Position; reader.ReadUInt32(); ulong offset = reader.ReadUInt64();
                result.Tensors.Add(name, new(shape, type, offset));
            }
            result.DataOffset = checked((stream.Position + alignment - 1) / alignment * alignment);
            return result;
        }
        private static string ReadString(BinaryReader reader, out long bytes, out int length)
        { length = checked((int)reader.ReadUInt64()); bytes = reader.BaseStream.Position; byte[] data = reader.ReadBytes(length); if (data.Length != length) throw new EndOfStreamException(); return Encoding.UTF8.GetString(data); }
        private static void Skip(BinaryReader reader, uint type)
        {
            int size = type switch { 0 or 1 or 7 => 1, 2 or 3 => 2, 4 or 5 or 6 => 4, 10 or 11 or 12 => 8, 8 => checked((int)reader.ReadUInt64()), _ => throw new InvalidDataException("Unexpected header value type.") };
            reader.BaseStream.Position = checked(reader.BaseStream.Position + size);
        }
    }
}
