using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;

namespace Maomi.LLM.Runtime.Models.Embedding.MiniLM;

/// <summary>Native source bindings for the existing frozen MiniLM execution contract.</summary>
internal static class BertSafetensorsProfile
{
    internal static BertProfile? Validate(ModelValidationContext context, CancellationToken ct, bool packed = false)
    {
        if (!BitConverter.IsLittleEndian)
        { context.Diagnostics.Add(EngineError.UnsupportedEndian, "endianness", null, "Native MiniLM requires little endian."); return null; }
        // Pin config/tokenizer rules before applying the existing tokenizer and kernels.
        // Weights are shape/dtype validated and mapped directly, never rewritten to GGUF.
        foreach (var (name, size, sha) in new[] {
            ("config.json", 65536, "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41"),
            ("tokenizer.json", 512*1024, "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037") })
        {
            var bytes = context.ReadCompanionFile(name, size, ct);
            ct.ThrowIfCancellationRequested();
            if (Convert.ToHexStringLower(SHA256.HashData(bytes.Span)) != sha)
            { context.Diagnostics.Add(EngineError.UnsupportedProfile, name, null, "Native BERT requires the frozen MiniLM-L6-v2 configuration and tokenizer assets."); return null; }
        }
        var vocabularyBytes = context.ReadCompanionFile("vocab.txt", 256*1024, ct);
        if (Convert.ToHexStringLower(SHA256.HashData(vocabularyBytes.Span)) != "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3")
        { context.Diagnostics.Add(EngineError.InvalidModelSchema, "vocab.txt", null, "Vocabulary does not match MiniLM-L6-v2 token IDs."); return null; }
        string[] words = Encoding.UTF8.GetString(vocabularyBytes.Span).TrimEnd('\n').Split('\n');
        if (words.Length != BertProfile.Vocabulary)
        { context.Diagnostics.Add(EngineError.InvalidModelSchema, "vocab.txt", null, "MiniLM vocabulary size mismatch."); return null; }
        var doc = context.Document;
        var specs = BertProfile.Specs();
        var tensors = new GgufTensorInfo[specs.Count];
        var lookup = doc.Tensors.ToDictionary(t => t.Name, StringComparer.Ordinal);
        int before = context.Diagnostics.Count;
        if (lookup.Count != specs.Count + 1)
            context.Diagnostics.Add(EngineError.InvalidModelSchema, "tensors", null, "Native MiniLM requires exactly 103 F32 weights and one position-ID tensor.");
        for (int i = 0; i < specs.Count; i++)
        {
            ct.ThrowIfCancellationRequested();
            var spec = specs[i];
            if (!lookup.TryGetValue(spec.Name, out var tensor) || !BertTensorShape.Matches(tensor.Dimensions, spec.Shape))
                context.Diagnostics.Add(EngineError.InvalidModelSchema, spec.Name, null, "Native MiniLM tensor shape/name mismatch.");
            else if (tensor.SourceDtype != "F32" || tensor.Type != 0)
                context.Diagnostics.Add(EngineError.UnsupportedTensorType, spec.Name, null, "Native MiniLM currently executes F32 safetensors weights.");
            else tensors[i] = tensor;
        }
        if (!lookup.TryGetValue("embeddings.position_ids", out var ids) || ids.SourceDtype != "I64" ||
            !ids.Dimensions.SequenceEqual(new ulong[] { 512, 1 }) || ids.ByteLength != 4096)
            context.Diagnostics.Add(EngineError.InvalidModelSchema, "embeddings.position_ids", null, "Expected I64 position IDs [1,512].");
        else
        {
            Span<byte> positions = stackalloc byte[4096];
            context.ReadTensorBytes(ids, 0, positions, ct);
            for (int i = 0; i < 512; i++)
                if (BinaryPrimitives.ReadInt64LittleEndian(positions[(i*8)..]) != i)
                { context.Diagnostics.Add(EngineError.InvalidModelSchema, ids.Name, null, "Position IDs must be 0 through 511."); break; }
        }
        ct.ThrowIfCancellationRequested();
        if (context.Diagnostics.Count != before) return null;
        var vocabulary = new GgufValue[words.Length];
        for (int i = 0; i < words.Length; i++)
        {
            if ((i & 255) == 0) ct.ThrowIfCancellationRequested();
            vocabulary[i] = GgufValue.FromString(words[i]);
        }
        return new(tensors, Array.AsReadOnly(vocabulary), native: true, packed: packed);
    }
}
