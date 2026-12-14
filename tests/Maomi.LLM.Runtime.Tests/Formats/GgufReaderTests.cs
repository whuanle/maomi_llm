using Maomi.LLM.Runtime.Formats.Gguf;
using System.Buffers.Binary;
using System.Text.Json;

namespace Maomi.LLM.Runtime.Tests.Formats;

internal static class GgufReaderTests
{
    internal static IReadOnlyList<TestCase> All { get; } =
    [
        new("manual-i8-directory", Manual),
        new("manifest-26-actual-results", Manifest),
        new("official-f32-directory-and-values", Official),
        new("every-truncation-position", Truncations),
        new("immutable-results", Immutable),
        new("unknown-layout-partial-and-known-range-checks", Partial),
        .. GgufMetadataTests.All,
        .. GgufRangeTests.All,
        .. GgufStreamTests.All,
    ];

    private static void Manual(TestContext context)
    {
        using FileStream stream = File.OpenRead(context.GetFixturePath("gguf/manual-i8.gguf"));
        GgufDocument document = GgufReader.Read(stream);
        AssertEx.Equal(128UL, document.DataOffset);
        AssertEx.Equal(4UL, document.KnownWeightBytes);
        AssertEx.Equal("x", document.Tensors[0].Name);
        AssertEx.Equal(24U, document.Tensors[0].Type);
        AssertEx.Equal(4UL, document.Tensors[0].Dimensions[0]);
        AssertEx.Equal(4UL, document.WeightBytes);
        AssertEx.Equal("fixture", document.Metadata["general.architecture"].Value);
        AssertEx.Equal(0, document.Issues.Count);
        AssertEx.True(stream.CanRead);
    }

    private static void Manifest(TestContext context)
    {
        using JsonDocument manifest = JsonDocument.Parse(File.ReadAllBytes(context.GetFixturePath("gguf/manifest.json")));
        int count = 0, valid = 0, negative = 0;
        foreach (JsonElement fixture in manifest.RootElement.GetProperty("fixtures").EnumerateArray())
        {
            count++;
            string name = fixture.GetProperty("file").GetString()!;
            using FileStream stream = File.OpenRead(context.GetFixturePath($"gguf/{name}"));
            string? expected = fixture.GetProperty("expectedError").GetString();
            if (expected is null)
            {
                GgufDocument document = GgufReader.Read(stream);
                AssertEx.True(document.HasCompleteTensorRanges, name);
                valid++;
            }
            else if (expected == "UnsupportedTensorType")
            {
                GgufDocument document = GgufReader.Read(stream);
                AssertEx.Equal(expected, document.Issues[0].Code.ToString());
                AssertEx.Equal("x", document.Issues[0].ObjectName);
                AssertEx.Equal(92UL, document.Issues[0].Offset);
                AssertEx.True(!document.HasCompleteTensorRanges && document.WeightBytes is null);
                negative++;
            }
            else
            {
                EngineException error = AssertEx.ThrowsWithCode<EngineException, string>(() => GgufReader.Read(stream),
                    static e => e.Code.ToString(), expected);
                AssertEx.True(!string.IsNullOrWhiteSpace(error.ObjectName), name);
                AssertEx.True(error.Offset.HasValue && error.Offset <= (ulong)stream.Length, name);
                // Independent wire-position oracle from SOURCE's literal directory and splices.
                (ulong Offset, string Object) diagnostic = name switch
                {
                    "truncated-header.gguf" => (16, "metadata_count"),
                    "truncated-string.gguf" => (64, "general.architecture"),
                    "truncated-directory.gguf" => (96, "x"),
                    "truncated-data.gguf" => (71, "x"),
                    "tensor-count-limit.gguf" => (8, "tensor_count"),
                    "metadata-count-limit.gguf" => (16, "metadata_count"),
                    "string-length-limit.gguf" => (56, "general.architecture"),
                    "unknown-metadata-type.gguf" => (52, "general.architecture"),
                    "unaligned-offset.gguf" => (104, "x"),
                    "zero-dimension.gguf" => (92, "x"),
                    "version-two.gguf" => (4, "header"), "wrong-magic.gguf" => (0, "header"),
                    "duplicate-key.gguf" => (99, "general.architecture"),
                    "duplicate-tensor.gguf" => (113, "x"),
                    "overlapping-tensors.gguf" => (104, "y"),
                    "dimension-overflow.gguf" => (100, "x"),
                    "zero-dimension-count.gguf" => (84, "x"),
                    "alignment-zero.gguf" or "alignment-wrong-type.gguf" or "alignment-limit.gguf" or "alignment-not-multiple-eight.gguf" => (104, "general.alignment"),
                    "split-model.gguf" => (96, "split.count"), "big-endian.gguf" => (4, "header"),
                    _ => throw new TestFailureException($"Missing diagnostic oracle for {name}"),
                };
                AssertEx.Equal(diagnostic.Offset, error.Offset, name);
                AssertEx.Equal(diagnostic.Object, error.ObjectName, name);
                negative++;
            }
        }
        AssertEx.Equal(26, count); AssertEx.Equal(2, valid); AssertEx.Equal(24, negative);
    }

    private static void Official(TestContext context)
    {
        using FileStream stream = File.OpenRead(context.GetFixturePath("gguf/official-f32.gguf"));
        GgufDocument document = GgufReader.Read(stream);
        AssertEx.Equal(128UL, document.DataOffset);
        AssertEx.Equal(16UL, document.WeightBytes);
        AssertEx.Equal(0U, document.Tensors[0].Type);
        AssertEx.Equal(4UL, document.Tensors[0].ElementCount);
        AssertEx.Equal(16UL, document.Tensors[0].ByteLength);
        stream.Position = 128;
        byte[] bytes = new byte[16]; stream.ReadExactly(bytes);
        float[] expected = [-1f, 0f, 0.5f, 2f];
        for (int i = 0; i < 4; i++) AssertEx.Equal(expected[i], BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(i * 4))));
    }

    private static void Truncations(TestContext context)
    {
        foreach (string file in new[] { "manual-i8.gguf", "official-f32.gguf" })
        {
            byte[] bytes = File.ReadAllBytes(context.GetFixturePath($"gguf/{file}"));
            // Official writer's 16 trailing padding bytes are optional; its required payload ends at 144.
            int required = file == "manual-i8.gguf" ? 132 : 144;
            for (int length = 0; length < required; length++)
            {
                using MemoryStream stream = new(bytes, 0, length, writable: false);
                EngineException error = AssertEx.ThrowsWithCode<EngineException, EngineError>(() => GgufReader.Read(stream), static e => e.Code, EngineError.TruncatedFile);
                AssertEx.True(error.Offset.HasValue && error.Offset <= (ulong)length, $"{file} length={length}");
                AssertEx.True(!string.IsNullOrEmpty(error.ObjectName));
            }
            for (int length = required; length <= bytes.Length; length++)
            {
                using MemoryStream stream = new(bytes, 0, length, writable: false);
                AssertEx.True(GgufReader.Read(stream).HasCompleteTensorRanges);
            }
        }
        byte[] arrayBytes = GgufTestBytes.Build([new("array", 9, w =>
        {
            w.Write(9U); w.Write(1UL); w.Write(8U); w.Write(2UL);
            GgufTestBytes.String(w, "abc"); GgufTestBytes.String(w, "多字节");
        })]);
        for (int length = 0; length < arrayBytes.Length; length++)
            GgufTestBytes.Fails(arrayBytes[..length], EngineError.TruncatedFile);
    }

    private static void Immutable(TestContext context)
    {
        GgufDocument document = GgufTestBytes.Parse(GgufTestBytes.Build([new("a", 9, w => { w.Write(0U); w.Write(1UL); w.Write((byte)1); })], [new("x", [4], 24, 0)], payloadBytes: 4));
        AssertEx.Throws<NotSupportedException>(() => ((IDictionary<string, GgufValue>)document.Metadata).Clear());
        AssertEx.Throws<NotSupportedException>(() => ((IList<GgufTensorInfo>)document.Tensors).Clear());
        AssertEx.Throws<NotSupportedException>(() => ((IList<ulong>)document.Tensors[0].Dimensions)[0] = 0);
        AssertEx.Throws<NotSupportedException>(() => ((IList<GgufValue>)document.Metadata["a"].Items).Clear());
        AssertEx.True(document.Metadata["a"].Value is not GgufValue[]);
        AssertEx.Throws<NotSupportedException>(() => ((IList<GgufIssue>)document.Issues).Clear());
    }

    private static void Partial(TestContext context)
    {
        byte[] bytes = GgufTestBytes.Build([], [new("unknown", [4], uint.MaxValue, 0), new("known", [4], 24, 32)], payloadBytes: 36);
        GgufDocument document = GgufTestBytes.Parse(bytes);
        AssertEx.Equal(4UL, document.KnownWeightBytes); AssertEx.True(document.WeightBytes is null);
        AssertEx.Equal(EngineError.UnsupportedTensorType, document.Issues[0].Code);
        AssertEx.True(document.Tensors[0].ByteLength is null);
        GgufTestBytes.Fails(bytes[..^1], EngineError.TruncatedFile, "known");
        GgufTestBytes.Fails(GgufTestBytes.Build([], [new("unknown", [4], 999, 0), new("a", [4], 24, 32), new("b", [4], 24, 32)], payloadBytes: 36), EngineError.InvalidFormat, "b");
    }
}
