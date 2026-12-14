using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text.Json;

namespace Maomi.LLM.Runtime.Tests;

// These are asset integrity checks, deliberately not a GGUF parser or parser acceptance tests.
internal static class FixtureManifestTests
{
    internal static IReadOnlyList<TestCase> All { get; } =
    [
        new("inventory-and-error-contract", Inventory),
        new("asset-lengths-and-sha256", Digests),
        new("handwritten-byte-constants", ManualConstants),
        new("independent-tool-provenance", ToolProvenance),
    ];

    private static JsonDocument ReadManifest(TestContext context) =>
        JsonDocument.Parse(File.ReadAllBytes(context.GetFixturePath("gguf/manifest.json")));

    private static void Inventory(TestContext context)
    {
        using JsonDocument document = ReadManifest(context);
        AssertEx.Equal(1, document.RootElement.GetProperty("schemaVersion").GetInt32());
        HashSet<string> files = new(StringComparer.Ordinal);
        HashSet<string> required = new(StringComparer.Ordinal)
        {
            "manual-i8.gguf", "official-f32.gguf", "truncated-header.gguf", "truncated-string.gguf",
            "truncated-directory.gguf", "truncated-data.gguf", "tensor-count-limit.gguf",
            "metadata-count-limit.gguf", "string-length-limit.gguf", "duplicate-key.gguf",
            "duplicate-tensor.gguf", "overlapping-tensors.gguf", "unknown-metadata-type.gguf",
            "unknown-tensor-type.gguf", "unaligned-offset.gguf", "dimension-overflow.gguf",
            "zero-dimension.gguf", "zero-dimension-count.gguf", "alignment-zero.gguf",
            "alignment-not-multiple-eight.gguf", "alignment-limit.gguf", "version-two.gguf",
            "big-endian.gguf", "split-model.gguf", "wrong-magic.gguf", "alignment-wrong-type.gguf",
        };
        HashSet<string> errors = new(StringComparer.Ordinal)
        {
            "InvalidFormat", "TruncatedFile", "LimitExceeded", "UnsupportedVersion",
            "UnsupportedEndian", "UnsupportedSplitModel", "UnsupportedTensorType",
        };
        int valid = 0;
        foreach (JsonElement item in document.RootElement.GetProperty("fixtures").EnumerateArray())
        {
            string name = item.GetProperty("file").GetString()!;
            AssertEx.Equal(name, Path.GetFileName(name), "Fixture name must be a bare filename.");
            AssertEx.True(files.Add(name), $"Duplicate manifest entry: {name}");
            AssertEx.True(!string.IsNullOrWhiteSpace(item.GetProperty("description").GetString()));
            string? code = item.GetProperty("expectedError").GetString();
            if (item.GetProperty("kind").GetString() == "valid")
            {
                valid++;
                AssertEx.True(code is null, $"Valid fixture has an error: {name}");
            }
            else
            {
                AssertEx.Equal("negative", item.GetProperty("kind").GetString());
                AssertEx.True(code is not null && errors.Contains(code), $"Unknown error contract: {name}");
            }
        }
        AssertEx.Equal(2, valid);
        AssertEx.True(required.IsSubsetOf(files), "Required independent cases are missing.");
        HashSet<string> diskFiles = Directory.EnumerateFiles(context.GetFixturePath("gguf"), "*.gguf")
            .Select(path => Path.GetFileName(path)).ToHashSet(StringComparer.Ordinal);
        AssertEx.True(files.SetEquals(diskFiles), "Manifest must cover exactly the GGUF files on disk.");
    }

    private static void Digests(TestContext context)
    {
        using JsonDocument document = ReadManifest(context);
        foreach (JsonElement item in document.RootElement.GetProperty("fixtures").EnumerateArray())
        {
            string name = item.GetProperty("file").GetString()!;
            byte[] data = File.ReadAllBytes(context.GetFixturePath($"gguf/{name}"));
            AssertEx.Equal(item.GetProperty("length").GetInt64(), data.LongLength, $"Length: {name}");
            string expected = item.GetProperty("sha256").GetString()!;
            AssertEx.Equal(64, expected.Length);
            AssertEx.Equal(expected, Convert.ToHexStringLower(SHA256.HashData(data)), $"SHA256: {name}");
        }
    }

    private static void ManualConstants(TestContext context)
    {
        byte[] data = File.ReadAllBytes(context.GetFixturePath("gguf/manual-i8.gguf"));
        // Independent literal oracle: no generator imports, no production exporter/reader.
        byte[] expected = Convert.FromHexString(
            "474755460300000001000000000000000100000000000000" +
            "140000000000000067656E6572616C2E617263686974656374757265" +
            "08000000070000000000000066697874757265" +
            "010000000000000078010000000400000000000000180000000000000000000000" +
            "000000000000000000000000000000000000000000000000" +
            "807F00FF");
        AssertEx.Equal(132, data.Length);
        AssertEx.True(data.AsSpan().SequenceEqual(expected), "Manual byte oracle differs.");
        AssertEx.Equal(24U, BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan(92, 4)));
        AssertEx.Equal(4UL, BinaryPrimitives.ReadUInt64LittleEndian(data.AsSpan(84, 8)));
        AssertEx.Equal(0UL, BinaryPrimitives.ReadUInt64LittleEndian(data.AsSpan(96, 8)));
        AssertEx.True(data.AsSpan(104, 24).IndexOfAnyExcept((byte)0) < 0);
    }

    private static void ToolProvenance(TestContext context)
    {
        using JsonDocument document = ReadManifest(context);
        JsonElement tool = document.RootElement.GetProperty("referenceTool");
        AssertEx.Equal("gguf", tool.GetProperty("package").GetString());
        AssertEx.Equal("0.19.0", tool.GetProperty("version").GetString());
        AssertEx.True(tool.GetProperty("readBackVerified").GetBoolean());
        AssertEx.True(tool.GetProperty("dependencies").GetArrayLength() > 0);
        foreach (JsonElement wheel in tool.GetProperty("wheels").EnumerateArray())
            AssertEx.Equal(64, wheel.GetProperty("sha256").GetString()!.Length);
        byte[] data = File.ReadAllBytes(context.GetFixturePath("gguf/official-f32.gguf"));
        AssertEx.Equal("8693a645da8f159dfcdb1b6262e3bfb840725be97b8d50e8b41cbf1b17b35e32",
            Convert.ToHexStringLower(SHA256.HashData(data)));
        AssertEx.True(data.AsSpan(0, 4).SequenceEqual("GGUF"u8));
        AssertEx.Equal(3U, BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan(4, 4)));
        AssertEx.Equal(1UL, BinaryPrimitives.ReadUInt64LittleEndian(data.AsSpan(8, 8)));
        string source = File.ReadAllText(context.GetFixturePath("gguf/SOURCE.md"));
        AssertEx.True(source.Contains("4b326040f9303c302abf1ab9703261be2286b167", StringComparison.Ordinal));
        AssertEx.True(source.Contains("64caa0360e093f1ff66bfa67016d24879b8d23acaf11095c0410ab778a2cb2a9", StringComparison.Ordinal));
        AssertEx.True(source.Contains("b9d78326a718c78caadb2d64663026853f3995587bbce6faf1a35baf1057cbc1", StringComparison.Ordinal));
    }
}
