using Maomi.LLM.Runtime.Formats.Gguf;
using static Maomi.LLM.Runtime.Tests.Formats.GgufTestBytes;

namespace Maomi.LLM.Runtime.Tests.Formats;

internal static class GgufRangeTests
{
    internal static IReadOnlyList<TestCase> All { get; } =
    [
        new("plain-and-quantized-layouts", Layouts),
        new("quantization-row-rule", Rows),
        new("dimension-and-byte-product-overflow", Overflow),
        new("offset-overflow-alignment-and-overlap", Offsets),
        new("non-power-two-alignment-and-boundaries", Alignment),
        new("tensor-count-limit-boundary", TensorCounts),
        new("dimension-order-and-shape-limits", Dimensions),
        new("unsupported-endian-version-split-policy", Unsupported),
        new("tensor-name-role-format-boundaries", TensorNames),
    ];

    private static void Layouts(TestContext context)
    {
        foreach ((uint type, int size) in new (uint, int)[] { (11, 110), (12, 144), (13, 176), (14, 210) })
        {
            byte[] bytes = Build([], [new("k", [256, 2], type, 0)], payloadBytes: size * 2);
            AssertEx.Equal((ulong)(size * 2), Parse(bytes).WeightBytes);
            Fails(bytes[..^1], EngineError.TruncatedFile, "k");
            Fails(Build([], [new("k", [128, 4], type, 0)], payloadBytes: size * 2), EngineError.InvalidFormat, "k");
        }
        foreach ((uint type, int length) in new (uint, int)[] { (24, 64), (26, 256), (0, 256), (1, 128), (8, 68), (6, 44), (2, 36) })
        {
            byte[] bytes = Build([], [new("x", [32, 2], type, 0)], payloadBytes: length);
            GgufDocument document = Parse(bytes);
            AssertEx.Equal((ulong)length, document.WeightBytes);
            AssertEx.Equal(64UL, document.Tensors[0].ElementCount);
            AssertEx.Equal((ulong)length, document.Tensors[0].ByteLength);
            // Q versions intentionally remain for schema/compute compatibility, not guessed here.
            AssertEx.True(document.HasCompleteTensorRanges);
            Fails(bytes[..^1], EngineError.TruncatedFile, "x");
        }
    }

    private static void Rows(TestContext context)
    {
        foreach (uint type in new uint[] { 8, 6, 2 })
        {
            Fails(Build([], [new("x", [16, 2], type, 0)], payloadBytes: 34), EngineError.InvalidFormat, "x");
            Fails(Build([], [new("x", [31, 32], type, 0)], payloadBytes: 2048), EngineError.InvalidFormat, "x");
        }
    }

    private static void Overflow(TestContext context)
    {
        Fails(Build([], [new("x", [1UL << 63, 2], 24, 0)]), EngineError.InvalidFormat, "x");
        Fails(Build([], [new("x", [ulong.MaxValue], 0, 0)]), EngineError.InvalidFormat, "x");
        // A valid uint64 product still cannot fit a seekable stream range.
        Fails(Build([], [new("x", [ulong.MaxValue], 24, 0)]), EngineError.InvalidFormat, "x");
        Fails(Build([], [new("x", [1UL << 63], 24, 0)]), EngineError.TruncatedFile, "x");
    }

    private static void Offsets(TestContext context)
    {
        Fails(Build([], [new("x", [4], 24, ulong.MaxValue - 31)]), EngineError.InvalidFormat, "x");
        Fails(Build([], [new("x", [4], 999, ulong.MaxValue - 31)]), EngineError.InvalidFormat, "x");
        Fails(Build([], [new("x", [4], 24, 1)], payloadBytes: 8), EngineError.InvalidFormat, "x");
        Fails(Build([], [new("a", [64], 24, 0), new("b", [4], 24, 32)], payloadBytes: 64), EngineError.InvalidFormat, "b");
        // Directory may be out of offset order; touching boundaries are legal.
        AssertEx.Equal(64UL, Parse(Build([], [new("b", [32], 24, 32), new("a", [32], 24, 0)], payloadBytes: 64)).WeightBytes);
        Fails(Build([], [new("x", [4], 999, 32)]), EngineError.TruncatedFile, "x");
    }

    private static void Alignment(TestContext context)
    {
        byte[] nonPowerTwo = Build([new("general.alignment", 4, w => w.Write(24U))], [new("x", [4], 24, 24)], alignment: 24, payloadBytes: 28);
        GgufDocument document = Parse(nonPowerTwo);
        AssertEx.Equal(24U, document.Alignment);
        AssertEx.Equal(0UL, document.DataOffset % 24);
        foreach (uint alignment in new uint[] { 4088, 4096, 4104 })
        {
            byte[] bytes = Build([new("general.alignment", 4, w => w.Write(alignment))], [new("x", [4], 24, 0)], alignment, 4);
            if (alignment <= 4096) AssertEx.Equal(alignment, Parse(bytes).Alignment);
            else Fails(bytes, EngineError.LimitExceeded, "general.alignment");
        }
        foreach (uint alignment in new uint[] { 0, 1, 4095, 4097 })
            Fails(Build([new("general.alignment", 4, w => w.Write(alignment))]), EngineError.InvalidFormat, "general.alignment");
    }

    private static void TensorCounts(TestContext context)
    {
        for (int count = 1; count <= 3; count++)
        {
            Tensor[] tensors = Enumerable.Range(0, count).Select(i => new Tensor($"x{i}", [1], 24, (ulong)i * 32)).ToArray();
            byte[] bytes = Build([], tensors, payloadBytes: count * 32);
            GgufReadLimits limits = new() { MaxTensorCount = 2 };
            if (count <= 2) AssertEx.Equal(count, Parse(bytes, limits).Tensors.Count);
            else Fails(bytes, EngineError.LimitExceeded, "tensor_count", limits);
        }
    }

    private static void Dimensions(TestContext context)
    {
        GgufDocument document = Parse(Build([], [new("x", [2, 3, 4, 5], 24, 0)], payloadBytes: 120));
        AssertEx.True(document.Tensors[0].Dimensions.SequenceEqual(new ulong[] { 2, 3, 4, 5 }));
        AssertEx.Equal(120UL, document.WeightBytes);
        foreach (ulong[] dimensions in new ulong[][] { [], [0], [1, 0], [1, 1, 1, 1, 1] })
            Fails(Build([], [new("x", dimensions, 24, 0)], payloadBytes: 4), EngineError.InvalidFormat, "x");
    }

    private static void Unsupported(TestContext context)
    {
        byte[] bytes = Build([]); "FUGG"u8.CopyTo(bytes); Fails(bytes, EngineError.UnsupportedEndian, "header");
        foreach (uint version in new uint[] { 0, 1, 2, 4, uint.MaxValue })
        {
            bytes = Build([]); System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(4), version);
            EngineException error = Fails(bytes, EngineError.UnsupportedVersion, "header"); AssertEx.Equal(4UL, error.Offset);
        }
        Fails(Build([new("split.no", 2, w => w.Write((ushort)0))]), EngineError.UnsupportedSplitModel, "split.no");
        Fails(Build([new("split.count", 2, w => w.Write((ushort)1))]), EngineError.UnsupportedSplitModel, "split.count");
    }

    private static void TensorNames(TestContext context)
    {
        foreach (string name in new[] { new string('a', 63), new string('a', 64), new string('中', 21) + "a" })
            AssertEx.Equal(name, Parse(Build([], [new(name, [1], 24, 0)], payloadBytes: 1)).Tensors[0].Name);
        Fails(Build([], [new(new string('a', 65), [1], 24, 0)], payloadBytes: 1), EngineError.InvalidFormat, "tensor name");
        Fails(Build([], [new("", [1], 24, 0)], payloadBytes: 1), EngineError.InvalidFormat, "tensor name");
        byte[] bytes = Build([], [new("x", [1], 24, 0)], payloadBytes: 1);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt64LittleEndian(bytes.AsSpan(24), 65UL);
        Fails(bytes, EngineError.InvalidFormat, "tensor name", new() { MaxStringBytes = 1 });
        bytes = Build([], [new("x", [1], 24, 0)], payloadBytes: 1); bytes[32] = 0xFF;
        Fails(bytes, EngineError.InvalidFormat, "tensor name");
    }
}
