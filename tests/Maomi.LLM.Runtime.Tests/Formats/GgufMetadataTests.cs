using Maomi.LLM.Runtime.Formats.Gguf;
using static Maomi.LLM.Runtime.Tests.Formats.GgufTestBytes;

namespace Maomi.LLM.Runtime.Tests.Formats;

internal static class GgufMetadataTests
{
    internal static IReadOnlyList<TestCase> All { get; } =
    [
        new("all-scalar-types-exact-extremes", Scalars),
        new("empty-and-nested-arrays", Arrays),
        new("invalid-bool-and-utf8", Malformed),
        new("array-count-and-depth-boundaries", ArrayLimits),
        new("string-and-count-limit-boundaries", StringCountLimits),
        new("cumulative-allocation-boundary", Budget),
        new("architecture-schema-and-unknown-keys", Architecture),
        new("huge-lengths-rejected-before-payload", Huge),
        new("key-role-format-length-and-syntax", KeyRole),
    ];

    private static void Scalars(TestContext context)
    {
        (uint Type, object Value, Action<BinaryWriter> Write)[] samples =
        [
            (0, byte.MaxValue, w => w.Write(byte.MaxValue)), (1, sbyte.MinValue, w => w.Write(sbyte.MinValue)),
            (2, ushort.MaxValue, w => w.Write(ushort.MaxValue)), (3, short.MinValue, w => w.Write(short.MinValue)),
            (4, uint.MaxValue, w => w.Write(uint.MaxValue)), (5, int.MinValue, w => w.Write(int.MinValue)),
            (6, -float.MaxValue, w => w.Write(-float.MaxValue)), (7, true, w => w.Write((byte)1)),
            (8, "你好🙂", w => String(w, "你好🙂")), (10, ulong.MaxValue, w => w.Write(ulong.MaxValue)),
            (11, long.MinValue, w => w.Write(long.MinValue)), (12, -double.MaxValue, w => w.Write(-double.MaxValue)),
            (1, sbyte.MaxValue, w => w.Write(sbyte.MaxValue)), (3, short.MaxValue, w => w.Write(short.MaxValue)),
            (5, int.MaxValue, w => w.Write(int.MaxValue)), (11, long.MaxValue, w => w.Write(long.MaxValue)),
            (7, false, w => w.Write((byte)0)), (8, "", w => String(w, "")),
            (6, float.PositiveInfinity, w => w.Write(float.PositiveInfinity)), (12, double.NaN, w => w.Write(double.NaN)),
            (6, float.MaxValue, w => w.Write(float.MaxValue)), (12, double.MaxValue, w => w.Write(double.MaxValue)),
        ];
        Metadata[] entries = samples.Select((s, i) => new Metadata($"v{i}", s.Type, s.Write)).ToArray();
        GgufDocument document = Parse(Build(entries));
        for (int i = 0; i < samples.Length; i++)
        {
            GgufValue value = document.Metadata[$"v{i}"];
            AssertEx.Equal(samples[i].Type, (uint)value.Type);
            AssertEx.Equal(samples[i].Value, value.Value); // Also proves exact boxed signedness/width.
            GgufDocument array = Parse(Build([new("array", 9, w =>
            {
                w.Write(samples[i].Type); w.Write(1UL); samples[i].Write(w);
            })]));
            AssertEx.Equal(samples[i].Value, array.Metadata["array"].Items[0].Value);
        }
        foreach (uint type in new uint[] { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 })
        {
            GgufDocument empty = Parse(Build([new("a", 9, w => { w.Write(type); w.Write(0UL); })]));
            AssertEx.Equal((GgufValueType)type, empty.Metadata["a"].ElementType);
            AssertEx.Equal(0, empty.Metadata["a"].Items.Count);
        }
    }

    private static void Arrays(TestContext context)
    {
        GgufDocument document = Parse(Build([new("a", 9, w =>
        {
            w.Write(9U); w.Write(2UL);
            w.Write(8U); w.Write(2UL); String(w, ""); String(w, "保留");
            w.Write(3U); w.Write(2UL); w.Write(short.MinValue); w.Write(short.MaxValue);
        })]));
        GgufValue array = document.Metadata["a"];
        AssertEx.Equal(GgufValueType.Array, array.ElementType);
        AssertEx.Equal("保留", array.Items[0].Items[1].Value);
        AssertEx.Equal(short.MinValue, (short)array.Items[1].Items[0].Value);
        AssertEx.Equal(short.MaxValue, (short)array.Items[1].Items[1].Value);
    }

    private static void Malformed(TestContext context)
    {
        Fails(Build([new("bool", 7, w => w.Write((byte)2))]), EngineError.InvalidFormat, "bool");
        foreach (byte[] bad in new byte[][] { [0xFF], [0xC0, 0xAF], [0xED, 0xA0, 0x80], [0xE2, 0x82] })
            Fails(Build([new("utf8", 8, w => { w.Write((ulong)bad.Length); w.Write(bad); })]), EngineError.InvalidFormat, "utf8");
        byte[] key = Build([new("k", 0, w => w.Write((byte)0))]); key[32] = 0xFF;
        Fails(key, EngineError.InvalidFormat, "metadata key");
        Fails(Build([new("array", 9, w => { w.Write(uint.MaxValue); w.Write(0UL); })]), EngineError.InvalidFormat, "array");
    }

    private static void ArrayLimits(TestContext context)
    {
        for (int count = 2; count <= 4; count++)
        {
            byte[] bytes = Build([new("a", 9, w => { w.Write(0U); w.Write((ulong)count); for (int i = 0; i < count; i++) w.Write((byte)i); })]);
            GgufReadLimits limits = new() { MaxArrayElements = 3 };
            if (count <= 3) AssertEx.Equal(count, Parse(bytes, limits).Metadata["a"].Items.Count);
            else Fails(bytes, EngineError.LimitExceeded, "a", limits);
        }
        for (int depth = 15; depth <= 17; depth++)
        {
            byte[] bytes = Build([new("a", 9, w =>
            {
                for (int i = 1; i < depth; i++) { w.Write(9U); w.Write(1UL); }
                w.Write(0U); w.Write(0UL);
            })]);
            if (depth <= 16) AssertEx.True(Parse(bytes).HasCompleteTensorRanges);
            else Fails(bytes, EngineError.LimitExceeded, "a");
        }
        byte[] nested = Build([new("a", 9, w => { w.Write(9U); w.Write(1UL); w.Write(0U); w.Write(3UL); w.Write(new byte[3]); })]);
        Fails(nested, EngineError.LimitExceeded, "a", new() { MaxArrayElements = 3 });
        AssertEx.Equal(3, Parse(nested, new() { MaxArrayElements = 4 }).Metadata["a"].Items[0].Items.Count);
    }

    private static void StringCountLimits(TestContext context)
    {
        for (int size = 7; size <= 9; size++)
        {
            byte[] bytes = Build([new("s", 8, w => String(w, new string('x', size)))]);
            GgufReadLimits limits = new() { MaxStringBytes = 8 };
            if (size <= 8) AssertEx.Equal(size, ((string)Parse(bytes, limits).Metadata["s"].Value).Length);
            else Fails(bytes, EngineError.LimitExceeded, "s", limits);
        }
        // Short-string stack/heap boundary, including a multibyte UTF-8 suffix.
        foreach (int size in new[] { 255, 256, 257 })
        {
            string text = new string('x', size - 3) + "中";
            byte[] bytes = Build([new("s", 8, w => String(w, text))]);
            AssertEx.Equal(text, (string)Parse(bytes).Metadata["s"].Value);
            Fails(bytes, EngineError.LimitExceeded, "s", new() { MaxStringBytes = size - 1 });
        }
        // Exercise the default 1 MiB threshold, separately from the allocation budget.
        for (int size = 1048575; size <= 1048577; size++)
        {
            byte[] bytes = Build([new("s", 8, w => String(w, new string('x', size)))]);
            if (size <= 1048576) AssertEx.True(Parse(bytes).HasCompleteTensorRanges);
            else Fails(bytes, EngineError.LimitExceeded, "s");
        }
        for (int count = 1; count <= 3; count++)
        {
            Metadata[] metadata = Enumerable.Range(0, count).Select(i => new Metadata($"k{i}", 0, w => w.Write((byte)0))).ToArray();
            byte[] bytes = Build(metadata);
            GgufReadLimits limits = new() { MaxMetadataCount = 2 };
            if (count <= 2) AssertEx.Equal(count, Parse(bytes, limits).Metadata.Count);
            else Fails(bytes, EngineError.LimitExceeded, "metadata_count", limits);
        }
    }

    private static void Budget(TestContext context)
    {
        byte[] bytes = Build([new("s", 9, w => { w.Write(8U); w.Write(2UL); String(w, "abc"); String(w, "def"); })], [new("x", [4], 24, 0)], payloadBytes: 4);
        long cost = checked((long)Parse(bytes).AccountedMetadataBytes);
        AssertEx.True(cost > bytes.Length);
        Fails(bytes, EngineError.LimitExceeded, limits: new() { MaxMetadataBytes = cost - 1 });
        AssertEx.Equal((ulong)cost, Parse(bytes, new() { MaxMetadataBytes = cost }).AccountedMetadataBytes);
        AssertEx.Equal((ulong)cost, Parse(bytes, new() { MaxMetadataBytes = cost + 1 }).AccountedMetadataBytes);
        // A million one-byte values fits its wire payload, but reference/object overhead exceeds 16 MiB.
        byte[] oversized = Build([new("a", 9, w => { w.Write(0U); w.Write(1048576UL); })]);
        Fails(oversized, EngineError.LimitExceeded, "a");
        byte[] lotsOfStrings = Build([new("a", 9, w => { w.Write(8U); w.Write(3UL); for (int i = 0; i < 3; i++) String(w, new string('a', 1048576)); })]);
        Fails(lotsOfStrings, EngineError.LimitExceeded, "a");
    }

    private static void Architecture(TestContext context)
    {
        foreach (string name in new[] { "", "Llama", "llama-3", "含中文", "a_b" })
            Fails(Build([new("general.architecture", 8, w => String(w, name))]), EngineError.InvalidFormat, "general.architecture");
        Fails(Build([new("general.architecture", 4, w => w.Write(1U))]), EngineError.InvalidFormat, "general.architecture");
        AssertEx.Equal("a09", Parse(Build([new("general.architecture", 8, w => String(w, "a09"))])).Metadata["general.architecture"].Value);
        AssertEx.Equal(0, Parse(Build([])).Metadata.Count); // Missing schema fields belong to Task 4.
        AssertEx.Equal(42U, Parse(Build([new("vendor.unknown", 4, w => w.Write(42U))])).Metadata["vendor.unknown"].Value);
    }

    private static void Huge(TestContext context)
    {
        Fails(Build([new("s", 8, w => w.Write(ulong.MaxValue))]), EngineError.LimitExceeded, "s");
        Fails(Build([new("a", 9, w => { w.Write(0U); w.Write(ulong.MaxValue); })]), EngineError.LimitExceeded, "a");
        // Read instrumentation below proves we do not touch a missing oversized payload.
        byte[] bytes = Build([new("a", 9, w => { w.Write(0U); w.Write(1048576UL); })]);
        using GgufStreamTests.ProbeStream stream = new(bytes);
        AssertEx.ThrowsWithCode<EngineException, EngineError>(() => GgufReader.Read(stream), static e => e.Code, EngineError.LimitExceeded);
        AssertEx.Equal(49L, stream.Position);
    }

    private static void KeyRole(TestContext context)
    {
        foreach (string key in new[] { "", "UPPER", "含中文", "a..b", ".a", "a.", "_a", "a_", "a__b", "a-b", "a\0b", "a._b" })
            Fails(Build([new(key, 0, w => w.Write((byte)0))]), EngineError.InvalidFormat);
        foreach (string key in new[] { "a", "a_b.c2", "0.1abc.0_1", new string('a', 65534), new string('a', 65535) })
            AssertEx.True(Parse(Build([new(key, 0, w => w.Write((byte)1))])).Metadata.ContainsKey(key));
        Fails(Build([new(new string('a', 65536), 0, w => w.Write((byte)1))]), EngineError.InvalidFormat, "metadata key");
        byte[] bytes = Build([new("s", 0, w => w.Write((byte)0))]);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt64LittleEndian(bytes.AsSpan(24), 65536UL);
        // Format bound precedes lower configurable policy and missing payload.
        Fails(bytes, EngineError.InvalidFormat, "metadata key", new() { MaxStringBytes = 1 });
    }
}
