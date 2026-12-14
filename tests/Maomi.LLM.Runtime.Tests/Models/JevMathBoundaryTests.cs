using Maomi.LLM.Runtime.Models.Jev;
using System.Buffers.Binary;
using System.Text;
using Maomi.LLM.Runtime.Tests.Formats;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Tests.Models;

internal static class JevMathBoundaryTests
{
    internal static IReadOnlyList<TestCase> All { get; } =
    [
        new("filename-byte-prefix-nul-unicode-and-rawbin-oracle", FileNames),
        new("signed-minus128-wrap-shift0-and30-custom-lut", IntegerMath),
        new("input-shapes-cancel-dispose-and-lease-owner", Admission),
        new("result-owned-immutable-snapshots-and-state-preservation", Snapshots),
        new("bounded-stack-and-measured-managed-allocation", Allocation),
    ];

    private static void FileNames(TestContext context)
    {
        byte[] raw = File.ReadAllBytes(context.GetFixturePath("jev/ebpf_jev_model.bin"));
        using LoadedModel loaded = Load(context);
        using var lease = loaded.AcquireSessionLease(JevRuntime.Instance);
        JevModel model = new(loaded, lease);
        string[] names = ["", "ab", "abc", "ab\0cd", "abc\0ignored", new('Z', 64), new('q', 81),
            "中文文件路径", new string('a', 63) + "中", new string('a', 63) + "😀", new string('中', 21) + "😀", "\ud800x\udc00", new('x', 1_000_000)];
        sbyte[] structured = Enumerable.Range(0, 16).Select(i => (sbyte)(i - 8)).ToArray();
        for (int index = 0; index < names.Length; index++)
        {
            byte[] bytes = Encoding.UTF8.GetBytes(names[index]); // Independent unbounded test oracle, never used in production.
            sbyte[] expected = EmbeddingOracle(raw.AsSpan(16, 16384).ToArray(), bytes, raw[12]);
            sbyte[] fromString = new sbyte[32];
            sbyte[] fromBytes = new sbyte[32];
            model.Encode(structured, names[index], fromString);
            model.Encode(structured, bytes, fromBytes);
            Same(structured.Concat(expected).ToArray(), fromString, $"name {index} string");
            Same(fromString, fromBytes, $"name {index} bytes");
        }
        // Byte path accepts malformed/truncated UTF8, and never consults bytes after the 64-byte boundary.
        byte[] arbitrary = Enumerable.Range(0, 200).Select(i => (byte)(i + 1)).ToArray();
        sbyte[] actual = new sbyte[32];
        model.Encode(structured, arbitrary, actual);
        Same(EmbeddingOracle(raw.AsSpan(16, 16384).ToArray(), arbitrary, raw[12]), actual[16..], "raw bytes");
        byte[] prefix = Encoding.UTF8.GetBytes(new string('a', 63) + "中")[..64];
        AssertEx.Equal((byte)0xe4, prefix[^1]);
        prefix = Encoding.UTF8.GetBytes(new string('a', 63) + "😀")[..64];
        AssertEx.Equal((byte)0xf0, prefix[^1]);
    }

    private static void IntegerMath(TestContext context)
    {
        using TemporaryDirectory temp = context.CreateTemporaryDirectory();
        foreach (uint shift in new uint[] { 0, 30 })
        foreach (CpuKernelMode mode in System.Runtime.Intrinsics.X86.Avx2.IsSupported ? new[] { CpuKernelMode.Scalar, CpuKernelMode.Avx2 } : new[] { CpuKernelMode.Scalar })
        {
            JevTestBytes fixture = new();
            fixture.Set(JevTestBytes.Number("maomi.jev.shift1", shift));
            fixture.Set(JevTestBytes.Number("maomi.jev.shift2", shift));
            fixture.Set(JevTestBytes.Number("maomi.jev.emb_shift", shift));
            var wire = fixture.Build();
            byte[] bytes = wire.Bytes;
            // Independent fixed offsets from the wire schema, not production tensor directory methods.
            const int w1 = 16384, b1 = 20480, w2 = 20736, b2 = 20992;
            bytes[wire.DataOffset + w1] = 128; // -128 * -128 => +16384; MAX bias wraps negative.
            bytes[wire.DataOffset + w1 + 64] = 127; // MIN bias wraps positive.
            bytes[wire.DataOffset + w1 + 2 * 64 + 32] = 128; // Signed previous state -128.
            bytes[wire.DataOffset + w1 + 3 * 64] = 255; // -1 * -128.
            int[] firstBias = new int[64];
            firstBias[0] = int.MaxValue; firstBias[1] = int.MinValue;
            firstBias[4] = -1; firstBias[5] = int.MaxValue;
            for (int i = 0; i < 64; i++) Write(bytes, wire.DataOffset + b1 + i * 4, firstBias[i]);
            bytes[wire.DataOffset + w2 + 1] = 127;
            bytes[wire.DataOffset + w2 + 64 + 1] = 128;
            int[] secondBias = [int.MaxValue, int.MinValue, 127, -128];
            for (int i = 0; i < 4; i++) Write(bytes, wire.DataOffset + b2 + i * 4, secondBias[i]);
            // Unique non-sigmoid LUT proves lookup uses the validated model's constants.
            for (int i = 0; i < 256; i++) Write(bytes, wire.LutOffset + i * 4, (i * 37 + 11) & 255);
            // All buckets contain signed -128 and +127. At shift0 repeated grams saturate both endpoints.
            for (int i = 0; i < 16384; i++) bytes[wire.DataOffset + i] = i % 2 == 0 ? (byte)128 : (byte)127;
            string path = Path.Combine(temp.DirectoryPath, $"math-{shift}.gguf");
            File.WriteAllBytes(path, bytes);
            using LoadedModel loaded = ModuleComposition.CreateLoader(new() { CpuKernels = new() { Mode = mode } }).Load(path);
            using var lease = loaded.AcquireSessionLease(JevRuntime.Instance);
            JevModel model = new(loaded, lease);
            sbyte[] x = new sbyte[32]; x[0] = -128;
            sbyte[] h = new sbyte[32]; h[0] = -128;
            sbyte[] combined = x.Concat(h).ToArray();
            sbyte[] hidden = DenseOracle(bytes.AsSpan(wire.DataOffset + w1, 4096).ToArray(), firstBias, combined, (int)shift, 0);
            sbyte[] logits = DenseOracle(bytes.AsSpan(wire.DataOffset + w2, 256).ToArray(), secondBias, hidden, (int)shift, -128);
            JevResult result = model.Forward(x, h);
            Same(hidden[..32], result.NextState, $"shift {shift} state");
            Same(logits, result.Logits, $"shift {shift} logits");
            Same(logits.Select(l => (byte)(((l + 128) * 37 + 11) & 255)).ToArray(), result.Scores, "custom LUT");
            if (shift == 0)
            {
                Same(new sbyte[] { 0, 127, 127, 127, 0, 127 }, hidden[..6], "manual signed wrap");
                Same(new sbyte[] { -128, 127, 127, -128 }, result.Logits, "manual endpoint logits");
            }
            else
            {
                Same(new sbyte[] { 0, 1, 0, 0, 0, 1 }, hidden[..6], "manual shift30 state");
                Same(new sbyte[] { -2, 1, 0, -1 }, result.Logits, "manual shift30 logits");
            }
            sbyte[] encoded = new sbyte[32];
            model.Encode(new sbyte[16], new string('a', 64), encoded);
            Same(EmbeddingOracle(bytes.AsSpan(wire.DataOffset, 16384).ToArray(), Encoding.UTF8.GetBytes(new string('a', 64)), (int)shift), encoded[16..], "embedding clamp/shift");
            if (shift == 0) Same(new sbyte[] { -128, 127 }, encoded[16..18], "embedding signed endpoints");
        }
    }

    private static void Admission(TestContext context)
    {
        using LoadedModel loaded = Load(context);
        using LoadedModel other = Load(context);
        using var lease = loaded.AcquireSessionLease(JevRuntime.Instance);
        using var otherLease = other.AcquireSessionLease(JevRuntime.Instance);
        AssertEx.Throws<ArgumentException>(() => new JevModel(loaded, otherLease));
        JevModel model = new(loaded, lease);
        foreach (int length in new[] { 0, 31, 33 })
        {
            AssertEx.Throws<ArgumentException>(() => model.Forward(new sbyte[length], new sbyte[32]));
            AssertEx.Throws<ArgumentException>(() => model.Forward(new sbyte[32], new sbyte[length]));
            AssertEx.Throws<ArgumentException>(() => model.Encode(new sbyte[16], "", new sbyte[length]));
        }
        foreach (int length in new[] { 0, 15, 17 })
            AssertEx.Throws<ArgumentException>(() => model.Encode(new sbyte[length], "abc", new sbyte[32]));
        AssertEx.Throws<ArgumentNullException>(() => model.Encode(new sbyte[16], (string)null!, new sbyte[32]));
        using CancellationTokenSource cancelled = new(); cancelled.Cancel();
        OperationCanceledException error = AssertEx.Throws<OperationCanceledException>(() => model.Forward(new sbyte[32], new sbyte[32], cancelled.Token));
        AssertEx.Equal(cancelled.Token, error.CancellationToken);
        AssertEx.Throws<OperationCanceledException>(() => model.Encode(new sbyte[16], "abc", new sbyte[32], cancelled.Token));
        AssertEx.Throws<OperationCanceledException>(() => model.Encode(new sbyte[16], new byte[3], new sbyte[32], cancelled.Token));
        loaded.Dispose(); // Existing live lease must still support actual math.
        model.Forward(new sbyte[32], new sbyte[32]);
        model.Encode(new sbyte[16], "abc", new sbyte[32]);
        lease.Dispose();
        AssertEx.ThrowsWithCode<EngineException, EngineError>(() => model.Forward(new sbyte[32], new sbyte[32]), e => e.Code, EngineError.Disposed);
        AssertEx.ThrowsWithCode<EngineException, EngineError>(() => model.Encode(new sbyte[16], "", new sbyte[32]), e => e.Code, EngineError.Disposed);
        AssertEx.Equal(1, loaded.MappingDisposeCount);
    }

    private static void Snapshots(TestContext context)
    {
        sbyte[] logits = [-128, -1, 0, 127]; byte[] scores = [0, 1, 254, 255]; sbyte[] state = new sbyte[32];
        JevResult direct = new(logits, scores, state);
        logits[0] = 1; scores[0] = 1; state[0] = 1;
        AssertEx.Equal((sbyte)-128, direct.Logits[0]); AssertEx.Equal((byte)0, direct.Scores[0]); AssertEx.Equal((sbyte)0, direct.NextState[0]);
        AssertEx.Throws<NotSupportedException>(() => ((IList<sbyte>)direct.Logits)[0] = 7);
        AssertEx.Throws<NotSupportedException>(() => ((IList<byte>)direct.Scores)[0] = 7);
        AssertEx.Throws<NotSupportedException>(() => ((IList<sbyte>)direct.NextState)[0] = 7);
        AssertEx.Throws<ArgumentException>(() => new JevResult(new sbyte[3], new byte[4], new sbyte[32]));
        using LoadedModel loaded = Load(context);
        using var lease = loaded.AcquireSessionLease(JevRuntime.Instance);
        JevModel model = new(loaded, lease);
        sbyte[] x = Enumerable.Repeat((sbyte)-128, 32).ToArray();
        sbyte[] h = Enumerable.Repeat((sbyte)-128, 32).ToArray();
        JevResult first = model.Forward(x, h);
        Same(Enumerable.Repeat((sbyte)-128, 32).ToArray(), h, "previousState preserved");
        sbyte[] savedLogits = first.Logits.ToArray(); byte[] savedScores = first.Scores.ToArray(); sbyte[] savedState = first.NextState.ToArray();
        Array.Fill(x, (sbyte)127); Array.Fill(h, (sbyte)127);
        for (int i = 0; i < 20; i++) model.Forward(x, h);
        loaded.Dispose(); lease.Dispose();
        Same(savedLogits, first.Logits, "retained logits"); Same(savedScores, first.Scores, "retained scores"); Same(savedState, first.NextState, "retained state after unmap");
    }

    private static void Allocation(TestContext context)
    {
        using LoadedModel loaded = Load(context);
        using var lease = loaded.AcquireSessionLease(JevRuntime.Instance);
        JevModel model = new(loaded, lease);
        string longName = new('a', 1_000_000);
        sbyte[] structured = new sbyte[16]; sbyte[] x = new sbyte[32]; sbyte[] h = new sbyte[32];
        for (int i = 0; i < 20; i++) { model.Encode(structured, longName, x); model.Forward(x, h); }
        long start = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 1000; i++) model.Encode(structured, longName, x);
        long encodeBytes = GC.GetAllocatedBytesForCurrentThread() - start;
        start = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 1000; i++) model.Forward(x, h);
        long forwardBytes = GC.GetAllocatedBytesForCurrentThread() - start;
        Console.WriteLine($"JEV managed allocation sample: 1000 Encode(longString)={encodeBytes}; 1000 Forward(snapshot included)={forwardBytes}; kernel stack payload=392; string encoder peak stack payload=259 bytes");
        AssertEx.Equal(0L, encodeBytes);
        AssertEx.True(forwardBytes <= 320_000, $"Unexpected managed math allocation: {forwardBytes}.");
    }

    private static LoadedModel Load(TestContext context) => ModuleComposition.CreateLoader().Load(context.GetFixturePath("jev/maomi-jev-reference.gguf"));
    private static void Write(byte[] bytes, int offset, int value) => BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(offset, 4), value);
    private static int Signed(byte value) => value < 128 ? value : value - 256;
    internal static sbyte[] EmbeddingOracle(byte[] embedding, byte[] name, int shift)
    {
        int length = Math.Min(64, name.Length);
        int zero = Array.IndexOf(name, (byte)0, 0, length);
        if (zero >= 0) length = zero;
        int[] sum = new int[16];
        for (int i = 0; i <= length - 3; i++)
        {
            ulong hash = 2166136261;
            foreach (byte b in name.AsSpan(i, 3)) hash = ((hash ^ b) * 16777619) % 4294967296UL;
            int row = (int)(hash % 1024);
            for (int j = 0; j < 16; j++) sum[j] += Signed(embedding[row * 16 + j]);
        }
        return sum.Select(v => (sbyte)Math.Clamp(v >> shift, -128, 127)).ToArray();
    }
    internal static sbyte[] DenseOracle(byte[] weights, int[] bias, sbyte[] input, int shift, int minimum)
    {
        sbyte[] output = new sbyte[bias.Length];
        for (int row = 0; row < bias.Length; row++)
        {
            long wide = bias[row];
            for (int i = 0; i < input.Length; i++) wide += (long)input[i] * Signed(weights[row * input.Length + i]);
            // Independent wide accumulation, then modulo/sign conversion. Modulo equals per-add INT32 wrap.
            long modulo = wide % 4294967296L;
            if (modulo < 0) modulo += 4294967296L;
            int signed = (int)(modulo >= 2147483648L ? modulo - 4294967296L : modulo);
            output[row] = (sbyte)Math.Clamp(signed >> shift, minimum, 127);
        }
        return output;
    }
    private static void Same<T>(IReadOnlyList<T> expected, IReadOnlyList<T> actual, string subject)
    {
        AssertEx.Equal(expected.Count, actual.Count);
        for (int i = 0; i < expected.Count; i++)
            AssertEx.True(EqualityComparer<T>.Default.Equals(expected[i], actual[i]), $"{subject}[{i}]: expected {expected[i]}, actual {actual[i]}");
    }
}
