using System.Runtime.InteropServices;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Onnx;

internal static class ImageKernelTests
{
    internal static void Run()
    {
        float[] input = new float[20 * 63 * 79];
        var rng = new Random(42);
        for (int i = 0; i < input.Length; i++) input[i] = rng.NextSingle() * 2 - 1;
        (string Name, int Elements)[] images =
        [
            ("gate_pair", 32 * 64 * 64), ("gate_branch", 32 * 64 * 64), ("pointwise_blocks", 132 * 32 * 32),
            ("pool_join", 3 * 96 * 96), ("pyramid_join", 4 * 48 * 48), ("upsample_pair", 8 * 48 * 48),
            ("wide_gate", 32 * 16 * 16)
        ];
        foreach (var (fixture, elements) in images)
        {
            var data = new float[elements];
            for (int i = 0; i < data.Length; i++) data[i] = rng.NextSingle() * 2 - 1;
            var fast = Evaluate(fixture, data, true);
            Same(fast, Evaluate(fixture, data, true, 4));
            Close(Evaluate(fixture, data, false), fast);
        }

        var reference = Evaluate("image_blocks", input, false);
        var serial = Evaluate("image_blocks", input, true);
        Close(reference, serial);

        float[] edge = Enumerable.Repeat(-3f, 2 * 3 * 21).ToArray();
        edge[0] = 0f;
        edge[1] = -0f;
        edge[24] = float.NaN;
        edge[44] = float.NegativeInfinity;
        edge[62] = 7f;
        edge[64] = -0f;
        edge[92] = float.PositiveInfinity;
        Same(Evaluate("pool_edges", edge, false), Evaluate("pool_edges", edge, true));

        var loader = new ModelLoader(new()
        {
            MaxCpuConcurrency = 4, MaxSessions = 2,
            CpuKernels = new() { AllowFp32Accumulation = true }
        });
        using var cpu = loader.CpuScheduler;
        using (var net = loader.LoadOnnx(Fixture("image_blocks")))
        using (var first = net.CreateSession())
        using (var second = net.CreateSession())
        {
            var a = new float[serial.Length];
            var b = new float[serial.Length];
            try
            {
                first.Run(input, a, new CancellationToken(true));
                throw new Exception("Cancellation ignored.");
            }
            catch (OperationCanceledException) { }
            var other = input.Select(x => -x).ToArray();
            var expected = Evaluate("image_blocks", other, true);
            for (int i = 0; i < 3; i++)
            {
                Parallel.Invoke(() => first.Run(input, a), () => second.Run(other, b));
                Same(serial, a);
                Same(expected, b);
            }
            long before = GC.GetAllocatedBytesForCurrentThread();
            first.Run(input, a);
            if (GC.GetAllocatedBytesForCurrentThread() != before)
                throw new Exception("Image inference allocated on the calling thread.");
            Same(serial, a);
        }
        if (cpu.HighWaterCompute > 4 || cpu.ActiveCompute != 0 || loader.Budget.ReservedBytes != 0)
            throw new Exception("Image inference exceeded or leaked its CPU or memory budget.");
        Console.WriteLine("PASS image kernels, edge padding, concurrent sessions, cancellation and warm allocation.");
    }

    private static void Close(float[] reference, float[] actual)
    {
        for (int i = 0; i < actual.Length; i++)
            if (!float.IsFinite(actual[i]) || MathF.Abs(actual[i] - reference[i]) > 2e-5f)
                throw new Exception($"Image kernel mismatch at {i}: {actual[i]} vs {reference[i]}.");
    }

    private static void Same(float[] expected, float[] actual)
    {
        if (!MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(actual.AsSpan())))
            throw new Exception("Image results differ bitwise.");
    }

    private static string Fixture(string name) => Path.Combine(AppContext.BaseDirectory, "Fixtures", name + ".onnx");

    private static float[] Evaluate(string name, float[] input, bool fast, int threads = 1)
    {
        var loader = new ModelLoader(new()
        {
            MaxCpuConcurrency = threads,
            CpuKernels = new() { Mode = fast ? CpuKernelMode.Auto : CpuKernelMode.Scalar, AllowFp32Accumulation = fast }
        });
        using var cpu = loader.CpuScheduler;
        using var net = loader.LoadOnnx(Fixture(name));
        using var session = net.CreateSession();
        var result = new float[net.Output.Elements];
        session.Run(input, result);
        if (cpu.HighWaterCompute < 1 || cpu.HighWaterCompute > threads) throw new Exception("Invalid CPU usage.");
        return result;
    }
}
