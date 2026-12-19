using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Onnx;

static void Check(bool ok)
{
    if (!ok) throw new InvalidOperationException("Test assertion failed.");
}
static void Expect<T>(Action action) where T : Exception
{
    try { action(); }
    catch (T) { return; }
    throw new Exception($"Expected {typeof(T).Name}.");
}

if (args is ["--encoder-sweep", "bge" or "mini", var encoderFile, var sweepReference, "fast" or "packed"])
{
    EncoderOnnxTests.Run(sweepReference, true, args[4] == "packed", encoderFile, bge: args[1] == "bge", sweep: true);
    return;
}
if (args is ["--projection-stream", var streamDirectory])
{
    ProjectionTests.Run(streamDirectory, stream: true);
    return;
}
if (args is ["--projection-blocks", var blockDirectory])
{
    ProjectionTests.Run(blockDirectory, blocks: true);
    return;
}
if (args is ["--projections", var projectionDirectory])
{
    ProjectionTests.Run(projectionDirectory);
    return;
}
if (args is ["--bge-text", var graphPath, var corpusPath, var weightsPath, var rounds])
{
#if BGE_PARITY
    BgeTextBenchmark.Run(graphPath, corpusPath, weightsPath, int.Parse(rounds));
    return;
#else
    throw new ArgumentException("Build with CheckBgeParity=true to compare the BGE text paths.");
#endif
}
if (args is ["--minilm-stress", var stressReference, var iterations, ..] &&
    (args.Length == 3 || args is [_, _, _, "limit-long"]))
{
    MiniLmStressTests.Run(stressReference, int.Parse(iterations), limitLong: args.Length == 4);
    return;
}
if (args is ["--bge", var modelPath, var bgeReference, "strict" or "fast" or "packed", ..] && args.Length <= 5)
{
#if !BGE_PARITY
    if (args.Length == 5) throw new ArgumentException("Build with CheckBgeParity=true for the native BGE comparison.");
#endif
    EncoderOnnxTests.Run(bgeReference, args[3] != "strict", args[3] == "packed", modelPath,
        bge: true, bgeDirectory: args.Length == 5 ? args[4] : null);
    return;
}
if (args is ["--minilm", var referencePath, "strict" or "fast" or "packed"])
{
    EncoderOnnxTests.Run(referencePath, args[2] != "strict", args[2] == "packed", "artifacts/models/embedding/onnx/model.onnx");
    return;
}
if (args.Length != 0)
{
    if (OperatingSystem.IsWindows() && args.Contains("--bench") && Environment.GetEnvironmentVariable("ONNX_BENCH_AFFINITY") is string mask)
        System.Diagnostics.Process.GetCurrentProcess().ProcessorAffinity = nint.Parse(mask);
    var engine = new ModelLoader(new() { CpuKernels = new() { AllowFp32Accumulation = args.Contains("--fast") } });
    var timer = System.Diagnostics.Stopwatch.StartNew();
    using (var net = engine.LoadOnnx(args[0], [1, 3, 48, 320]))
    using (var top = args.Contains("--top1") ? net.CreateTop1Session() : null)
    using (var session = top == null ? net.CreateSession() : null)
    {
        double loadMs = timer.Elapsed.TotalMilliseconds;
        bool blank = args.Contains("--blank");
        Console.WriteLine($"opset={net.Opset} nodes={net.Graph.Steps.Count} workspace={top?.WorkspaceBytes ?? net.WorkspaceBytes} output={string.Join('x',net.Output.Shape)} streaming={top?.UsesStreamingProjection ?? false} packed={top?.UsesPackedWeights ?? false}");
        float[] x = new float[net.Input.Elements], y = new float[top?.Rows ?? net.Output.Elements];
        int[] ids = new int[top?.Rows ?? 0];
        void Run(ReadOnlySpan<float> values)
        {
            if (top == null) session!.Run(values, y);
            else top.Run(values, ids, y, skipZeroClassScore: blank);
        }
        if (args.Length >= 3 && args[1] == "--bench")
        {
            var inputs = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(args[2]));
            Check(inputs.Length % x.Length == 0 && !inputs.IsEmpty);
            var times = new double[inputs.Length / x.Length];
            for (int i = 0; i < 12; i++) Run(inputs.Slice(i % times.Length * x.Length, x.Length));
            long start = GC.GetAllocatedBytesForCurrentThread();
            for (int i = 0; i < times.Length; i++)
            {
                timer.Restart();
                Run(inputs.Slice(i * x.Length, x.Length));
                times[i] = timer.Elapsed.TotalMilliseconds;
            }
            long allocated = GC.GetAllocatedBytesForCurrentThread() - start;
            Array.Sort(times);
            Check(y.All(float.IsFinite));
            Console.WriteLine(FormattableString.Invariant($"rows={times.Length} fp32={engine.Kernels.UsesFp32Fma} loadMs={loadMs:F3} reserved={engine.Budget.ReservedBytes} allocated={allocated} mean={times.Average():F4} p50={times[(times.Length-1)/2]:F4} p95={times[(int)Math.Ceiling(.95*times.Length)-1]:F4}"));
        }
        else if (args.Length >= 3)
        {
            using var input = File.OpenRead(args[1]);
            using var output = File.Create(args[2]);
            int rows = 0;
            while (input.Position < input.Length)
            {
                input.ReadExactly(MemoryMarshal.AsBytes(x.AsSpan()));
                Run(x);
                if (top != null) output.Write(MemoryMarshal.AsBytes(ids.AsSpan()));
                output.Write(MemoryMarshal.AsBytes(y.AsSpan()));
                rows++;
            }
            Console.WriteLine($"rows={rows} fp32={engine.Kernels.UsesFp32Fma}");
        }
        else
        {
            Run(x);
            Check(y.All(float.IsFinite));
        }
    }
    Check(engine.Budget.ReservedBytes == 0 && engine.Budget.ActiveSessions == 0);
    return;
}

TokenTests.Run();
ImageKernelTests.Run();

{
    var loader = new ModelLoader();
    using var cpu = loader.CpuScheduler;
    void CheckSpatial(string name, float[] input, float[] expected)
    {
        using var model = loader.LoadOnnx(Path.Combine(AppContext.BaseDirectory, "Fixtures", name + ".onnx"));
        using var session = model.CreateSession();
        var actual = new float[model.Output.Elements];
        session.Run(input, actual);
        Check(actual.SequenceEqual(expected));
    }
    CheckSpatial("same_pool", [-1, -2, -3, -4], [-1, -2, -3, -4]);
    CheckSpatial("hard_swish", [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5],
        [0, 0, 0, -1f / 3, -1f / 3, 0, 2f / 3, 5f / 3, 3, 4, 5]);
    CheckSpatial("constant_of_shape", [123], [0, 0, 0, 0, 0, 0]);
    void CheckLstm(string name, float[] expected)
    {
        using var lstm = loader.LoadOnnx(Path.Combine(AppContext.BaseDirectory, "Fixtures", name + ".onnx"));
        using var session = lstm.CreateSession();
        float[] actual = new float[lstm.Output.Elements];
        session.Run([.1f, -.2f, .3f, .4f, -.5f, .2f], actual);
        Check(actual.Zip(expected).All(pair => MathF.Abs(pair.First - pair.Second) <= 2e-7f));
    }
    CheckLstm("lstm_bidirectional", [
            -0.0228053369f, 0.0134028085f, -0.0561234839f, -0.0014215774f,
            0.0208282191f, -0.0171755403f, -0.0611806661f, -0.0000651937f,
            -0.0156099126f, 0.0222817603f, 0.0010324006f, 0.0135283032f
        ]);
    CheckLstm("lstm_forward", [
        -0.0098926527f, 0.0025992536f, 0.0381324142f,
        -0.0395994820f, 0.0076894867f, 0.0061739408f
    ]);
    CheckLstm("lstm_reverse", [
        -0.0148278521f, 0.0100966524f, 0.0203211438f,
        -0.0069910274f, -0.0242309403f, 0.0296180714f
    ]);
    float[] tile = [1, 2, 1, 2, -1, -2, -1, -2, 3, 4, 3, 4, -3, -4, -3, -4];
    CheckSpatial("db_resize", [1, -1], [.. tile, .. tile]);
    Check(loader.Budget.ReservedBytes == 0);
}

{
    string file = Path.Combine(AppContext.BaseDirectory, "Fixtures", "paddle_shape.onnx");
    var engine = new ModelLoader();
    using var cpu = engine.CpuScheduler;
    Expect<NotSupportedException>(() => engine.LoadOnnx(file));
    Expect<InvalidDataException>(() => engine.LoadOnnx(file, [1, 1, 1, 2]));
    Expect<InvalidDataException>(() => engine.LoadOnnx(file, [0, 3, 1, 2]));
    Check(engine.Budget.ReservedBytes == 0);
    using var model = engine.LoadOnnx(file, [2, 3, 1, 2]);
    Check(model.Output.Shape is [2, 6]);
    using var session = model.CreateSession();
    var output = new float[12];
    session.Run([-1, 0, 1, 5, 6, 7, 12, 6, 4, 3, 1, -2], output);
    Check(output.SequenceEqual([0f, 0, 1, 5, 6, 6, 6, 6, 4, 3, 1, 0]));
}
Console.WriteLine("PASS Paddle dynamic axes, Clip and INT32 shape casts.");

foreach (var name in new[] { "channels", "reductions", "branch", "encoder", "encoder_branch", "wide" })
{
    string file = Path.Combine(AppContext.BaseDirectory, "Fixtures", name + ".onnx");
    long size = new FileInfo(file).Length;
    long resident = size + (8 << 20);
    var reference = new ModelLoader();
    using var strict = reference.LoadOnnx(file);
    using var original = strict.CreateSession();
    var input = Enumerable.Range(0, strict.Input.Elements).Select(i => (i % 13 - 6) / 4f).ToArray();
    var expected = new float[strict.Output.Elements];
    original.Run(input, expected);

    foreach (var mode in new[] { "auto", "scalar", "limited" })
    {
        var engine = new ModelLoader(new()
        {
            MaxControlledBytes = mode == "limited" ? resident + (16 << 20) : 64 << 20,
            CpuKernels = new()
            {
                Mode = mode == "scalar" ? Maomi.LLM.Runtime.Execution.CpuKernelMode.Scalar : Maomi.LLM.Runtime.Execution.CpuKernelMode.Auto,
                AllowFp32Accumulation = true
            }
        });
        using var fast = engine.LoadOnnx(file);
        bool packed = mode == "auto" && name is ("channels" or "reductions") && engine.Kernels.UsesFp32Fma;
        Check((engine.Budget.ReservedBytes > resident) == packed);
        Check(fast.WorkspaceBytes == strict.WorkspaceBytes && fast.Graph.Offsets.SequenceEqual(strict.Graph.Offsets));
        using (var session = fast.CreateSession())
        {
            long reserved = engine.Budget.ReservedBytes;
            fast.Dispose();
            Check(reserved == engine.Budget.ReservedBytes);
            var actual = new float[expected.Length];
            session.Run(input, actual);
            for (int i = 0; i < actual.Length; i++) Check(Math.Abs(expected[i] - actual[i]) <= 2e-6f);
            if (name == "encoder_branch" || name == "encoder" && !engine.Kernels.UsesFp32Fma)
                Check(expected.SequenceEqual(actual));
            if (name == "encoder" && engine.Kernels.UsesFp32Fma)
            {
                var weights = Enumerable.Range(0, 12 * 16).Select(i => (i % 11 - 5) / 17f).ToArray();
                var bias = Enumerable.Range(0, 16).Select(i => i / 23f).ToArray();
                var linear = new float[actual.Length];
                engine.Kernels.Linear(input, weights, bias, linear, 16, 12, 16);
                Check(actual.SequenceEqual(linear) && !actual.SequenceEqual(expected));
            }
            long start = GC.GetAllocatedBytesForCurrentThread();
            for (int i = 0; i < 10; i++) session.Run(input, actual);
            Check(GC.GetAllocatedBytesForCurrentThread() == start);
            if (name == "wide")
            {
                var invalid = input.ToArray();
                invalid[0] = float.NaN;
                Array.Fill(actual, -1f);
                Expect<ArgumentException>(() => session.Run(invalid, actual));
                Check(actual.All(x => x == -1f));
            }
        }
        Check(engine.Budget.ReservedBytes == 0 && engine.Budget.ActiveSessions == 0);
    }
}
Console.WriteLine("PASS packed convolution, layout fallback, branched gates, wide projection, Softmax, scalar, budget and warm allocation.");

static void TestTop1(string name, bool fp32, bool forceUnpacked = false)
{
    string path = Path.Combine(AppContext.BaseDirectory, "Fixtures", name + ".onnx");
    var loader = new ModelLoader(new() { CpuKernels = new() { AllowFp32Accumulation = fp32 } });
    using var model = loader.LoadOnnx(path);
    using var full = model.CreateSession();
    var x = Enumerable.Range(0, model.Input.Elements).Select(i => (i % 13 - 6) / 4f).ToArray();
    var y = new float[model.Output.Elements];
    full.Run(x, y);
    int width = model.Output.Shape[^1];
    var ids = new int[y.Length / width];
    var scores = new float[ids.Length];
    var budget = loader.Budget;
    using var limit = forceUnpacked ? budget.Reserve(budget.CapacityBytes - budget.ReservedBytes - 40000) : null;
    bool streaming = loader.Kernels.UsesFp32Fma && name != "reshape";
    if (forceUnpacked && !streaming)
    {
        // Without SIMD the full graph needs more than the streaming budget.
        long beforeFailure = budget.ReservedBytes;
        Expect<EngineException>(() => model.CreateTop1Session());
        Check(budget.ReservedBytes == beforeFailure);
        limit!.Dispose();
    }
    long initial = budget.ReservedBytes;
    Expect<OperationCanceledException>(() => model.CreateTop1Session(new(true)));
    Check(initial == budget.ReservedBytes);
    using var top = model.CreateTop1Session();
    Check(top.Rows == ids.Length && top.UsesStreamingProjection == streaming);
    Check(top.UsesPackedWeights == (streaming && !forceUnpacked));
    Check(!streaming || top.WorkspaceBytes < model.WorkspaceBytes);
    long reserved = budget.ReservedBytes;
    if (!forceUnpacked)
    {
        using var second = model.CreateTop1Session();
        Check(budget.ReservedBytes - reserved == second.WorkspaceBytes + 512);
        second.Run(x, ids, scores);
    }
    model.Dispose();
    Check(budget.ReservedBytes == reserved);
    Expect<ObjectDisposedException>(() => model.CreateTop1Session());
    Array.Fill(ids, -1);
    Array.Fill(scores, -1f);
    Expect<ArgumentException>(() => top.Run(x, ids.AsSpan(1), scores));
    Expect<ArgumentException>(() => top.Run(x, MemoryMarshal.Cast<float, int>(scores.AsSpan()), scores));
    Expect<OperationCanceledException>(() => top.Run(x, ids, scores, new(true)));
    var invalid = x.ToArray();
    invalid[0] = float.NaN;
    Expect<ArgumentException>(() => top.Run(invalid, ids, scores));
    Check(ids.All(i => i == -1) && scores.All(v => v == -1f));
    foreach (bool blank in new[] { false, true })
    {
        top.Run(x, ids, scores, skipZeroClassScore: blank);
        for (int i = 0; i < ids.Length; i++)
        {
            var row = y.AsSpan(i * width, width);
            int best = 0;
            for (int j = 1; j < width; j++) if (row[j] > row[best]) best = j;
            float expectedScore = blank && best == 0 ? 0 : row[best];
            if (ids[i] != best || MathF.Abs(scores[i] - expectedScore) > 1e-7f)
                throw new Exception($"{name} row {i} blank {blank}: {ids[i]} {scores[i]:R} vs {best} {row[best]:R}");
        }
    }
    long start = GC.GetAllocatedBytesForCurrentThread();
    for (int i = 0; i < 20; i++) top.Run(x, ids, scores);
    Check(GC.GetAllocatedBytesForCurrentThread() == start);
    full.Dispose();
    top.Dispose();
    limit?.Dispose();
    Expect<ObjectDisposedException>(() => top.Run(x, ids, scores));
    Check(budget.ReservedBytes == 0 && budget.ActiveSessions == 0);
}

TestTop1("wide", true);
TestTop1("wide", false);
TestTop1("wide", true, true);
TestTop1("tie", true);
TestTop1("reshape", true);
Console.WriteLine("PASS streamed Top1, first tie, nonmatching reshape, strict and budget fallback, shared weights, cancellation, warm allocation.");

// IR 8, opset 13. Gemm([1,2], [[1,-1,0],[2,1,-1]], [1,2,3]) followed by Relu.
const string dense = "CAg6jwEKEgoBeAoBdwoBYhIBZyIER2VtbQoMCgFnEgF5IgRSZWx1EgVkZW5zZSojCAIIAxABIhgAAIA/AACAvwAAAAAAAABAAACAPwAAgL9CAXcqFQgDEAEiDAAAgD8AAABAAABAQEIBYloTCgF4Eg4KDAgBEggKAggBCgIIAmITCgF5Eg4KDAgBEggKAggBCgIIA0IECgAQDQ==";
var path = Path.GetTempFileName();
try
{
    byte[] bytes = Convert.FromBase64String(dense);
    File.WriteAllBytes(path, bytes);
    var loader = new ModelLoader(new() { MaxSessions = 2, ExpectedModelSha256 = Convert.ToHexString(SHA256.HashData(bytes)) });
    var model = loader.LoadOnnx(path);
    Expect<NotSupportedException>(() => model.CreateTop1Session());
    Check(model.Input.Name == "x" && model.Output.Name == "y" && model.WorkspaceBytes > 0);
    using (var one = model.CreateSession())
    using (var two = model.CreateSession())
    {
        Expect<EngineException>(() => model.CreateSession());
        model.Dispose();
        Expect<ObjectDisposedException>(() => model.CreateSession());
        float[] y = [9,9,9];
        Expect<OperationCanceledException>(() => one.Run([1,2], y, new(true)));
        Check(y.SequenceEqual([9f,9,9]));
        Expect<ArgumentException>(() => one.Run([1], y));
        one.Run([1,2], y);
        Check(y.SequenceEqual([6f,3,1]));
        long start = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 100; i++) one.Run([1,2], y);
        Check(GC.GetAllocatedBytesForCurrentThread() == start);
        two.Run([1,-2], y);
        Check(y.SequenceEqual([0f,0,5]));
        one.Dispose();
        Expect<ObjectDisposedException>(() => one.Run([1,2], y));
    }
    Check(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0);
    Expect<InvalidDataException>(() => loader.LoadOnnx(path, [3,2]));
    var tiny = new ModelLoader(new() { MaxControlledBytes = 100 });
    Expect<EngineException>(() => tiny.LoadOnnx(path));
    Check(tiny.Budget.ReservedBytes == 0);
    bytes[^1] = 18;
    File.WriteAllBytes(path, bytes);
    Expect<EngineException>(() => loader.LoadOnnx(path));
    var other = new ModelLoader();
    Expect<NotSupportedException>(() => other.LoadOnnx(path));
    bytes[^1] = 13;
    "Fake"u8.CopyTo(bytes.AsSpan(bytes.AsSpan().IndexOf("Relu"u8)));
    File.WriteAllBytes(path, bytes);
    Expect<NotSupportedException>(() => other.LoadOnnx(path));
    File.WriteAllBytes(path, [8,8,58,128]);
    Expect<InvalidDataException>(() => other.LoadOnnx(path));
    Expect<OperationCanceledException>(() => other.LoadOnnx(path, cancellationToken: new(true)));
    Check(loader.Budget.ReservedBytes == 0 && other.Budget.ReservedBytes == 0);
    // A symbolic batch, tensor Constant, broadcast Add and opset 13 last-axis Softmax.
    const string symbolic = "CAg6iQEKMBIBYiIIQ29uc3RhbnQqIQoFdmFsdWUqFQgCEAEiCAAAgD8AAIC/QgV2YWx1ZaABBAoOCgF4CgFiEgFhIgNBZGQKDwoBYRIBeSIHU29mdG1heBIIY29uc3RhbnRaFAoBeBIPCg0IARIJCgMSAW4KAggCYhQKAXkSDwoNCAESCQoDEgFuCgIIAkIECgAQDQ==";
    File.WriteAllBytes(path, Convert.FromBase64String(symbolic));
    Expect<NotSupportedException>(() => other.LoadOnnx(path));
    using (var bound = other.LoadOnnx(path, [2,2]))
    using (var session = bound.CreateSession())
    {
        float[] result = new float[4];
        session.Run([-1,1,1,3], result);
        Check(result.All(f => f == .5f));
    }
    Check(other.Budget.ReservedBytes == 0);
    Console.WriteLine("PASS dense, dynamic shape, constant, lifecycle, warm allocation, integrity, malformed, unsupported, cancellation, budget.");
}
finally { File.Delete(path); }
