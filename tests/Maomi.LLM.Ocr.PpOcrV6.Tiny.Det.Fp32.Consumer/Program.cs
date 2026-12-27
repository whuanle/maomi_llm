using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV6.Tiny.Det.Fp32;
using Maomi.LLM.Runtime.Onnx;

if (args.Length != 1) throw new ArgumentException("Expected one argument: det.onnx");
string path = args[0];
const int Side = 640, Plane = Side * Side;
var serial = Loader(1);
using var serialScheduler = serial.CpuScheduler;
var cancelled = new CancellationToken(true);
try
{
    using var unexpected = TinyDetectorFp32.Load(serial, path, cancelled);
    throw new InvalidDataException("Cancelled load succeeded.");
}
catch (OperationCanceledException) { }
Released(serial);

// A one-byte mutation preserves file size. A valid profile must check the digest too.
var wrong = Path.GetTempFileName();
try
{
    var bytes = File.ReadAllBytes(path);
    bytes[bytes.Length / 2] ^= 1;
    File.WriteAllBytes(wrong, bytes);
    using var unexpected = TinyDetectorFp32.Load(serial, wrong);
    throw new InvalidDataException("The modified model was accepted.");
}
catch (EngineException ex) when (ex.Code == EngineError.UnsupportedProfile) { }
finally { File.Delete(wrong); }
Released(serial);

string[] cases = serial.Kernels.UsesFp32Fma
    ? ["random", "sparse", "repeated", "bottom-right", "tile-edges", "ring-wrap"]
    : ["random"];
var inputs = cases.Select(Input).ToArray();
var expected = cases.Select(_ => new float[Plane]).ToArray();
using (var model = serial.LoadOnnx(path, [1, 3, Side, Side]))
using (var session = model.CreateSession())
{
    for (int i = 0; i < cases.Length; i++)
        session.Run(inputs[i], expected[i]);
}
Released(serial);

using (var model = TinyDetectorFp32.Load(serial, path))
using (var session = model.CreateSession())
{
    if (serial.Kernels.UsesFp32Fma && System.Runtime.Intrinsics.X86.Avx2.IsSupported &&
        System.Runtime.Intrinsics.X86.Fma.IsSupported && model.WorkspaceBytes > 29 * 1024 * 1024)
        throw new InvalidDataException("The specialized stem still allocates its unfused intermediates.");
    var actual = new float[Plane];
    try
    {
        session.Run(inputs[0], actual, cancelled);
        throw new InvalidDataException("Cancelled inference succeeded.");
    }
    catch (OperationCanceledException) { }
    CancelQueued(serial, session, inputs[0], actual);
    for (int i = 0; i < cases.Length; i++)
        Compare(cases[i], session, inputs[i], expected[i], actual);
    session.Dispose();
    try
    {
        session.Run(inputs[0], actual);
        throw new InvalidDataException("Disposed session accepted work.");
    }
    catch (ObjectDisposedException) { }
}
Released(serial);
if (serialScheduler.HighWaterCompute != 1)
    throw new InvalidDataException("Unexpected single-permit high water mark.");

if (serial.Kernels.UsesFp32Fma)
{
    // 160 rows split three ways can begin inside a repeated pyramid band.
    // Each stripe must compute its own two prefixes before it can reuse them.
    var uneven = Loader(3);
    using var unevenScheduler = uneven.CpuScheduler;
    using (var striped = TinyDetectorFp32.Load(uneven, path))
    using (var session = striped.CreateSession())
    {
        var result = new float[Plane];
        for (int i = 0; i < cases.Length; i++)
            Compare("three permits " + cases[i], session, inputs[i], expected[i], result);
    }
    Released(uneven);

    // Two concurrent images may use spare permits on the same plan. Switch
    // between paired and solitary runs without recreating either session.
    foreach (int permits in new[] { 3, 4 })
    {
        var loader = Loader(permits);
        using var budget = loader.CpuScheduler;
        using (var plan = TinyDetectorFp32.Load(loader, path))
        using (var left = plan.CreateSession())
        using (var right = plan.CreateSession())
        using (var together = new Barrier(2))
        {
            var output = new float[Plane];
            long reserved = loader.Budget.ReservedBytes;
            void Sequence(OnnxSession session, int offset)
            {
                var result = new float[Plane];
                for (int round = 0; round < cases.Length; round++)
                {
                    int index = (round + offset) % cases.Length;
                    if (!together.SignalAndWait(TimeSpan.FromSeconds(30)))
                        throw new TimeoutException("Paired inference did not rendezvous.");
                    Compare($"shared {permits} {cases[index]}", session, inputs[index], expected[index], result);
                }
            }

            Task.WhenAll(Dedicated(() => Sequence(left, 0)), Dedicated(() => Sequence(right, 1)))
                .GetAwaiter().GetResult();
            Compare("after concurrent images", right, inputs[0], expected[0], output);
            if (budget.HighWaterCompute > permits || budget.ActiveCompute != 0 || budget.QueuedOperations != 0 ||
                loader.Budget.ReservedBytes != reserved)
                throw new InvalidDataException("Paired inference exceeded its budget or leaked a lease.");
        }
        Released(loader);
    }

    var shared = Loader(2);
    using var scheduler = shared.CpuScheduler;
    using (var model = TinyDetectorFp32.Load(shared, path))
    using (var a = model.CreateSession())
    using (var b = model.CreateSession())
    {
        long held = shared.Budget.ReservedBytes;
        try
        {
            using var extra = model.CreateSession();
            throw new InvalidDataException("Session limit was ignored.");
        }
        catch (EngineException ex) when (ex.Code == EngineError.BudgetExceeded) { }

        model.Dispose();
        if (shared.Budget.ReservedBytes != held || shared.Budget.ActiveSessions != 2)
            throw new InvalidDataException("Model closure released live leases.");
        try
        {
            using var extra = model.CreateSession();
            throw new InvalidDataException("Closed model created a session.");
        }
        catch (ObjectDisposedException) { }

        var outputA = new float[Plane];
        var outputB = new float[Plane];
        // One request can borrow spare CPU capacity. Then admit both callers
        // before either starts so the two private workspaces are live together.
        Compare("two permits", a, inputs[0], expected[0], outputA);
        using var start = new Barrier(2);
        void RunPair(OnnxSession session, int i, float[] result) =>
            scheduler.Execute(_ =>
            {
                if (!start.SignalAndWait(TimeSpan.FromSeconds(30)))
                    throw new TimeoutException("The second session did not enter the CPU budget.");
                Compare(cases[i], session, inputs[i], expected[i], result);
            });
        var first = Dedicated(() => RunPair(a, 1, outputA));
        var second = Dedicated(() => RunPair(b, 2, outputB));
        Task.WhenAll(first, second).GetAwaiter().GetResult();
        if (scheduler.HighWaterCompute != 2)
            throw new InvalidDataException("Expected two concurrent CPU permits.");
        a.Dispose();
        if (shared.Budget.ActiveSessions != 1 || shared.Budget.ReservedBytes >= held)
            throw new InvalidDataException("First session did not release its workspace.");
        Compare("last lease", b, inputs[3], expected[3], outputB);
    }
    Released(shared);
}
Console.WriteLine($"PASS PP-OCRv6 Tiny FP32, {cases.Length} maps × {Plane} probabilities, " +
    $"FP32 FMA={serial.Kernels.UsesFp32Fma}, parallel={serial.Kernels.UsesFp32Fma}");

static ModelLoader Loader(int permits) => new(new EngineOptions
{
    MaxControlledBytes = 512L << 20,
    MaxSessions = 2,
    MaxCpuConcurrency = permits,
    MaxQueuedCompute = 2,
    CpuKernels = new() { AllowFp32Accumulation = true }
});

static Task Dedicated(Action run) => Task.Factory.StartNew(run, CancellationToken.None,
    TaskCreationOptions.LongRunning, TaskScheduler.Default);

static void CancelQueued(ModelLoader loader, OnnxSession session, float[] input, float[] output)
{
    using var stop = new CancellationTokenSource();
    var scheduler = loader.CpuScheduler;
    Task? waiting = null;
    bool observed = false;
    // Hold the only permit until the second thread has queued. Release it
    // before joining so a regression cannot strand the second thread.
    scheduler.Execute(_ =>
    {
        waiting = Dedicated(() => session.Run(input, output, stop.Token));
        observed = SpinWait.SpinUntil(() => scheduler.QueuedOperations == 1, TimeSpan.FromSeconds(30));
        stop.Cancel();
    });
    try
    {
        waiting!.GetAwaiter().GetResult();
        throw new InvalidDataException("Queued cancellation was ignored.");
    }
    catch (OperationCanceledException) { }
    if (!observed || scheduler.QueuedOperations != 0 || scheduler.ActiveCompute != 0)
        throw new InvalidDataException("Queued cancellation failed to drain.");
}

static void Released(ModelLoader loader)
{
    var budget = loader.Budget;
    var scheduler = loader.CpuScheduler;
    if (budget.ReservedBytes != 0 || budget.ActiveSessions != 0 || scheduler.ActiveCompute != 0 ||
        scheduler.QueuedOperations != 0 || scheduler.ParallelOperations != 0)
        throw new InvalidDataException($"Resources retained: {budget.ReservedBytes} bytes, " +
            $"{budget.ActiveSessions} sessions, {scheduler.ActiveCompute} active, " +
            $"{scheduler.QueuedOperations} queued, {scheduler.ParallelOperations} partition operations.");
}

static void Compare(string label, OnnxSession session, float[] input, float[] expected, float[] actual)
{
    Array.Fill(actual, float.NaN);
    session.Run(input, actual);
    for (int i = 0; i < Plane; i++)
    {
        if (!float.IsFinite(expected[i]) || expected[i] is < 0 or > 1 ||
            BitConverter.SingleToInt32Bits(expected[i]) != BitConverter.SingleToInt32Bits(actual[i]))
            throw new InvalidDataException($"{label} at x={i % Side} y={i / Side}: " +
                $"reference={expected[i]:R}, Tiny={actual[i]:R}");
    }
}

static float[] Input(string kind)
{
    var x = new float[3 * Plane];
    var random = new Random(20261222);
    switch (kind)
    {
        case "random":
            for (int i = 0; i < x.Length; i++) x[i] = 4 * random.NextSingle() - 2;
            break;
        case "sparse":
            for (int i = 0; i < 256; i++) x[random.Next(x.Length)] = 4 * random.NextSingle() - 2;
            break;
        case "repeated":
            for (int i = 0; i < x.Length; i++) x[i] = ((i % Side) / 8 % 2 == 0 ? 1f : -1f) * (1 + i / Plane) / 2;
            break;
        case "tile-edges":
            // Contrast both sides of 24-column tiles and the overlapping
            // tail in the 160-wide head. Vary rows and planes independently.
            for (int c = 0; c < 3; c++)
            for (int y = 0; y < Side; y++)
            for (int col = 0; col < Side; col++)
            {
                int edge = col / 4;
                if (edge % 24 is 0 or 23 || edge is 95 or 96 or 135 or 136 or 159)
                    x[c * Plane + y * Side + col] = ((edge + y / 13 + c) % 2 == 0 ? 2f : -2f) / (c + 1);
            }
            break;
        case "ring-wrap":
            // Long equal runs fill all five slots. Break just one tile near
            // each stripe halo and the 24-column overlap at the right edge.
            for (int y = 0; y < Side; y++)
            {
                int band = y / 40;
                int plane = (band % 3) * Plane;
                if (y % 40 is 0 or 1 or 10 or 39)
                {
                    x[plane + y * Side + 48 * (band % 12)] = 1;
                    x[plane + y * Side + 592] = (band + 1) * -.125f;
                }
            }
            break;
        case "bottom-right":
            // Distinguish the final spatial positions on each channel and the last pixel.
            for (int c = 0; c < 3; c++)
            for (int y = Side - 7; y < Side; y++)
            for (int col = Side - 13; col < Side; col++)
                x[c * Plane + y * Side + col] = (c + 1) * (col - y + 5) / 16f;
            x[^1] = -2f;
            break;
        default:
            throw new ArgumentOutOfRangeException(nameof(kind));
    }
    return x;
}
