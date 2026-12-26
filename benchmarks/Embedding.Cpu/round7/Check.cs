using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;
using System.Runtime.InteropServices;

using var scheduler = new CpuScheduler(4, 0);
var dispatch = CpuKernelDispatch.Prepare(new() { AllowFp32Accumulation = true, Fma = FmaMode.Required });
Require(dispatch.UsesFp32Fma);
var candidate = new JevEmbedProjection(scheduler, dispatch);
// The production fallback still does the same eight-lane FMA dot products.
// Disabling opt-in FP32 in this assembly bypasses the experiment.
var reference = new JevEmbedProjection(scheduler, CpuKernelDispatch.Prepare(
    new() { AllowFp32Accumulation = false, Fma = FmaMode.Required }));
var random = new Random(1226);
int checks = 0;
foreach (int width in new[] { 3072, 4864 })
{
    const int cols = 80;
    var weights = Data(width * cols);
    foreach (int rows in new[] { 1, 2, 63, 64, 65, 66, 71, 72, 73, 74, 217, 289, 645, 1022, 1023, 1024 })
    {
        var input = Data(rows * width);
        var expected = new float[rows * cols];
        var actual = new float[expected.Length];
        reference.Project(MemoryMarshal.AsBytes(weights.AsSpan()), input, expected,
            rows, width, cols, false, default);
        void Run(CancellationToken ct) => candidate.Project(MemoryMarshal.AsBytes(weights.AsSpan()),
            input, actual, rows, width, cols, false, ct);
        Cancelled(() => Run(new(true)));
        foreach (bool parallel in new[] { false, true })
        {
            Array.Fill(actual, float.NaN);
            if (parallel) scheduler.Execute(Run);
            else Run(default);
            Equal(expected, actual);
            checks++;
        }
    }

    // Observe a store before cancelling, then reuse the dispatcher and buffers.
    const int length = 1024, columns = 512;
    var w = Data(width * columns);
    var x = Data(length * width);
    var y = new float[length * columns];
    Array.Fill(y, float.NaN);
    using var cts = new CancellationTokenSource();
    using var done = new ManualResetEventSlim();
    var observer = new Thread(() =>
    {
        while (!done.IsSet && float.IsNaN(Volatile.Read(ref y[0]))) Thread.Yield();
        if (!done.IsSet) cts.Cancel();
    });
    observer.Start();
    void Project(CancellationToken ct) => candidate.Project(MemoryMarshal.AsBytes(w.AsSpan()),
        x, y, length, width, columns, false, ct);
    try { Cancelled(() => scheduler.Execute(Project, cts.Token)); }
    finally { done.Set(); observer.Join(); }
    Require(float.IsFinite(y[0]) && y.Any(float.IsNaN) && scheduler.ActiveCompute == 0);
    scheduler.Execute(Project);
    var baseline = new float[y.Length];
    reference.Project(MemoryMarshal.AsBytes(w.AsSpan()), x, baseline, length, width, columns, false, default);
    Equal(baseline, y);
}
Console.WriteLine($"PASS {checks} byte comparisons, {checks/2} pre-cancels, 2 active cancels and recoveries.");

float[] Data(int n)
{
    var x = new float[n];
    for (int i = 0; i < n; i++) x[i] = random.NextSingle() - .5f;
    return x;
}

static void Require(bool success)
{
    if (!success) throw new InvalidOperationException("Projection check failed.");
}

void Equal(float[] expected, float[] actual)
{
    Require(MemoryMarshal.AsBytes(actual.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(expected.AsSpan())));
    Require(scheduler.ActiveCompute == 0);
}

static void Cancelled(Action action)
{
    try { action(); }
    catch (OperationCanceledException) { return; }
    throw new InvalidOperationException("Projection ignored cancellation.");
}
