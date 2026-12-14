using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels.Scalar;
using Maomi.LLM.Runtime.Models.Ocr.Oxr;

var auto = CpuKernelDispatch.Prepare();
if (auto.UsesFma) CheckInFlightCancellation(auto);
foreach (int permits in new[] { 1, 4 })
{
    using var scheduler = new CpuScheduler(permits);
    Check(auto, scheduler, 1, 1024, 64);
    Check(auto, scheduler, 12, 72, 80, 1152, 1152, 80); // vision QK
    Check(auto, scheduler, 11, 80, 72, 80, 80, 1152); // strided context
    Check(auto, scheduler, 7, 77, 13);
    Check(auto, scheduler, 49, 4608, 60, 4608, 4608, 65536); // final padded visual head tile
    Check(auto, scheduler, 97, 1152, 64);
    Check(auto, scheduler, 98, 1024, 64, 1024, 65536, 1024); // soft visual probabilities
    Check(CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Scalar }), scheduler, 7, 72, 64);
    Check(CpuKernelDispatch.Prepare(new() { Fma = FmaMode.Disabled }), scheduler, 11, 128, 64);
    if (scheduler.ActiveCompute != 0 || scheduler.HighWaterCompute > permits)
        throw new InvalidOperationException("CPU permit accounting.");
    Console.WriteLine($"PASS OXR bitwise projection parity, padding and cancellation. Permits={permits}, peak={scheduler.HighWaterCompute}");
}

static void CheckInFlightCancellation(CpuKernelDispatch cpu)
{
    const int rows = 1024, width = 1152, columns = 512;
    using var scheduler = new CpuScheduler(4);
    using var cancellation = new CancellationTokenSource();
    using var ready = new ManualResetEventSlim();
    var projection = new OxrProjection(cpu, scheduler);
    float[] w = new float[columns * width], x = new float[rows * width], y = new float[rows * columns];
    Array.Fill(w, 1f);
    Array.Fill(x, 1f);
    void Run(CancellationToken token) => projection.Gemm(new(w, columns, width, width),
        new(x, rows, width, width), new(y, rows, columns, columns), token);
    // Wait for both a written result and an admitted helper. A fixed delay can
    // cancel before dispatch or miss the projection entirely on faster machines.
    var cancel = Task.Factory.StartNew(() =>
    {
        ready.Set();
        if (!SpinWait.SpinUntil(() => Volatile.Read(ref y[0]) == width && scheduler.ActiveCompute > 1,
            TimeSpan.FromSeconds(5))) throw new TimeoutException("No active projection helper.");
        cancellation.Cancel();
    }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
    ready.Wait();
    try
    {
        scheduler.Execute(token =>
        {
            try
            {
                Run(cancellation.Token);
                throw new InvalidOperationException("In-flight cancellation missed.");
            }
            catch (OperationCanceledException ex) when (ex.CancellationToken == cancellation.Token) { }
            if (scheduler.ActiveCompute != 1 || !y.AsSpan().Contains(0f))
                throw new InvalidOperationException("Cancellation did not interrupt and drain the projection.");
            Array.Fill(x, -2f);
            Array.Fill(y, float.NaN);
            Run(token);
            if (scheduler.ActiveCompute != 1 || y.AsSpan().ContainsAnyExcept(-2f * width))
                throw new InvalidOperationException("Immediate projection reuse failed.");
        });
    }
    finally { cancel.GetAwaiter().GetResult(); }
    if (scheduler.ActiveCompute != 0 || scheduler.HighWaterCompute is < 2 or > 4)
        throw new InvalidOperationException("Helper permit leak.");
    Console.WriteLine($"PASS OXR in-flight cancellation, helper drain and immediate reuse. Peak={scheduler.HighWaterCompute}");
}

static void Check(CpuKernelDispatch cpu, CpuScheduler scheduler, int rows, int width, int columns,
    int ws = 0, int xs = 0, int ys = 0)
{
    if (ws == 0) ws = width;
    if (xs == 0) xs = width;
    if (ys == 0) ys = columns;
    var random = new Random(71);
    float[] w = new float[(columns - 1) * ws + width], x = new float[(rows - 1) * xs + width];
    for (int i = 0; i < columns; i++)
        for (int j = 0; j < width; j++)
            w[i * ws + j] = BitConverter.Int32BitsToSingle(BitConverter.SingleToInt32Bits(random.NextSingle() - .5f) & ~65535);
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < width; j++)
            x[i * xs + j] = random.NextSingle() - .5f;
    var expected = new float[(rows - 1) * ys + columns + 1];
    Array.Fill(expected, -55f);
    var actual = (float[])expected.Clone();
    var projection = new OxrProjection(cpu, scheduler);
    ReadOnlyMatrixView Weights() => new(w, columns, width, ws);
    ReadOnlyMatrixView Input() => new(x, rows, width, xs);
    MatrixView Output(float[] storage) => new(storage.AsSpan(1), rows, columns, ys);
    cpu.Gemm(Weights(), Input(), Output(expected));
    scheduler.Execute(token =>
    {
        try
        {
            projection.Gemm(Weights(), Input(), Output(actual), new CancellationToken(true));
            throw new InvalidOperationException("Cancelled work was accepted.");
        }
        catch (OperationCanceledException) { }
        for (int i = 0; i < 3; i++)
        {
            for (int row = 0; row < rows; row++) Output(actual).Row(row).Fill(float.NaN);
            projection.Gemm(Weights(), Input(), Output(actual), token);
            if (!MemoryMarshal.AsBytes(actual.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(expected.AsSpan())))
                throw new InvalidOperationException($"Projection changed at {rows}x{width}x{columns}.");
        }
    });
}
