using System.Diagnostics;
using System.Runtime.InteropServices;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Onnx;

internal static class MiniLmStressTests
{
    private sealed class Worker : IDisposable
    {
        private readonly OnnxTokenSession _session;
        private readonly OnnxTokenInput[] _feeds;
        private readonly float[] _output;
        private readonly float[] _expected;
        internal readonly string Name;
        internal readonly double[] Timings;
        private readonly int _length;

        internal Worker(OnnxTokenModel model, string reference, string name, int batch, int iterations, bool packed)
        {
            Name = name;
            Timings = new double[iterations];
            byte[] Read(string key) => File.ReadAllBytes(Path.Combine(reference, $"{name}.{key}"));
            long[] Load(string key) => MemoryMarshal.Cast<byte, long>(Read(key).AsSpan()).ToArray();
            long[] ids = Load("input_ids");
            _feeds = [new("input_ids", ids), new("attention_mask", Load("attention_mask")),
                new("token_type_ids", Load("token_type_ids"))];
            _expected = MemoryMarshal.Cast<byte, float>(Read("f32").AsSpan()).ToArray();
            _output = new float[_expected.Length];
            _length = ids.Length / batch;
            _session = model.CreatePackedSession(batch, _length);
            try
            {
                if (packed != _session.UsesPackedWeights) throw new InvalidOperationException("Unexpected packing.");
                _session.Run(_feeds, _output);
                for (int i = 0; i < _output.Length; i++)
                    if (!(Math.Abs(_output[i] - _expected[i]) <= .001f)) throw new InvalidDataException(name);
                _output.CopyTo(_expected, 0);
            }
            catch { _session.Dispose(); throw; }
        }

        internal void VerifyCancellation(ModelLoader loader)
        {
            Array.Fill(_output, float.NaN);
            using var cts = new CancellationTokenSource();
            var run = Task.Factory.StartNew(() => _session.Run(_feeds, _output, cts.Token),
                CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
            bool entered = SpinWait.SpinUntil(() => loader.CpuScheduler.ActiveCompute > 0 || run.IsCompleted, 10000);
            cts.Cancel();
            try
            {
                run.GetAwaiter().GetResult();
                throw new InvalidOperationException("Did not interrupt an active forward pass.");
            }
            catch (OperationCanceledException) when (entered) { }
            if (!_output.All(float.IsNaN)) throw new InvalidDataException("Partial output on cancellation.");
            _session.Run(_feeds, _output);
            VerifyOutput();
        }

        internal void Run(ManualResetEventSlim start, CpuScheduler? longGate)
        {
            start.Wait();
            for (int i = 0; i < Timings.Length; i++)
            {
                long begin = Stopwatch.GetTimestamp();
                // The optional host gate comes before shared CPU admission. Never
                // hold a model permit while waiting for the other long request.
                if (longGate != null && _length >= 64)
                    longGate.Execute(this, static (w, ct) => w._session.Run(w._feeds, w._output, ct));
                else _session.Run(_feeds, _output);
                Timings[i] = Stopwatch.GetElapsedTime(begin).TotalMilliseconds;
                VerifyOutput();
            }
        }

        private void VerifyOutput()
        {
            if (!MemoryMarshal.AsBytes(_output.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(_expected.AsSpan())))
                throw new InvalidDataException($"Concurrent output changed: {Name}");
        }

        public void Dispose() => _session.Dispose();
    }

    internal static void Run(string reference, int iterations, bool limitLong)
    {
        if (iterations is < 1 or > 10000) throw new ArgumentOutOfRangeException(nameof(iterations));
        if (OperatingSystem.IsWindows() && Environment.GetEnvironmentVariable("ONNX_BENCH_AFFINITY") is string mask)
            Process.GetCurrentProcess().ProcessorAffinity = nint.Parse(mask);
        var loader = new ModelLoader(new()
        {
            MaxControlledBytes = 256L << 20, MaxSessions = 4, MaxCpuConcurrency = 2,
            CpuKernels = new() { AllowFp32Accumulation = true },
            ExpectedModelSha256 = "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"
        });
        using var scheduler = loader.CpuScheduler;
        using var longGate = limitLong ? new CpuScheduler(1) : null;
        var workers = new List<Worker>();
        try
        {
            using var model = loader.LoadOnnxTokens("artifacts/models/embedding/onnx/model.onnx");
            // Keep short and long workers active for roughly the same time.
            foreach (var (name, batch, repeats) in new[] { ("hello", 1, 24), ("pair", 2, 10), ("medium", 1, 4), ("limit", 1, 1) })
                workers.Add(new Worker(model, reference, name, batch, iterations * repeats, loader.Kernels.UsesFp32Fma));
            long reserved = loader.Budget.ReservedBytes;
            model.Dispose();
            workers[^1].VerifyCancellation(loader);

            using var start = new ManualResetEventSlim();
            var tasks = workers.Select(worker => Task.Factory.StartNew(() => worker.Run(start, longGate),
                CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default)).ToArray();
            long begin = Stopwatch.GetTimestamp();
            start.Set();
            Task.WaitAll(tasks);
            double seconds = Stopwatch.GetElapsedTime(begin).TotalSeconds;
            if (longGate != null && (longGate.HighWaterCompute != 1 || longGate.ActiveCompute != 0 || longGate.QueuedOperations != 0))
                throw new InvalidOperationException("Long-request gate did not drain.");
            if (loader.Budget.ReservedBytes != reserved || loader.Budget.ActiveSessions != workers.Count ||
                scheduler.ActiveCompute != 0 || scheduler.QueuedOperations != 0 || scheduler.HighWaterCompute != 2)
                throw new InvalidOperationException("Unexpected concurrency or resource state.");
            Console.WriteLine("case,runs,p50_ms,p95_ms,max_ms,total_wall_s,reserved,high_water,peak_compute");
            foreach (var worker in workers)
            {
                var times = worker.Timings;
                Array.Sort(times);
                double p50 = times[(times.Length - 1) / 2];
                double p95 = times[(int)Math.Ceiling(times.Length * .95) - 1];
                Console.WriteLine(FormattableString.Invariant($"{worker.Name},{times.Length},{p50:F4},{p95:F4},{times[^1]:F4},{seconds:F4},{reserved},{loader.Budget.HighWaterBytes},{scheduler.HighWaterCompute}"));
            }
        }
        finally { foreach (var worker in workers) worker.Dispose(); }
        if (loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0)
            throw new InvalidOperationException("Stress test leaked resources.");
    }
}
