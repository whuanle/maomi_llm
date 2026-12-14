using Maomi.LLM.Runtime.Models.Jev;
using System.Buffers.Binary;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels.Scalar;

namespace Maomi.LLM.Benchmarks;

internal static class BenchmarkApp
{
    private sealed class Options
    {
        internal string Provider = "all", Model = "tests/fixtures/jev/maomi-jev-reference.gguf", Json = "";
        internal int Threads = 1, Sessions = 1, Duration = 1000, Warmup = 32, Width = 384, Outputs = 1536, Batch = 16;
        internal CpuKernelMode Mode = CpuKernelMode.Auto; internal FmaMode Fma = FmaMode.Auto;
        internal static Options Parse(string[] args)
        {
            Options o = new(); HashSet<string> seen = [];
            if (args.Length % 2 != 0) throw new ArgumentException("Each option needs one value.");
            for (int i = 0; i < args.Length; i += 2)
            {
                string key = args[i], value = args[i + 1]; if (!seen.Add(key)) throw new ArgumentException("Duplicate option.");
                switch (key)
                {
                    case "--provider": o.Provider = value; break; case "--model": o.Model = value; break; case "--json": o.Json = value; break;
                    case "--threads": o.Threads = Positive(value, 64); break; case "--sessions": o.Sessions = Positive(value, 128); break;
                    case "--duration-ms": o.Duration = Positive(value, 3_600_000); break; case "--warmup": if (!int.TryParse(value, out o.Warmup) || o.Warmup is < 0 or > 100_000) throw new ArgumentException("Invalid warmup."); break;
                    case "--width": o.Width = Positive(value, 16384); break; case "--outputs": o.Outputs = Positive(value, 16384); break; case "--batch": o.Batch = Positive(value, 1024); break;
                    case "--mode": o.Mode = value switch { "scalar" => CpuKernelMode.Scalar, "auto" => CpuKernelMode.Auto, "avx2" => CpuKernelMode.Avx2, _ => throw new ArgumentException("Invalid mode.") }; break;
                    case "--fma": o.Fma = value switch { "auto" => FmaMode.Auto, "disabled" => FmaMode.Disabled, "required" => FmaMode.Required, _ => throw new ArgumentException("Invalid FMA policy.") }; break;
                    default: throw new ArgumentException($"Unknown option {key}.");
                }
            }
            if (o.Provider is not ("jev" or "load" or "cancel" or "gemv" or "gemm" or "f16" or "q8" or "q4" or "all")) throw new ArgumentException("Unknown provider.");
            return o;
        }
        private static int Positive(string text, int max) { if (!int.TryParse(text, out int value) || value < 1 || value > max) throw new ArgumentException("Option exceeds supported benchmark bound."); return value; }
    }
    internal static int Run(string[] args)
    {
        Options options = Options.Parse(args); CpuKernelDispatch kernels = CpuKernelDispatch.Prepare(new() { Mode = options.Mode, Fma = options.Fma });
        string[] providers = options.Provider == "all" ? ["jev", "load", "cancel", "gemv", "gemm", "f16", "q8", "q4"] : [options.Provider];
        List<BenchmarkResult> results = [];
        foreach (string provider in providers)
        {
            BenchmarkResult result = Measure(options, provider, kernels); results.Add(result);
            Console.WriteLine($"{provider} {kernels.Mode}/FMA={kernels.UsesFma} threads={options.Threads} sessions={options.Sessions}: {result.ThroughputPerSecond:F1}/s p50/p95/p99={result.P50Us:F3}/{result.P95Us:F3}/{result.P99Us:F3} us; managed={result.MeasuredManagedAllocatedBytes}, controlledHighWater={result.ControlledHighWaterBytes}, cpuHighWater={result.CpuHighWater}");
        }
        bool usesModel = providers.Any(p => p is "jev" or "load" or "cancel"); string model = Path.GetFullPath(options.Model);
        string? sha = null; if (usesModel) { using FileStream file = File.OpenRead(model); sha = Convert.ToHexString(SHA256.HashData(file)).ToLowerInvariant(); }
        BenchmarkReport report = new(DateTime.UtcNow.ToString("O"), RuntimeInformation.FrameworkDescription, RuntimeInformation.OSDescription, RuntimeInformation.ProcessArchitecture.ToString(), Environment.ProcessorCount,
            options.Mode.ToString(), kernels.Mode.ToString(), kernels.UsesFma, options.Threads, options.Sessions, options.Duration, options.Warmup,
            usesModel ? model : "", sha, $"tieredCompilation={Environment.GetEnvironmentVariable("DOTNET_TieredCompilation") ?? "default"}; deterministic-matrix-seed=137; [out,in] weights; batch-major activation; quantization ne0=32; histogram 2048 logarithmic buckets, <=1% width, upper bounds; first operation is process/provider cold, not evicted OS cache; measured allocations include benchmark tasks; CPU/.NET/ThreadPool stacks and OS mappings are outside controlled bytes", results.ToArray());
        string json = JsonSerializer.Serialize(report, BenchmarkJsonContext.Default.BenchmarkReport);
        if (options.Json.Length > 0) File.WriteAllText(Path.GetFullPath(options.Json), json); else Console.WriteLine(json);
        return 0;
    }
    private static BenchmarkResult Measure(Options o, string provider, CpuKernelDispatch kernels)
    {
        // Per provider own shared budget: all sessions and callers contend for precisely o.Threads permits.
        EngineOptions engineOptions = new() { MaxControlledBytes = 1024L * 1024 * 1024, MaxSessions = 128, MaxCpuConcurrency = o.Threads, CpuKernels = new() { Mode = o.Mode, Fma = o.Fma } };
        ModelLoader loader = ModuleComposition.CreateLoader(engineOptions); var budget = loader.Budget; CpuScheduler scheduler = loader.CpuScheduler;
        LoadedModel? model = null; JevSession[] sessions = []; Maomi.LLM.Runtime.Memory.MemoryReservation? matrices = null;
        using CancellationTokenSource cancelled = new(); cancelled.Cancel();
        int batch = provider == "gemv" ? 1 : o.Batch, width = o.Width, outputs = o.Outputs;
        int workers = o.Sessions; Action<int> operation; Func<double> checksum;
        try
        {
            if (provider is "jev" or "cancel")
            {
                model = loader.Load(o.Model); sessions = Enumerable.Range(0, workers).Select(_ => model.CreateJevSession()).ToArray(); sbyte[] features = Enumerable.Range(0, 16).Select(i => (sbyte)(i - 8)).ToArray(); long sum = 0;
                operation = i => { if (provider == "cancel") { try { sessions[i].Run(features, "project/dependency/report.log", cancelled.Token); } catch (OperationCanceledException) { Interlocked.Increment(ref sum); } } else { var result = sessions[i].Run(features, "project/dependency/report.log"); Interlocked.Add(ref sum, result.Scores[0]); } };
                checksum = () => sum; batch = 1; width = 64; outputs = 4;
            }
            else if (provider == "load")
            {
                long sum = 0; operation = _ => { using LoadedModel loaded = loader.Load(o.Model); Interlocked.Add(ref sum, loaded.ControlledBytes); }; checksum = () => sum; batch = 0; width = 0; outputs = 0;
            }
            else
            {
                WeightEncoding encoding = provider switch { "f16" => WeightEncoding.F16, "q8" => WeightEncoding.Q8_0, "q4" => WeightEncoding.Q4_0, _ => WeightEncoding.F32 };
                bool native = provider is "gemm" or "gemv";
                if (!native && encoding is WeightEncoding.Q8_0 or WeightEncoding.Q4_0 && width % 32 != 0) throw new ArgumentException("Quantized width must be divisible by 32.");
                int rowBytes = encoding switch { WeightEncoding.F16 => checked(width * 2), WeightEncoding.Q8_0 => checked(width / 32 * 34), WeightEncoding.Q4_0 => checked(width / 32 * 18), _ => checked(width * 4) };
                long bytes = checked((long)outputs * (native ? width * 4L : rowBytes) + (long)workers * batch * (width + outputs) * 4);
                matrices = budget.Reserve(bytes); Random random = new(137);
                float[] w = native ? new float[checked(outputs * width)] : []; byte[] encoded = native ? [] : new byte[checked(outputs * rowBytes)];
                for (int i = 0; i < w.Length; i++) w[i] = (float)(random.NextDouble() * 0.1 - 0.05);
                if (!native) FillEncoded(encoded, encoding, width, outputs, rowBytes, random);
                float[][] activation = Enumerable.Range(0, workers).Select(_ => new float[checked(batch * width)]).ToArray();
                float[][] destination = Enumerable.Range(0, workers).Select(_ => new float[checked(batch * outputs)]).ToArray();
                foreach (float[] a in activation) for (int i = 0; i < a.Length; i++) a[i] = (float)(random.NextDouble() * 2 - 1);
                Action<CancellationToken>[] compute = new Action<CancellationToken>[workers];
                for (int worker = 0; worker < workers; worker++)
                {
                    int index = worker; compute[worker] = _ =>
                    {
                        if (provider == "gemv") kernels.Gemv(new ReadOnlyMatrixView(w, outputs, width, width), activation[index], destination[index]);
                        else if (native) kernels.Gemm(new ReadOnlyMatrixView(w, outputs, width, width), new(activation[index], batch, width, width), new(destination[index], batch, outputs, outputs));
                        else kernels.Gemm(new EncodedMatrixView(encoded, encoding, outputs, width, rowBytes), new(activation[index], batch, width, width), new(destination[index], batch, outputs, outputs));
                    };
                }
                operation = worker => scheduler.Execute(compute[worker]);
                checksum = () => destination.Sum(d => d.Sum(v => (double)v));
            }
            long firstStart = Stopwatch.GetTimestamp(); operation(0); double first = Stopwatch.GetElapsedTime(firstStart).TotalMicroseconds;
            for (int worker = 0; worker < workers; worker++) for (int n = 0; n < o.Warmup; n++) operation(worker);
            Histogram[] histograms = Enumerable.Range(0, workers).Select(_ => new Histogram()).ToArray();
            using Process process = Process.GetCurrentProcess(); process.Refresh(); TimeSpan cpuStart = process.TotalProcessorTime;
            long allocatedStart = GC.GetTotalAllocatedBytes(true), started = Stopwatch.GetTimestamp(), deadline = started + (long)(o.Duration / 1000d * Stopwatch.Frequency);
            Task[] jobs = new Task[workers];
            for (int worker = 0; worker < workers; worker++)
            {
                int index = worker; jobs[worker] = Task.Run(() => { do { long tick = Stopwatch.GetTimestamp(); operation(index); histograms[index].Record(Stopwatch.GetElapsedTime(tick).TotalMicroseconds); } while (Stopwatch.GetTimestamp() < deadline); });
            }
            Task.WhenAll(jobs).GetAwaiter().GetResult();
            double seconds = Stopwatch.GetElapsedTime(started).TotalSeconds; long allocated = GC.GetTotalAllocatedBytes(true) - allocatedStart; process.Refresh();
            Histogram histogram = Histogram.Merge(histograms); double check = checksum();
            foreach (JevSession session in sessions) session.Dispose(); sessions = []; model?.Dispose(); model = null; matrices?.Dispose(); matrices = null;
            return new(provider, batch, width, outputs, histogram.Count, seconds, histogram.Count / seconds, first, histogram.Percentile(0.50), histogram.Percentile(0.95), histogram.Percentile(0.99), allocated, budget.HighWaterBytes, budget.ReservedBytes, scheduler.HighWaterCompute,
                (process.TotalProcessorTime - cpuStart).TotalSeconds, process.WorkingSet64, process.PeakWorkingSet64, process.PrivateMemorySize64, check);
        }
        finally { foreach (JevSession session in sessions) session.Dispose(); model?.Dispose(); matrices?.Dispose(); scheduler.Dispose(); }
    }
    private static void FillEncoded(byte[] encoded, WeightEncoding encoding, int width, int outputs, int stride, Random random)
    {
        for (int row = 0; row < outputs; row++)
        {
            if (encoding == WeightEncoding.F16) { for (int k = 0; k < width; k++) BinaryPrimitives.WriteUInt16LittleEndian(encoded.AsSpan(row * stride + k * 2), BitConverter.HalfToUInt16Bits((Half)(random.NextDouble() * 0.1 - 0.05))); }
            else for (int k = 0; k < width; k += 32)
            {
                int bytes = encoding == WeightEncoding.Q8_0 ? 34 : 18, offset = row * stride + k / 32 * bytes;
                BinaryPrimitives.WriteUInt16LittleEndian(encoded.AsSpan(offset), BitConverter.HalfToUInt16Bits((Half)0.015625));
                random.NextBytes(encoded.AsSpan(offset + 2, bytes - 2));
            }
        }
    }
    private sealed class Histogram
    {
        private const double Base = 1.01, MinimumUs = 0.1;
        private readonly long[] _bins = new long[2048]; internal long Count { get; private set; }
        internal void Record(double microseconds) { int index = Math.Clamp((int)Math.Ceiling(Math.Log(Math.Max(MinimumUs, microseconds) / MinimumUs) / Math.Log(Base)), 0, _bins.Length - 1); _bins[index]++; Count++; }
        internal double Percentile(double fraction) { long target = Math.Max(1, (long)Math.Ceiling(Count * fraction)), seen = 0; for (int i = 0; i < _bins.Length; i++) { seen += _bins[i]; if (seen >= target) return MinimumUs * Math.Pow(Base, i); } return 0; }
        internal static Histogram Merge(Histogram[] sources) { Histogram result = new(); foreach (Histogram source in sources) { result.Count += source.Count; for (int i = 0; i < result._bins.Length; i++) result._bins[i] += source._bins[i]; } return result; }
    }
}
