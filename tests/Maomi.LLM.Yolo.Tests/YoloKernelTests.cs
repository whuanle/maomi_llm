using System.Buffers;
using System.Buffers.Binary;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;
using System.Text.Json.Nodes;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Models.Vision.Yolo;
using static Maomi.LLM.Runtime.Models.Vision.Yolo.YoloV8Plan;

internal static class YoloKernelTests
{
    [UnsafeAccessor(UnsafeAccessorKind.Field, Name = "_inference")]
    internal static extern ref IYoloInferenceSession GetEngine(YoloSession session);

    [UnsafeAccessor(UnsafeAccessorKind.Field, Name = "_steps")]
    private static extern ref YoloV8Plan.Step[] GetSteps(YoloV8InferenceSession session);

    [UnsafeAccessor(UnsafeAccessorKind.Field, Name = "_workspace")]
    private static extern ref Memory<float> GetWorkspace(YoloV8InferenceSession session);

    // Trigger cancellation after a worker has claimed rows, without installing
    // the profiler (which requests one layer per dispatch) or relying on a timer.
    private sealed class CancelOnAccess(Memory<float> storage, CancellationTokenSource source)
        : MemoryManager<float>
    {
        public override Memory<float> Memory => CreateMemory(storage.Length);
        public override Span<float> GetSpan()
        {
            source.Cancel();
            return storage.Span;
        }

        public override MemoryHandle Pin(int elementIndex = 0) => throw new NotSupportedException();
        public override void Unpin() { }
        protected override void Dispose(bool disposing) { }
    }

    internal static void Activation()
    {
        if (!Sse2.IsSupported) return;
        for (int start = -90000; start < 90000; start += 8)
        {
            var lanes = Vector256.Create(0f, 1, 2, 3, 4, 5, 6, 7);
            var input = (Vector256.Create((float)start) + lanes) / Vector256.Create(1000f);
            var output = YoloV8Convolution.Exp(input);
            var narrow = Vector256.Create(YoloV8Convolution.Exp128(input.GetLower()),
                YoloV8Convolution.Exp128(input.GetUpper()));
            for (int i = 0; i < 8; i++)
            {
                float reference = MathF.Exp(input[i]);
                int ulps = Math.Abs(BitConverter.SingleToInt32Bits(output[i]) -
                    BitConverter.SingleToInt32Bits(reference));
                int narrowUlps = Math.Abs(BitConverter.SingleToInt32Bits(narrow[i]) -
                    BitConverter.SingleToInt32Bits(reference));
                if (narrowUlps > 2)
                    throw new InvalidOperationException($"Exp128({input[i]}) differed by {narrowUlps} ULP.");
                if (ulps > 2) throw new InvalidOperationException($"Exp({input[i]}) differed by {ulps} ULP.");
            }
        }
        if (Avx2.IsSupported && Fma.IsSupported)
        {
            foreach (bool allowAvx512 in new[] { false, true })
            {
                CheckActivationPanels(allowAvx512, addResidual: false);
                CheckActivationPanels(allowAvx512, addResidual: true);
            }
        }
        Console.WriteLine("PASS YOLOv8 exponential normal range, subnormals and overflow.");
    }

    private static void CheckActivationPanels(bool allowAvx512, bool addResidual)
    {
        const int size = 20;
        const int channels = 16;
        var source = new Map(new Storage(size, channels, 0), 0, channels);
        var output = new Storage(size, 2 * channels, 0) { Offset = (size + 2) * source.Row };
        var skip = new Map(output, 0, channels);
        var target = new Map(output, channels, channels);
        var workspace = new float[output.Offset + (size + 2) * output.Row];
        var weights = new float[channels * channels];
        for (int i = 0; i < channels; i++) weights[i * channels + i] = 1f;
        var convolution = new YoloV8Convolution(source, target, 1, 1, true, false, allowAvx512,
            weights, new float[channels]);
        var step = new Step("activation", Operation.Conv, source, target, addResidual ? skip : null, convolution);
        // Alternate normal panels and panels with an extreme value in just one half.
        for (int i = 0; i < size * channels; i++)
        {
            workspace[source.Start + i] = (i % 48) switch
            {
                16 => -90f,
                47 => 90f,
                _ => (i % 175) - 87f
            };
            workspace[skip.Start + i / channels * skip.Pixel + i % channels] = i * 0.001f;
        }
        convolution.Run(workspace, step, 0, 1);
        for (int i = 0; i < size * channels; i += 8)
        {
            int offset = i / channels * target.Pixel + i % channels;
            var x = Vector256.LoadUnsafe(ref workspace[source.Start + i]);
            var expected = x * YoloV8Convolution.Sigmoid(x);
            if (addResidual) expected += Vector256.LoadUnsafe(ref workspace[skip.Start + offset]);
            var actual = Vector256.LoadUnsafe(ref workspace[target.Start + offset]);
            Check(expected.AsInt32() == actual.AsInt32(), "SiLU panel and residual must match eight-lane evaluation.");
        }
    }

    internal static void RepeatedRows()
    {
        if (!Sse2.IsSupported) return;
        CheckRows(1, 1, winograd: false, slicedOutput: true);
        CheckRows(3, 2, winograd: false);
        foreach (bool winograd in new[] { false, true })
        {
            CheckRows(3, 1, winograd, slicedInput: true);
            CheckRows(3, 1, winograd, slicedOutput: true, addResidual: true);
        }
        Console.WriteLine("PASS YOLOv8 repeated sliced rows and residuals.");
    }

    private static void CheckRows(int kernel, int stride, bool winograd, bool slicedInput = false,
        bool slicedOutput = false, bool addResidual = false)
    {
        const int size = 80;
        const int channels = 32;
        var input = new Storage(size * stride, slicedInput ? 3 * channels : channels, 0);
        var source = new Map(input, slicedInput ? channels : 0, channels);
        var output = new Storage(size, slicedOutput ? 3 * channels : channels, 0)
        {
            Offset = (input.Size + 2) * input.Row
        };
        var residual = addResidual ? new Map(output, channels, channels) : null;
        var target = new Map(output, slicedOutput ? 2 * channels : 0, channels);
        int extent = output.Offset + (size + 2) * output.Row;
        var weights = new float[channels * channels * kernel * kernel];
        weights.AsSpan().Fill(0.001f);
        var convolution = new YoloV8Convolution(source, target, kernel, stride, true, winograd, true,
            weights, new float[channels]) { ScratchOffset = extent };
        var step = new Step("test", Operation.Conv, source, target, residual, convolution);
        var expected = new float[extent + convolution.ScratchElements];
        expected.AsSpan(0, output.Offset).Fill(0.5f);
        if (slicedOutput)
        {
            // Adjacent slices are distinct even on repeated rows.
            for (int y = 0; y < size; y++)
            for (int x = 0; x < size; x++)
                expected[output.Offset + (y + 1) * output.Row + (x + 1) * output.Channels] = y;
        }
        if (residual is not null)
            expected[residual.Start + 5 * residual.Row + (size - 1) * residual.Pixel] = 2;
        expected[source.Start + 9 * source.Row + (source.Size - 1) * source.Pixel + channels - 1] = 3;
        var actual = (float[])expected.Clone();
        int units = winograd ? convolution.WinogradUnits : size;
        // Each singleton must recompute its output. Longer parallel ranges may
        // reuse only their own previous result, including the last padded tap.
        for (int i = 0; i < units; i++)
            convolution.Run(expected, step, i, i + 1);
        Parallel.For(0, 3, worker =>
            convolution.Run(actual, step, worker * units / 3, (worker + 1) * units / 3));
        Check(MemoryMarshal.AsBytes(actual.AsSpan(0, extent)).SequenceEqual(
            MemoryMarshal.AsBytes(expected.AsSpan(0, extent))), "C2f window and residual reuse.");
    }

    internal static void PanelParity()
    {
        if (!Avx512F.IsSupported || !Avx2.IsSupported || !Fma.IsSupported) return;
        CheckPanels(80, kernel: 3, stride: 1, winograd: true);
        CheckPanels(32, kernel: 3, stride: 2, winograd: false);
        CheckPanels(80, kernel: 1, stride: 1, winograd: false);
        CheckPanels(128, kernel: 1, stride: 1, winograd: false);
        Console.WriteLine("PASS YOLOv8 AVX2/AVX-512 split strips, paired panels and tail.");
    }

    private static void CheckPanels(int inputs, int kernel, int stride, bool winograd)
    {
        const int size = 20;
        // Two pairs and one final 16-channel panel, with adjacent slices
        // acting as guards against incorrectly strided writes.
        const int outputs = 80;
        var input = new Storage(size * stride, inputs, 0);
        var source = new Map(input, 0, inputs);
        var output = new Storage(size, outputs + 32, 0) { Offset = (input.Size + 2) * input.Row };
        var target = new Map(output, 16, outputs);
        int extent = output.Offset + (size + 2) * output.Row;
        var random = new Random(1234);
        var initial = new float[extent];
        var weights = new float[outputs * inputs * kernel * kernel];
        var bias = new float[outputs];
        for (int i = 0; i < initial.Length; i++) initial[i] = random.NextSingle() - 0.5f;
        for (int i = 0; i < weights.Length; i++) weights[i] = (random.NextSingle() - 0.5f) * 0.1f;
        for (int i = 0; i < bias.Length; i++) bias[i] = random.NextSingle() - 0.5f;

        float[] RunPanels(bool wide)
        {
            var convolution = new YoloV8Convolution(source, target, kernel, stride, true, winograd, wide,
                weights, bias) { ScratchOffset = extent };
            Check(convolution.UsesAvx512 == wide, "Requested panel width.");
            var step = new Step("panels", Operation.Conv, source, target, Kernel: convolution);
            var workspace = new float[extent + convolution.ScratchElements];
            initial.CopyTo(workspace, 0);
            if (winograd) Check(convolution.WinogradUnits == size, "Two ten-pixel strips per row pair.");
            for (int unit = 0; unit < size; unit++)
                convolution.Run(workspace, step, unit, unit + 1);
            return workspace;
        }

        var expected = RunPanels(false);
        var actual = RunPanels(true);
        Check(MemoryMarshal.AsBytes(actual.AsSpan(0, extent)).SequenceEqual(
            MemoryMarshal.AsBytes(expected.AsSpan(0, extent))),
            $"AVX-512 panel mismatch for {inputs} inputs, kernel {kernel}, stride {stride}, Winograd {winograd}.");
    }

    internal static void Run(string directory)
    {
        var package = YoloRuntime.ReadValidatedPackage(directory, null);
        if (!Sse2.IsSupported)
        {
            using var fallback = YoloRuntime.Load(directory);
            using var ordinary = fallback.CreateSession();
            Check(GetEngine(ordinary) is ManagedYoloInferenceSession, "Missing-ISA fallback.");
            Console.WriteLine("PASS YOLOv8 missing-ISA fallback.");
            return;
        }

        var budget = new MemoryBudget(128L << 20, 2, 4, 4);
        using var scheduler = budget.CpuScheduler;
        using var model = YoloRuntime.LoadShared(directory, budget);
        long resident = budget.ReservedBytes;
        using var first = model.CreateSession();
        long single = budget.ReservedBytes - resident;
        using var second = model.CreateSession();
        Check(budget.ReservedBytes == resident + single * 2, "Independent bounded workspaces.");
        var a = (YoloV8InferenceSession)GetEngine(first);
        var b = (YoloV8InferenceSession)GetEngine(second);
        a.Input.Span.Fill(0.1f);
        b.Input.Span.Fill(0.8f);
        a.Run(default);
        b.Run(default);
        var expectedA = a.Output.ToArray();
        var expectedB = b.Output.ToArray();
        Check(!expectedA.AsSpan().SequenceEqual(expectedB), "Distinct inputs must produce distinct tensors.");
        // Profiling joins after every layer. Compare that schedule with workers
        // carrying over between layers on a nonuniform input.
        var random = new Random(8247);
        for (int i = 0; i < a.Input.Length; i++)
            a.Input.Span[i] = random.NextSingle();
        var inputStep = GetSteps(a)[0];
        a.ObserveLayer = (name, _) =>
        {
            if (name != inputStep.Name) return;
            var map = inputStep.Target;
            var pixels = GetWorkspace(a).Span;
            var planes = a.Input.Span;
            for (int y = 0; y < 640; y++)
            for (int x = 0; x < 640; x++)
            for (int c = 0; c < 3; c++)
                Check(pixels[map.Start + y * map.Row + 3 * x + c] == planes[(c * 640 + y) * 640 + x],
                    "RGB interleave must preserve each channel and pixel.");
        };
        a.Run(default);
        var perLayer = a.Output.ToArray();
        a.ObserveLayer = null;
        a.Output.Span.Fill(float.NaN);
        a.Run(default);
        Check(MemoryMarshal.AsBytes(a.Output.Span).SequenceEqual(MemoryMarshal.AsBytes(perLayer.AsSpan())),
            "Batched worker dispatch must match per-layer joins bit for bit.");
        foreach (float invalid in new[] { float.NaN, float.NegativeInfinity, float.PositiveInfinity })
        {
            a.Input.Span.Fill(invalid);
            try
            {
                first.DetectNchw(a.Input.Span, 640, 640);
                throw new InvalidOperationException("Nonfinite model output was accepted.");
            }
            catch (InvalidDataException) { }
        }
        a.Input.Span.Fill(0.1f);

        using var source = new CancellationTokenSource();
        a.ObserveLayer = (name, _) => { if (name == "4.m.0.cv1") source.Cancel(); };
        try
        {
            a.Run(source.Token);
            throw new InvalidOperationException("Cancellation was missed.");
        }
        catch (OperationCanceledException error) when (error.CancellationToken == source.Token) { }
        a.ObserveLayer = null;
        using var midway = new CancellationTokenSource();
        Memory<float> workspace = GetWorkspace(a);
        using var cancelOnAccess = new CancelOnAccess(workspace, midway);
        GetWorkspace(a) = cancelOnAccess.Memory;
        try
        {
            a.Run(midway.Token);
            throw new InvalidOperationException("Mid-layer cancellation was missed.");
        }
        catch (OperationCanceledException error) when (error.CancellationToken == midway.Token) { }
        finally { GetWorkspace(a) = workspace; }
        Check(scheduler.ActiveCompute == 0, "Cancellation joins every helper.");
        Parallel.Invoke(() => a.Run(default), () => b.Run(default));
        Check(a.Output.Span.SequenceEqual(expectedA) && b.Output.Span.SequenceEqual(expectedB),
            "Resuming after cancellation and concurrent execution must be deterministic.");
        Check(scheduler.HighWaterCompute <= 4, "Shared CPU limit.");
        model.Dispose();
        first.Dispose();
        Check(budget.ActiveSessions == 1 && budget.ReservedBytes == resident + single, "Deferred unload.");
        b.Run(default);
        second.Dispose();
        Check(budget.ActiveSessions == 0 && budget.ReservedBytes == 0 && !scheduler.IsClosing, "Complete release.");

        var tight = new MemoryBudget(40L << 20, 1);
        using (tight.CpuScheduler)
        using (var direct = YoloRuntime.LoadShared(directory, tight))
        using (var directSession = direct.CreateSession())
        {
            Check(resident - (tight.ReservedBytes - single) == 5_612_544,
                "Tight budget declines Winograd's extra coefficients.");
            var lowMemory = (YoloV8InferenceSession)GetEngine(directSession);
            lowMemory.Input.Span.Fill(0.1f);
            lowMemory.Run(default);
            Check(lowMemory.Output.Span.IndexOfAnyExcept(0f) >= 0, "Direct fallback produces an output.");
        }
        Check(tight.ReservedBytes == 0 && tight.HighWaterBytes <= tight.CapacityBytes,
            "Direct fallback releases all controlled bytes.");
        CheckSessionHeadroom(directory, resident, single);

        CheckCustomExport(package, directory, expectedA);

        if (Avx2.IsSupported && Fma.IsSupported)
        {
            using var forced = YoloRuntime.LoadWithOptions(directory, new EngineOptions
            {
                MaxSessions = 1,
                MaxControlledBytes = 512L << 20,
                CpuKernels = new() { Mode = CpuKernelMode.Avx2, AllowFp32Accumulation = true },
            });
            using var session = forced.CreateSession();
            var engine = (YoloV8InferenceSession)GetEngine(session);
            Check(GetSteps(engine).All(s => s.Kernel?.UsesAvx512 != true), "Explicit AVX2 caps every convolution.");
            engine.Input.Span.Fill(0.1f);
            engine.Run(default);
            Check(engine.Output.Span.SequenceEqual(expectedA), "AVX2 and automatic output parity.");
        }

        foreach (var policy in new CpuKernelOptions[]
        {
            new() { AllowFp32Accumulation = false },
            new() { AllowFp32Accumulation = true, Mode = CpuKernelMode.Scalar },
            new() { AllowFp32Accumulation = true, Fma = FmaMode.Disabled },
        })
        {
            using var strict = YoloRuntime.LoadWithOptions(directory, new EngineOptions
            {
                MaxSessions = 1,
                MaxControlledBytes = 512L << 20,
                CpuKernels = policy,
            });
            using var strictSession = strict.CreateSession();
            Check(GetEngine(strictSession) is ManagedYoloInferenceSession, $"Policy fallback: {policy}.");
        }
        Console.WriteLine("PASS YOLOv8 custom exports, FMA policy, nonfinite inputs, cancellation, concurrent reuse and release.");
    }

    private static void CheckSessionHeadroom(string directory, long resident, long single)
    {
        const long expansion = 5_612_544;
        long packed = resident + single;
        foreach (long limit in new[] { packed - expansion, packed - 1, packed })
        {
            var budget = new MemoryBudget(limit, 1);
            using (budget.CpuScheduler)
            using (var model = YoloRuntime.LoadShared(directory, budget))
            using (var session = model.CreateSession())
            {
                long expected = limit < packed ? packed - expansion : packed;
                Check(budget.ReservedBytes == expected && budget.HighWaterBytes <= limit,
                    "Packing must leave room for the first workspace at the byte boundary.");
            }
            Check(budget.ReservedBytes == 0 && budget.ActiveSessions == 0, "Exact-budget release.");
        }

        var shared = new MemoryBudget(2 * packed - 1, 2);
        using (shared.CpuScheduler)
        using (var first = YoloRuntime.LoadShared(directory, shared))
        using (var firstSession = first.CreateSession())
        {
            using (var second = YoloRuntime.LoadShared(directory, shared))
            using (var secondSession = second.CreateSession())
            {
                Check(shared.ReservedBytes == 2 * packed - expansion && shared.ActiveSessions == 2,
                    "A second model must account for the first model and its active session.");
                GetEngine(firstSession).Run(default);
                GetEngine(secondSession).Run(default);
            }
            Check(shared.ReservedBytes == packed && shared.ActiveSessions == 1, "Independent shared release.");
        }
        Check(shared.ReservedBytes == 0 && shared.ActiveSessions == 0, "Both models released.");
    }

    private static void CheckCustomExport(YoloValidatedPackage package, string directory, float[] baseline)
    {
        using var temporary = new TemporaryDirectory();
        File.Copy(Path.Combine(directory, "labels.txt"), Path.Combine(temporary.Path, "labels.txt"));
        byte[] image = package.OnnxBytes;
        var metadata = JsonNode.Parse(package.MetadataBytes)!;
        void WritePackage()
        {
            metadata["onnx"]!["sha256"] = Convert.ToHexStringLower(SHA256.HashData(image));
            File.WriteAllText(Path.Combine(temporary.Path, "meta.json"), metadata.ToJsonString());
            File.WriteAllBytes(Path.Combine(temporary.Path, package.Metadata.OnnxName), image);
        }

        // Simulate fine-tuning the first class bias of the 80x80 head. The fixture
        // stores the 80 float values immediately after the raw_data length (320).
        ReadOnlySpan<byte> bias = "model.22.cv3.0.2.bias"u8;
        int offset = image.AsSpan().LastIndexOf(bias) + bias.Length;
        Check(offset >= bias.Length && image.AsSpan(offset, 3).SequenceEqual(new byte[] { 0x4a, 0xc0, 0x02 }),
            "Expected the class bias in the frozen FP32 export.");
        float previous = BinaryPrimitives.ReadSingleLittleEndian(image.AsSpan(offset + 3));
        BinaryPrimitives.WriteSingleLittleEndian(image.AsSpan(offset + 3), previous + 1f);
        WritePackage();
        using (var model = YoloRuntime.Load(temporary.Path))
        using (var session = model.CreateSession())
        {
            var engine = (YoloV8InferenceSession)GetEngine(session);
            engine.Input.Span.Fill(0.1f);
            engine.Run(default);
            var updated = engine.Output.Span;
            int first = 4 * 8400;
            Check(updated[..first].SequenceEqual(baseline.AsSpan(0, first)) &&
                updated[(first + 6400)..].SequenceEqual(baseline.AsSpan(first + 6400)),
                "A new class bias must not affect other outputs.");
            for (int i = first; i < first + 6400; i++)
            {
                float score = baseline[i];
                float expected = MathF.E * score / (1 + (MathF.E - 1) * score);
                Check(Math.Abs(updated[i] - expected) <= 0.000005f * expected && updated[i] > score,
                    "Specialization must read the updated bias.");
            }
        }

        // A changed node name is valid ONNX but outside this exact graph signature.
        int name = image.AsSpan().IndexOf("/model.0/conv/Conv\u0022\u0004Conv"u8);
        Check(name >= 0, "Expected the frozen Conv node.");
        image[name + 1] ^= 1;
        WritePackage();
        using (var changed = YoloRuntime.Load(temporary.Path))
        using (var changedSession = changed.CreateSession())
        {
            var generic = GetEngine(changedSession);
            Check(generic is ManagedYoloInferenceSession, "Unknown graph fallback.");
            generic.Input.Span.Fill(0.1f);
            generic.Run(default);
            Check(generic.Output.Span[4 * 8400] > baseline[4 * 8400], "Fallback must run the updated weights.");
        }
        image[name + 1] ^= 1;
        BinaryPrimitives.WriteSingleLittleEndian(image.AsSpan(offset + 3), previous);

        // DFL uses fixed projection values even though it is stored as a Conv.
        ReadOnlySpan<byte> projection = "model.22.dfl.conv.weight"u8;
        int dfl = image.AsSpan().LastIndexOf(projection) + projection.Length;
        Check(dfl >= projection.Length && image[dfl] == 0x4a && image[dfl + 1] == 64, "Expected DFL projection.");
        BinaryPrimitives.WriteSingleLittleEndian(image.AsSpan(dfl + 2), 0.5f);
        WritePackage();
        using (var changed = YoloRuntime.Load(temporary.Path))
        using (var session = changed.CreateSession())
            Check(GetEngine(session) is ManagedYoloInferenceSession, "Changed DFL projection fallback.");
        BinaryPrimitives.WriteSingleLittleEndian(image.AsSpan(dfl + 2), 0f);

        int initializer = offset - bias.Length;
        image[initializer] = 0xff;
        WritePackage();
        CheckInvalidExport(temporary.Path, typeof(InvalidDataException));
        Check(image[0] == 8 && image[1] == 8, "Expected IR version 8.");
        image[1] = 11;
        WritePackage();
        CheckInvalidExport(temporary.Path, typeof(NotSupportedException));
        image[initializer] = bias[0];
        image[1] = 8;

        // Graph field length exceeds Int32.MaxValue.
        new byte[] { 0x3a, 0xff, 0xff, 0xff, 0xff, 0x0f }.CopyTo(image, 0);
        WritePackage();
        CheckInvalidExport(temporary.Path, typeof(InvalidDataException));
        Console.WriteLine("PASS YOLOv8 DFL fallback, malformed exports, compiler error precedence and release.");
    }

    private static void CheckInvalidExport(string directory, Type expected)
    {
        var budget = new MemoryBudget(128L << 20, 1);
        using var scheduler = budget.CpuScheduler;
        Exception LoadError(bool strict)
        {
            try
            {
                using var model = strict
                    ? YoloRuntime.LoadWithOptions(directory, new EngineOptions
                    {
                        MaxSessions = 1,
                        MaxControlledBytes = budget.CapacityBytes,
                        CpuKernels = new() { AllowFp32Accumulation = false },
                    }, budget)
                    : YoloRuntime.LoadShared(directory, budget);
            }
            catch (Exception error) when (error is InvalidDataException or NotSupportedException)
            {
                Check(budget.ReservedBytes == 0 && budget.ActiveSessions == 0, "Failed load must release budget.");
                return error;
            }
            throw new InvalidOperationException("Invalid export accepted.");
        }

        var generic = LoadError(true);
        var candidate = LoadError(false);
        Check(generic.GetType() == expected && candidate.GetType() == expected && candidate.Message == generic.Message,
            $"Expected {generic}, got {candidate}.");
    }

    private static void Check(bool success, string message)
    {
        if (!success) throw new InvalidOperationException(message);
    }
}
