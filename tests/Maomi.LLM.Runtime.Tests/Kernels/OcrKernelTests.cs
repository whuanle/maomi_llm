using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Kernels.X86;

namespace Maomi.LLM.Runtime.Tests.Kernels;

internal static class OcrKernelTests
{
    internal static IReadOnlyList<TestCase> All { get; } =
    [
        new("row-mean-ordered-sums-and-tails", OrderedMeans),
        new("recognition-spatial-mean-preserves-double-order", SpatialMean),
        new("recognition-wide-pointwise-fma-exact", SvtrPointwise),
        new("recognition-shared-column-intersection", SharedColumnRuns),
        new("recognition-stride-two-ordered-stem", TinyStem),
        new("recognition-affine-swish-trace-prefix", AffineGraph),
        new("v4-compact-pointwise-exact-tail-cancel", CompactPointwiseTests.Exact),
        new("v4-squeeze-packed-exact-tail-cancel", CompactPointwiseTests.Gates),
        new("clipped-swish-graph-fusion-trace-prefix", ClippedSwishTests.Graph),
        new("clipped-swish-bitwise-alias-and-cancel", ClippedSwishTests.Buffers),
        new("depthwise-swish-graph-branch-trace-prefix", ClippedSwishTests.DepthwiseGraph),
        new("depthwise-swish-windows-overlap-and-cancel", ClippedSwishTests.DepthwiseWindows),
        new("pointwise-swish-graph-branch-trace-prefix", ClippedSwishTests.PointwiseGraph),
        new("pointwise-swish-expand-gaps-and-guards", ClippedSwishTests.ExpandedRows),
        new("pointwise-swish-mixed-tiles-bitwise", ClippedSwishTests.MixedTiles),
        new("packed-channels-last-geometry-and-guards", ChannelsLast),
        new("conv-1x1-nonsquare-channels", ConvPoint), new("conv-3x3-independent-sums", ConvThree),
        new("conv-grouped-depthwise", ConvGroups), new("conv-asymmetric-stride-dilation", ConvGeometry),
        new("pointwise-batches-groups-tail-scalar-parity", PointwiseParity),
        new("pointwise-auto-wide-dispatch-bitwise", WidePointwise),
        new("pointwise-packed-panels-bitwise-and-guards", PackedPointwise),
        new("pointwise-repeated-columns-expand-and-fallback", RepeatedPointwise),
        new("pointwise-planner-preserves-live-residual", PointwiseWorkspace),
        new("conv-vector-blocks-groups-padding-bitwise", ConvParity),
        new("depthwise-80-omits-padding", DepthwiseEdges),
        new("depthwise-80-repeated-windows-bitwise", DepthwiseWindows),
        new("conv-vector-guards-cancellation", VectorGuards),
        new("conv-vector-warm-no-heap", VectorAllocation),
        new("conv-transpose-iohw-bias-once", Deconv), new("nearest-asymmetric-noninteger", Resize),
        new("pool-excludes-padding-global", Pool), new("global-pool-f32-spatial-reduction-order", PoolF32),
        new("zero-axes-warm-no-heap", Allocation), new("conv-guards", Guards), new("image-precancel-no-writes", Cancellation)
    ];
    private static void Eq(float[] expected, float[] actual, float tolerance = 0)
    { AssertEx.Equal(expected.Length, actual.Length); for (int i = 0; i < expected.Length; i++) AssertEx.True(float.IsFinite(actual[i]) && Math.Abs(expected[i] - actual[i]) <= tolerance, $"element {i}: expected {expected[i]}, actual {actual[i]}"); }
    private static bool SameBits(ReadOnlySpan<float> a, ReadOnlySpan<float> b) =>
        MemoryMarshal.AsBytes(a).SequenceEqual(MemoryMarshal.AsBytes(b));

    private sealed class Trace : IFixedGraphTrace
    {
        public int Count;
        public void Node(string name, ReadOnlySpan<float> values) => Count++;
    }

    private static void AffineGraph(TestContext _)
    {
        const int size = 267;
        FixedValue[] values = [new("input", [size], -1, null), new("offset", [1], 0, null),
            new("scale", [1], 1, null), new("shift", [1], 2, null), new("x", [size], -1, null),
            new("biased", [size], -1, null), new("gate", [size], -1, null), new("product", [size], -1, null),
            new("scaled", [size], -1, null), new("output", [size], -1, null)];
        FixedNode[] nodes = [
            new() { Name = "x", Op = FixedOp.Relu, Inputs = [0], Output = 4 },
            new() { Name = "biased", Op = FixedOp.Add, Inputs = [4, 1], Output = 5 },
            new() { Name = "gate", Op = FixedOp.HardSigmoid, Inputs = [5], Output = 6, Alpha = 1f/6, Beta = .5f },
            new() { Name = "product", Op = FixedOp.Mul, Inputs = [6, 5], Output = 7 },
            new() { Name = "scaled", Op = FixedOp.Mul, Inputs = [2, 7], Output = 8 },
            new() { Name = "output", Op = FixedOp.Add, Inputs = [8, 3], Output = 9 }];
        var tensors = values.Select((v, i) => new GraphTensor(v.Name, v.Shape,
            i == 0 ? TensorSource.Input : v.Constant ? TensorSource.Constant : TensorSource.Intermediate)).ToArray();
        var steps = nodes.Select(n => new GraphStep(n.Name, n.Op.ToString(), n.Inputs, n.Output)).ToArray();
        var g = new FixedGraph
        {
            Values = values, Nodes = nodes, Graph = TensorGraph.Compile(tensors, steps, 9),
            Folded = [[-3.1f], [.1703f], [-.003f]], FuseHardSwish = [false, false, true, false, false, false]
        };
        var arena = new byte[g.Plan.PeakWorkspaceBytes];
        var exec = new FixedGraphExecutor(g, CpuKernelDispatch.Prepare());
        var input = Enumerable.Range(0, size).Select(i => i / 32f).ToArray();
        input.CopyTo(exec.Input(arena));
        var trace = new Trace();
        exec.Execute(arena, default, trace);
        AssertEx.Equal(6, trace.Count);
        var expected = exec.Output(arena).ToArray();
        input.CopyTo(exec.Input(arena));
        exec.Execute(arena, default);
        AssertEx.True(SameBits(exec.Output(arena), expected));
        input.CopyTo(exec.Input(arena));
        exec.ExecutePrefix(arena, default, default, null, 2, arena.Length);
        for (int i = 0; i < size; i++) AssertEx.Equal(input[i] - 3.1f, exec.Buffer(arena, 5)[i]);
    }

    private static void SvtrPointwise(TestContext _)
    {
        var cpu = CpuKernelDispatch.Prepare(new() { AllowFp32Accumulation = true });
        if (!cpu.UsesFp32Fma) return;
        var rng = new Random(37);
        foreach (var (inputs, height) in new[] { (96, 12), (192, 12), (192, 6), (384, 6),
            (384, 3), (768, 3), (256, 3), (512, 3), (1536, 3) })
        {
            const int outputs = 16, width = 80;
            int plane = height * width;
            float[] x = new float[inputs * plane], w = new float[inputs * outputs];
            float[] actual = new float[outputs * plane], expected = new float[outputs * plane];
            foreach (ref float value in w.AsSpan()) value = rng.NextSingle() - .5f;
            foreach (var (first, count) in new[] { (80, 0), (71, 9), (56, 24), (37, 43), (1, 79),
                (1, 24), (17, 24), (26, 43) })
            {
                foreach (ref float value in x.AsSpan()) value = rng.NextSingle() - .5f;
                for (int pos = 0; pos < x.Length; pos += width)
                    x.AsSpan(pos + first, count).Fill(x[pos + first - 1]);
                cpu.Conv2D(x, [1, inputs, height, width], w, [outputs, inputs, 1, 1], [], expected,
                    [1, outputs, height, width], [1, 1], [0, 0, 0, 0], [1, 1], 1);
                WideProjection.Run(x, w, actual, height, default);
                AssertEx.True(SameBits(actual, expected));
            }
            AssertEx.Throws<OperationCanceledException>(() => WideProjection.Run(x, w, actual, height, new(true)));
        }
    }

    private static void SharedColumnRuns(TestContext _)
    {
        const int width = 80, inputs = 96, outputs = 4;
        var untouched = Enumerable.Range(0, outputs * 3 * width).Select(i => (float)i).ToArray();
        AssertEx.Throws<ArgumentException>(() => WideProjection.Run([], [], untouched, 3, default));
        AssertEx.Throws<ArgumentException>(() => WideProjection.Run(untouched, [], [], 3, default));
        for (int i = 0; i < untouched.Length; i++) AssertEx.Equal((float)i, untouched[i]);
        var cpu = CpuKernelDispatch.Prepare(new() { AllowFp32Accumulation = true });
        foreach (int height in new[] { 3, 6, 12 })
        {
            int plane = height * width;
            var x = new float[inputs * plane];
            // Row zero has a much wider plateau than the following rows.
            // The last row trims its left edge once more.
            for (int r = 1; r < inputs * height; r++)
            {
                var row = x.AsSpan(r * width, width);
                for (int j = 0; j < width; j++) row[j] = j + 1;
                int start = r == inputs * height - 1 ? 21 : 10;
                row[start..49].Clear();
            }
            int skip = WideProjection.SharedColumns(x, height, out int first, default);
            AssertEx.Equal(22, first);
            AssertEx.Equal(27 - 27 % (24 / height), skip);
            AssertEx.Throws<OperationCanceledException>(() =>
                WideProjection.SharedColumns(x, height, out int cancelled, new(true)));
            if (cpu.UsesFp32Fma)
            {
                float[] actual = new float[outputs * plane], expected = new float[outputs * plane];
                var weights = Enumerable.Repeat(.125f, outputs * inputs).ToArray();
                cpu.Conv2D(x, [1, inputs, height, width], weights, [outputs, inputs, 1, 1], [],
                    expected, [1, outputs, height, width], [1, 1], [0, 0, 0, 0], [1, 1], 1);
                WideProjection.Run(x, weights, actual, height, default);
                long before = GC.GetAllocatedBytesForCurrentThread();
                WideProjection.Run(x, weights, actual, height, default);
                AssertEx.Equal(0L, GC.GetAllocatedBytesForCurrentThread() - before);
                AssertEx.True(SameBits(actual, expected));
            }
            // Both zeros compare equal as floats. Their bit patterns must split the run.
            for (int j = 22; j < 49; j += 6) x[x.Length - width + j] = -0f;
            AssertEx.Equal(0, WideProjection.SharedColumns(x, height, out int ignored, default));
        }
    }

    private static void TinyStem(TestContext _)
    {
        var cpu = CpuKernelDispatch.Prepare();
        if (!cpu.UsesFma) return;
        var rng = new Random(37);
        float[] x = new float[24 * 24 * 160], w = new float[48 * 24 * 9], bias = new float[48];
        float[] actual = new float[48 * 12 * 80], expected = new float[48 * 12 * 80];
        foreach (ref float value in x.AsSpan()) value = rng.NextSingle() - .5f;
        foreach (ref float value in w.AsSpan()) value = rng.NextSingle() - .5f;
        foreach (ref float value in bias.AsSpan()) value = rng.NextSingle() - .5f;
        var scratch = new byte[StrideTwoStem.Bytes];
        foreach (int count in new[] { 0, 21, 86, 159 })
        {
            for (int pos = 0; pos < x.Length; pos += 160)
                x.AsSpan(pos + 160 - count, count).Fill(x[pos + 159 - count]);
            cpu.Conv2D(x, [1, 24, 24, 160], w, [48, 24, 3, 3], bias, expected,
                [1, 48, 12, 80], [2, 2], [1, 1, 1, 1], [1, 1], 1);
            StrideTwoStem.Run(x, w, bias, actual, scratch, default);
            AssertEx.True(SameBits(actual, expected));
        }
        AssertEx.Throws<OperationCanceledException>(() => StrideTwoStem.Run(x, w, bias, actual, scratch, new(true)));
    }

    private static void SpatialMean(TestContext _)
    {
        foreach (int width in new[] { 3, 80, 81 })
        {
            int[] shape = [1, 7, 3, width];
            FixedValue[] values = [new("input", shape, -1, null), new("mean", [1, 7, 1, 1], -1, null)];
            GraphTensor[] tensors = [new("input", shape, TensorSource.Input),
                new("mean", values[1].Shape, TensorSource.Intermediate)];
            var g = new FixedGraph
            {
                Values = values, Graph = TensorGraph.Compile(tensors, [new("mean", "ReduceMean", [0], 1)], 1),
                Nodes = [new() { Name = "mean", Op = FixedOp.ReduceMean, Inputs = [0], Output = 1, Axes = [2, 3] }],
                FuseHardSwish = [false]
            };
            var arena = new byte[g.Plan.PeakWorkspaceBytes];
            var exec = new FixedGraphExecutor(g, CpuKernelDispatch.Prepare());
            var x = exec.Input(arena);
            for (int i = 0; i < x.Length; i++)
                x[i] = (i % 5) switch { 0 => 1e8f, 2 => -1e8f, _ => i % 71 / 9f };
            var expected = new float[7];
            Runtime.Kernels.Scalar.TensorTransformKernels.ReduceMean(x, shape, expected, values[1].Shape, [2, 3], true);
            exec.Execute(arena, default);
            AssertEx.True(SameBits(exec.Output(arena), expected));
            AssertEx.Throws<OperationCanceledException>(() => exec.Execute(arena, new CancellationToken(true)));
        }
    }

    private static void OrderedMeans(TestContext _)
    {
        var cpu = CpuKernelDispatch.Prepare();
        var scalar = CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Scalar });
        foreach (int width in new[] { 31, 32, 33, 255, 256, 257, 384, 1025 })
        foreach (int rows in new[] { 3, 4, 5, 6, 7, 8, 11 })
        {
            var input = new float[rows * width];
            var result = new float[rows];
            var expected = new float[rows];
            for (int row = 0; row < rows; row++)
            {
                double sum = 0;
                for (int j = 0; j < width; j++)
                {
                    // Cancellation of large opposite values makes reassociation observable.
                    float value = j switch { 0 => 1e24f, 2 => -1e24f, _ => (row + 1) * (j % 13 - 6) / 7f };
                    input[row * width + j] = value;
                    sum += value;
                }
                expected[row] = (float)(sum / width);
            }
            bool used = Maomi.LLM.Runtime.Models.RowMean.TryReduce(cpu, input, [1, rows, width], result, [-1], default);
            AssertEx.True(used == (cpu.Mode == CpuKernelMode.Avx2 && width >= 32 && rows >= 4));
            if (used) AssertEx.True(result.AsSpan().SequenceEqual(expected));
            AssertEx.True(!Maomi.LLM.Runtime.Models.RowMean.TryReduce(scalar, input, [rows, width], result, [1], default));
        }
        float[] values = new float[256];
        AssertEx.True(!Maomi.LLM.Runtime.Models.RowMean.TryReduce(cpu, values, [4, 64], values.AsSpan(0, 4), [1], default));
        AssertEx.True(!Maomi.LLM.Runtime.Models.RowMean.TryReduce(cpu, values, [4, 64], new float[4], [0], default));
        if (cpu.Mode == CpuKernelMode.Avx2)
            AssertEx.Throws<OperationCanceledException>(() =>
                Maomi.LLM.Runtime.Models.RowMean.TryReduce(cpu, values, [4, 64], new float[4], [1], new CancellationToken(true)));
    }

    private static void ChannelsLast(TestContext _)
    {
        var cpu = CpuKernelDispatch.Prepare(new() { AllowFp32Accumulation = true });
        AssertEx.True(!CpuKernelDispatch.Prepare().UsesFp32Fma);
        AssertEx.True(!CpuKernelDispatch.Prepare(new() { AllowFp32Accumulation = true, Fma = FmaMode.Disabled }).UsesFp32Fma);
        var stop = new CancellationToken(true);
        AssertEx.Throws<ArgumentException>(() => PackedConvolution.Pack([1], 3, 16, 3, false));
        AssertEx.Throws<ArgumentException>(() => PackedConvolution.PackedElements(16, 24, 3, true));
        AssertEx.Throws<ArgumentException>(() => PackedConvolution.PackedElements(3, 17, 3, false));
        AssertEx.Throws<OperationCanceledException>(() => PackedConvolution.Pack(new float[256], 16, 16, 1, false, stop));
        var packed = PackedConvolution.Pack(new float[256], 16, 16, 1, false);
        float[] values = new float[16];
        AssertEx.Throws<NotSupportedException>(() => packed.Run(CpuKernelDispatch.Prepare(), values, values, new float[16], 1, 1, 1, 1));
        if (!cpu.UsesFp32Fma) return;
        AssertEx.Throws<OperationCanceledException>(() => packed.Run(cpu, values, values, new float[16], 1, 1, 1, 1, ct: stop));
        AssertEx.Throws<ArgumentException>(() => packed.Run(cpu, values, values, values, 1, 1, 1, 1));
        AssertEx.Throws<ArgumentException>(() => packed.Run(cpu, values, values, new float[16], 1, 1, 2, 1));
        var rng = new Random(221);
        float[] Data(int count) => Enumerable.Range(0, count).Select(i => rng.NextSingle() - .5f).ToArray();
        void Compare(int h, int w, int c, int n, int size, bool depthwise, int sy, int sx, bool planar)
        {
            int oh = (h - 1) / sy + 1, ow = (w - 1) / sx + 1, pad = size / 2;
            var input = Data(h * w * c);
            var weights = Data((depthwise ? 1 : c) * n * size * size);
            var bias = Data(n);
            var expected = new float[oh * ow * n];
            ConvolutionKernels.Conv(input, [1,c,h,w], weights, [n,depthwise ? 1 : c,size,size], bias, expected,
                [1,n,oh,ow], [sy,sx], [pad,pad,pad,pad], [1,1], depthwise ? c : 1);
            var x = new float[input.Length];
            for (int j = 0; j < h * w; j++)
            for (int k = 0; k < c; k++) x[j * c + k] = input[k * h * w + j];
            var kernel = PackedConvolution.Pack(weights, c, n, size, depthwise);
            Array.Fill(weights, float.NaN);
            var y = Enumerable.Repeat(-123f, expected.Length + 2).ToArray();
            void Run() => kernel.Run(cpu, planar ? input : x, bias, y.AsSpan(1, expected.Length), h, w, sy, sx, planar);
            Run();
            long before = GC.GetAllocatedBytesForCurrentThread();
            Run();
            AssertEx.Equal(0L, GC.GetAllocatedBytesForCurrentThread() - before);
            AssertEx.True(y[0] == -123f && y[^1] == -123f);
            for (int j = 0; j < oh * ow; j++)
            for (int k = 0; k < n; k++)
                AssertEx.True(Math.Abs(y[1 + j * n + k] - expected[k * oh * ow + j]) < 2e-5f);
        }
        foreach (int width in new[] { 1, 2, 5, 6, 7, 13, 31 })
        {
            Compare(3, width, 3, 24, 3, false, 2, 2, true);
            Compare(9, width, 3, 16, 3, false, 1, 1, true);
            Compare(8, width, 3, 24, 3, false, 2, 2, true);
            Compare(4, width, 1, 16, 3, false, 1, 1, false);
            Compare(5, width, 24, 48, 3, false, 2, 2, false);
            Compare(1, width, 39, 40, 1, false, 1, 1, false);
            foreach (int channels in new[] { 16, 24, 32, 48, 240 })
            {
                Compare(6, width, channels, channels, 3, true, 1, 1, false);
                Compare(7, width, channels, channels, 5, true, 1, 1, false);
                Compare(3, width, channels, channels, 5, true, 2, 1, false);
                Compare(2, width, channels, channels, 3, true, 1, 2, false);
            }
        }
    }

    private static void ConvPoint(TestContext _)
    {
        float[] x = [1,2,3,4,5,6, 10,20,30,40,50,60], y = new float[6];
        CpuKernelDispatch.Prepare().Conv2D(x, [1,2,2,3], [2,3], [1,2,1,1], [7], y, [1,1,2,3], [1,1], [0,0,0,0], [1,1], 1);
        Eq([39,71,103,135,167,199], y);
    }
    private static void PointwiseParity(TestContext context)
    {
        var random = new Random(3107);
        foreach (int width in new[] { 16, 128, 144 })
        {
            var x = Enumerable.Range(0, 64 * width).Select(_ => random.NextSingle() - .5f).ToArray();
            var w = Enumerable.Range(0, 32 * 8).Select(_ => random.NextSingle() - .5f).ToArray();
            var bias = Enumerable.Range(0, 8).Select(_ => random.NextSingle()).ToArray();
            var expected = new float[8 * width];
            var actual = new float[expected.Length];
            void Run(float[] result, CpuKernelMode mode) =>
                ConvolutionKernels.Conv(x, [1,64,1,width], w, [8,32,1,1], bias, result, [1,8,1,width],
                    [1,1], [0,0,0,0], [1,1], 2, mode: mode, useFp32: true);
            Run(expected, CpuKernelMode.Scalar);
            Run(actual, CpuKernelMode.Avx2);
            AssertEx.True(actual.Zip(expected).All(p => Math.Abs(p.First - p.Second) < 1e-5f));
        }
        foreach (int width in new[] { 7, 8, 11, 32 })
        {
            float[] input = Enumerable.Range(0, 2 * 6 * width).Select(index => random.NextSingle() * 20 - 10).ToArray();
            float[] weights = Enumerable.Range(0, 4 * 3).Select(index => random.NextSingle() * 2 - 1).ToArray();
            float[] bias = [0.1f, -0.3f, 0.7f, 0.9f];
            float[] expected = new float[2 * 4 * width], actual = new float[expected.Length];
            void Run(float[] output, CpuKernelMode mode) =>
                ConvolutionKernels.Conv(input, [2,6,1,width], weights, [4,3,1,1], bias, output, [2,4,1,width],
                    [1,1], [0,0,0,0], [1,1], 2, mode: mode);
            Run(expected, CpuKernelMode.Scalar);
            Run(actual, CpuKernelMode.Avx2);
            AssertEx.True(MemoryMarshal.AsBytes(expected.AsSpan())
                .SequenceEqual(MemoryMarshal.AsBytes(actual.AsSpan())));
        }
    }
    private static void WidePointwise(TestContext _)
    {
        var scalar = CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Scalar });
        var auto = CpuKernelDispatch.Prepare();
        AssertEx.True(!scalar.AllowAvx512);
        if (System.Runtime.Intrinsics.X86.Avx2.IsSupported)
            AssertEx.True(!CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Avx2 }).AllowAvx512);

        const int channels = 257, outputs = 9, plane = 240;
        var rng = new Random(149);
        float[] Values(int n) => Enumerable.Range(0, n).Select(i => rng.NextSingle() - .5f).ToArray();
        var input = Values(plane * channels);
        var weights = Values(outputs * channels);
        var expected = new float[plane * outputs];
        var actual = new float[expected.Length];
        foreach (var bias in new[] { Values(outputs), Array.Empty<float>() })
        {
            void Run(CpuKernelDispatch cpu, float[] result) =>
                cpu.Conv2D(input, [1,channels,3,80], weights, [outputs,channels,1,1], bias,
                    result, [1,outputs,3,80], [1,1], [0,0,0,0], [1,1], 1);
            Run(scalar, expected);
            Run(auto, actual);
            AssertEx.True(MemoryMarshal.AsBytes(expected.AsSpan())
                .SequenceEqual(MemoryMarshal.AsBytes(actual.AsSpan())));
        }
    }

    private static void PackedPointwise(TestContext _)
    {
        if (!System.Runtime.Intrinsics.X86.Avx2.IsSupported || !System.Runtime.Intrinsics.X86.Fma.IsSupported)
            return;
        var rng = new Random(439);
        float[] Values(int n) => Enumerable.Range(0, n).Select(i => rng.NextSingle() - .5f).ToArray();
        foreach (var (inputs, outputs, plane, panel) in new[]
            { (65, 68, 108, 64), (128, 244, 96, 240), (480, 64, 240, 64) })
        {
            var x = Values(inputs * plane);
            var w = Values(inputs * outputs);
            var bias = inputs == 480 ? Array.Empty<float>() : Values(outputs);
            var expected = new float[outputs * plane];
            Avx2Convolution.Pointwise(x, w, bias, expected, plane, useFma: false);
            var result = new float[expected.Length];
            foreach (bool wide in new[] { false, true })
            {
                int bytes = inputs * (panel + (wide ? 48 : 12)) * sizeof(double);
                var scratch = new byte[bytes + 2];
                scratch[0] = scratch[^1] = 99;
                result.AsSpan().Fill(-19);
                bool Run(int length, CancellationToken ct = default) =>
                    Avx2Convolution.TryPackedPointwise(x, w, bias, result, plane, scratch.AsSpan(1, length), wide, ct);
                AssertEx.True(!Run(inputs * (64 + 12) * sizeof(double) - 1));
                AssertEx.Throws<OperationCanceledException>(() => Run(bytes, new(true)));
                if (inputs == 480)
                    AssertEx.Throws<ArgumentException>(() => Avx2Convolution.TryPackedPointwise(
                        x, w, bias, result, plane, MemoryMarshal.AsBytes(x.AsSpan()), wide, default));
                AssertEx.True(result.All(v => v == -19));
                AssertEx.True(Run(bytes));
                long before = GC.GetAllocatedBytesForCurrentThread();
                bool ran = Run(bytes);
                long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
                AssertEx.True(ran && allocated == 0);
                AssertEx.True(scratch[0] == 99 && scratch[^1] == 99);
                AssertEx.True(MemoryMarshal.AsBytes(expected.AsSpan())
                    .SequenceEqual(MemoryMarshal.AsBytes(result.AsSpan())));
            }
        }
    }

    private static void RepeatedPointwise(TestContext _)
    {
        if (!System.Runtime.Intrinsics.X86.Avx2.IsSupported || !System.Runtime.Intrinsics.X86.Fma.IsSupported)
            return;
        var random = new Random(298);
        const int inputs = 65, outputs = 68;
        float[] Data(int length) => Enumerable.Range(0, length).Select(_ => random.NextSingle() - .5f).ToArray();
        foreach (var (width, height, start, count) in new[]
        {
            (80, 12, 1, 79), (80, 6, 29, 51), (160, 12, 43, 68), (80, 3, 64, 16),
            (16, 6, 5, 8), (36, 3, 15, 12), (80, 3, 19, 7), (80, 3, 1, 0)
        })
        {
            int plane = width * height;
            var data = Data(inputs * plane);
            for (int row = 0; row < data.Length; row += width)
                data.AsSpan(row + start, count).Fill(data[row + start - 1]);
            var weights = Data(inputs * outputs);
            float[] bias = height == 6 ? [] : Data(outputs);
            var expected = new float[plane * outputs];
            var buffer = new float[expected.Length + 2];
            buffer[0] = buffer[^1] = -19;
            foreach (bool wide in new[] { false, true })
            {
                // The scratch holds just one tile and 64 channels. A compact
                // copy of the input would not fit alongside them.
                byte[] scratch = new byte[inputs * (64 + (wide ? 48 : 12)) * sizeof(double) + 2];
                scratch[0] = scratch[^1] = 99;
                bool Run(CancellationToken ct = default) => Avx2Convolution.TryPackedPointwise(
                    data, weights, bias, buffer.AsSpan(1, expected.Length), plane,
                    scratch.AsSpan(1, scratch.Length - 2), wide, ct, width);
                void Check()
                {
                    Avx2Convolution.Pointwise(data, weights, bias, expected, plane, useFma: false);
                    buffer.AsSpan(1, expected.Length).Fill(float.NaN);
                    AssertEx.True(Run());
                    long before = GC.GetAllocatedBytesForCurrentThread();
                    bool ok = Run();
                    AssertEx.Equal(0L, GC.GetAllocatedBytesForCurrentThread() - before);
                    AssertEx.True(ok && scratch[0] == 99 && scratch[^1] == 99);
                    AssertEx.True(buffer[0] == -19 && buffer[^1] == -19);
                    AssertEx.True(MemoryMarshal.AsBytes(expected.AsSpan())
                        .SequenceEqual(MemoryMarshal.AsBytes(buffer.AsSpan(1, expected.Length))));
                }
                Check();
                AssertEx.Throws<OperationCanceledException>(() => Run(new(true)));
                if (count < 8) continue;
                int last = data.Length - width + start;
                float original = data[last];
                data[last] = original + 2; // Only the last row of the last channel differs.
                Check();
                data[last] = original;
            }
        }

        // Float equality merges these columns. Bitwise equality must not.
        var zeros = Enumerable.Repeat(-0f, 64 * 96).ToArray();
        zeros[^15] = 0f;
        var y = new float[64 * 96];
        AssertEx.True(Avx2Convolution.TryPackedPointwise(zeros, Enumerable.Repeat(1f, 64 * 64).ToArray(),
            Enumerable.Repeat(-0f, 64).ToArray(), y, 96, new byte[64 * 76 * 8], false, default, 16));
        AssertEx.Equal(0, BitConverter.SingleToInt32Bits(y[81]));
        AssertEx.Equal(int.MinValue, BitConverter.SingleToInt32Bits(y[80]));
    }

    private static void PointwiseWorkspace(TestContext _)
    {
        int[] shape = [1, 64, 1, 96];
        FixedValue[] values =
        [
            new("input", shape, -1, null), new("kernel", [64,64,1,1], 0, null),
            new("skip", shape, -1, null), new("conv", shape, -1, null),
            new("sum", shape, -1, null), new("later", [1,320,1,96], -1, null)
        ];
        FixedNode[] nodes =
        [
            new() { Name = "skip", Op = FixedOp.Relu, Inputs = [0], Output = 2 },
            new() { Name = "conv", Op = FixedOp.Conv, Inputs = [0,1], Output = 3,
                Strides = [1,1], Pads = [0,0,0,0], Dilations = [1,1] },
            new() { Name = "sum", Op = FixedOp.Add, Inputs = [2,3], Output = 4 },
            new() { Name = "later", Op = FixedOp.Concat, Inputs = [4,4,4,4,4], Output = 5, Axis = 1 }
        ];
        var tensors = values.Select((v, i) => new GraphTensor(v.Name, v.Shape,
            i == 0 ? TensorSource.Input : v.Constant ? TensorSource.Constant : TensorSource.Intermediate)).ToArray();
        var steps = nodes.Select(n => new GraphStep(n.Name, n.Op.ToString(), n.Inputs, n.Output)).ToArray();
        var kernel = new float[64 * 64];
        for (int i = 0; i < 64; i++) kernel[i * 65] = 2;
        var g = new FixedGraph
        {
            Values = values, Nodes = nodes, Graph = TensorGraph.Compile(tensors, steps, 5),
            Folded = [kernel], FuseHardSwish = new bool[nodes.Length]
        };
        g.PreparePointwise(default);
        int start = nodes[1].PointwiseScratchOffset;
        AssertEx.True(start >= g.Offsets[2] + values[2].Elements * sizeof(float));
        AssertEx.True(g.Plan.PeakWorkspaceBytes - start >= 64 * (64 + 48) * sizeof(double));
        var executor = new FixedGraphExecutor(g, CpuKernelDispatch.Prepare());
        foreach (int length in new[] { start, g.Plan.PeakWorkspaceBytes })
        {
            var arena = new byte[length];
            executor.Input(arena).Fill(3f);
            executor.ExecutePrefix(arena, default, default, null, 2, length);
            AssertEx.True(executor.Buffer(arena, 2).ToArray().All(x => x == 3f));
            AssertEx.True(executor.Buffer(arena, 3).ToArray().All(x => x == 6f));
        }
    }

    private static void ConvParity(TestContext _)
    {
        var random = new Random(607);
        float[] Values(int count) => Enumerable.Range(0, count)
            .Select(i => MathF.ScaleB(random.NextSingle() * 2 - 1, random.Next(-30, 30))).ToArray();
        void Compare(int groups, int inputs, int outputs, int height, int width, int kh, int kw,
            int sh, int stride, int[] pads, bool useBias, int dilation = 1)
        {
            int[] sx = [2, inputs * groups, height, width], sw = [outputs * groups, inputs, kh, kw];
            int oh = CpuKernelDispatch.ConvolutionExtent(height, kh, sh, pads[0], pads[2], dilation);
            int ow = CpuKernelDispatch.ConvolutionExtent(width, kw, stride, pads[1], pads[3], dilation);
            int[] sy = [2, outputs * groups, oh, ow];
            var x = Values(2 * inputs * groups * height * width);
            var w = Values(outputs * groups * inputs * kh * kw);
            float[] bias = useBias ? Values(outputs * groups) : [];
            var expected = new float[2 * outputs * groups * oh * ow];
            var actual = new float[expected.Length + 2];
            actual[0] = actual[^1] = -19;
            void Run(Span<float> target, CpuKernelMode mode, bool useFma = true) =>
                ConvolutionKernels.Conv(x, sx, w, sw, bias, target, sy, [sh, stride], pads, [dilation, dilation], groups, mode: mode, useFma: useFma);
            Run(expected, CpuKernelMode.Scalar);
            foreach (bool useFma in new[] { false, true })
            {
                var result = actual.AsSpan(1, expected.Length);
                result.Fill(float.NaN);
                Run(result, CpuKernelMode.Avx2, useFma);
                AssertEx.True(actual[0] == -19 && actual[^1] == -19);
                AssertEx.True(MemoryMarshal.AsBytes(expected.AsSpan())
                    .SequenceEqual(MemoryMarshal.AsBytes(result)),
                    $"groups={groups}, kernel={kh}x{kw}, width={width}, strides={sh}x{stride}, useFma={useFma}");
            }
        }
        foreach (int width in new[] { 1, 7, 8, 11, 12, 13, 16, 17, 18, 19, 31, 33, 37, 40, 80 })
        {
            Compare(2, 5, 9, 1, width, 1, 1, 1, 1, [0,0,0,0], true);
            Compare(1, 3, 5, 5, width, 3, 3, 2, 2, [1,1,1,1], true);
            Compare(2, 3, 2, 3, width, 3, 3, 1, 1, [2,0,0,2], false);
            Compare(3, 1, 1, 4, width, 5, 5, 2, 1, [2,2,2,2], true);
            Compare(2, 1, 1, 5, width, 3, 3, 1, 2, [0,1,2,1], false);
        }
        Compare(1, 3, 4, 4, 40, 2, 2, 1, 1, [0,0,1,1], true);
        Compare(3, 1, 1, 12, 80, 5, 5, 1, 1, [2,2,2,2], false);
        Compare(3, 1, 1, 11, 80, 5, 5, 2, 1, [2,2,2,2], true);
        Compare(1, 1, 1, 2, 80, 5, 5, 1, 1, [2,2,6,2], true);
        Compare(2, 1, 1, 4, 40, 7, 7, 1, 1, [3,3,3,3], false);
        Compare(1, 480, 4, 3, 80, 1, 1, 1, 1, [0,0,0,0], false);
        // A partial pixel tile and channel group, then both sides of the scratch limit.
        Compare(2, 37, 9, 1, 101, 1, 1, 1, 1, [0,0,0,0], true);
        Compare(1, 512, 8, 1, 96, 1, 1, 1, 1, [0,0,0,0], true);
        Compare(1, 513, 5, 1, 97, 1, 1, 1, 1, [0,0,0,0], false);
        Compare(2, 131, 3, 2, 40, 1, 3, 1, 1, [0,1,0,1], false);
        Compare(1, 37, 4, 1, 40, 1, 3, 1, 1, [0,1,0,1], true);
        Compare(3, 1, 1, 1, 40, 1, 5, 1, 1, [0,2,0,2], false);
        Compare(1, 2, 3, 7, 43, 3, 3, 1, 1, [2,2,2,2], true, dilation: 2);
        Compare(1, 2, 3, 4, 38, 5, 5, 1, 2, [6,7,3,4], false);
        Compare(1, 0, 4, 1, 24, 1, 1, 1, 1, [0,0,0,0], true);
        Compare(1, 2, 3, 0, 48, 3, 3, 1, 1, [2,2,2,2], true);
    }

    private static void DepthwiseWindows(TestContext _)
    {
        const int groups = 3;
        var random = new Random(536);
        float[] Data(int count) => Enumerable.Range(0, count).Select(_ => random.NextSingle() - .5f).ToArray();
        foreach (var (h, stride, bottom) in new[] { (1, 1, 2), (12, 1, 2), (11, 2, 2), (6, 2, 5) })
        foreach (int count in new[] { 0, 27, 28, 43, 44, 79 })
        foreach (int first in new[] { 1, 2, 3, 4, 80 - count })
        {
            if (first + count > 80) continue;
            int oh = (h + bottom - 3) / stride + 1;
            int[] sx = [1, groups, h, 80], sw = [groups, 1, 5, 5], sy = [1, groups, oh, 80];
            int[] strides = [stride, 1], pads = [2, 2, bottom, 2], unit = [1, 1];
            var x = Data(groups * h * 80);
            for (int i = 0; i < x.Length; i += 80)
                x.AsSpan(i + first, count).Fill(x[i + first - 1]);
            var weights = Data(groups * 25);
            float[] bias = stride == 2 ? [] : Data(groups);
            var expected = new float[groups * oh * 80];
            var result = new float[expected.Length + 2];
            result[0] = result[^1] = -13;
            void Run(Span<float> dst, CpuKernelMode mode, CancellationToken ct = default) =>
                ConvolutionKernels.Conv(x, sx, weights, sw, bias, dst, sy, strides, pads, unit, groups, ct, mode);
            void Check()
            {
                Run(expected, CpuKernelMode.Scalar);
                var dst = result.AsSpan(1, expected.Length);
                dst.Fill(float.NaN);
                Run(dst, CpuKernelMode.Avx2);
                long before = GC.GetAllocatedBytesForCurrentThread();
                Run(dst, CpuKernelMode.Avx2);
                AssertEx.Equal(0L, GC.GetAllocatedBytesForCurrentThread() - before);
                AssertEx.True(result[0] == -13 && result[^1] == -13);
                AssertEx.True(MemoryMarshal.AsBytes(expected.AsSpan())
                    .SequenceEqual(MemoryMarshal.AsBytes(dst)),
                    $"height={h} stride={stride} first={first} duplicates={count}");
            }
            Check();
            if (count < 28) continue;
            // A different tap in only the last input row must prevent reuse.
            x[x.Length - 80 + first + count / 2] += 2;
            Check();
            AssertEx.Throws<OperationCanceledException>(() =>
                Run(result.AsSpan(1, expected.Length), CpuKernelMode.Avx2, new(true)));
        }
    }

    private static void DepthwiseEdges(TestContext _)
    {
        if (!System.Runtime.Intrinsics.X86.Avx2.IsSupported) return;
        float[] x = new float[80], w = new float[25], y = new float[80];
        void Run(bool fma, float initial) => ConvolutionKernels.Conv(x, [1,1,1,80], w, [1,1,5,5],
            [initial], y, [1,1,1,80], [1,1], [2,2,2,2], [1,1], 1, mode: CpuKernelMode.Avx2, useFma: fma);
        foreach (bool fma in new[] { false, true })
        {
            Array.Fill(x, -0f);
            Array.Fill(w, 1f);
            Run(fma, -0f);
            AssertEx.True(y.All(value => BitConverter.SingleToInt32Bits(value) == int.MinValue));
            Array.Fill(x, 1f);
            foreach (int i in new[] { 10, 11, 13, 14, 24 })
            {
                w[i] = float.PositiveInfinity;
                Run(fma, 0f);
                for (int j = 0; j < y.Length; j++)
                {
                    int column = j + i - 12;
                    if (i != 24 && (uint)column < 80) AssertEx.True(float.IsPositiveInfinity(y[j]));
                    else AssertEx.Equal((float)(5 - Math.Max(0, 2 - j) - Math.Max(0, j - 77)), y[j]);
                }
                w[i] = 1f;
            }
        }
    }

    private static void VectorGuards(TestContext _)
    {
        float[] x = new float[80], w = new float[9];
        int[] sx = [1,1,2,40], sw = [1,1,3,3], st = [1,1], pads = [1,1,1,1];
        Array.Fill(x, -19);
        void Run(float[] input, ReadOnlySpan<float> weights, ReadOnlySpan<float> bias, CancellationToken ct = default) =>
            ConvolutionKernels.Conv(input, sx, weights, sw, bias, x, sx, st, pads, st, 1, ct, CpuKernelMode.Avx2);
        var data = new float[80];
        AssertEx.Throws<ArgumentException>(() => Run(x, w, []));
        AssertEx.Throws<ArgumentException>(() => Run(data, x.AsSpan(3, 9), []));
        AssertEx.Throws<ArgumentException>(() => Run(data, w, x.AsSpan(3, 1)));
        AssertEx.Throws<OperationCanceledException>(() => Run(data, w, [], new(true)));
        AssertEx.True(x.All(value => value == -19));
    }

    private static void VectorAllocation(TestContext _)
    {
        var x = new float[4 * 4 * 80];
        var y = new float[x.Length];
        var w = new float[4 * 4 * 9];
        // Prepare shapes outside the measurement. Tier 0 on .NET 8 can allocate
        // when materializing constant ReadOnlySpan literals at the call site.
        int[] shape = [1,4,4,80], three = [4,4,3,3], five = [4,1,5,5], one = [4,4,1,1];
        int[] padOne = [1,1,1,1], padTwo = [2,2,2,2], noPad = [0,0,0,0], unit = [1,1];
        void Run()
        {
            ConvolutionKernels.Conv(x, shape, w, three, [], y, shape, unit, padOne, unit, 1, mode: CpuKernelMode.Avx2);
            ConvolutionKernels.Conv(x, shape, w.AsSpan(0, 100), five, [], y, shape, unit, padTwo, unit, 4, mode: CpuKernelMode.Avx2);
            ConvolutionKernels.Conv(x, shape, w.AsSpan(0, 16), one, [], y, shape, unit, noPad, unit, 1, mode: CpuKernelMode.Avx2);
        }
        for (int i = 0; i < 10; i++) Run();
        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 50; i++) Run();
        AssertEx.Equal(0L, GC.GetAllocatedBytesForCurrentThread() - before);
    }

    private static void ConvThree(TestContext _)
    { float[] y = new float[2]; ConvolutionKernels.Conv([1,2,3,4,5,6,7,8,9,10,11,12], [1,1,3,4], [1,1,1,1,1,1,1,1,1], [1,1,3,3], [], y, [1,1,1,2], [1,1], [0,0,0,0], [1,1], 1); Eq([54,63], y); }
    private static void ConvGroups(TestContext _)
    {
        float[] y = new float[8]; ConvolutionKernels.Conv([1,2,3,4,10,20,30,40], [1,2,2,2], [2,3], [2,1,1,1], [], y, [1,2,2,2], [1,1], [0,0,0,0], [1,1], 2); Eq([2,4,6,8,30,60,90,120], y);
        float[] z = new float[4]; ConvolutionKernels.Conv([1,2,10,20,100,200,1000,2000], [1,4,1,2], [1,2,3,4], [2,2,1,1], [], z, [1,2,1,2], [1,1], [0,0,0,0], [1,1], 2); Eq([21,42,4300,8600], z);
    }
    private static void ConvGeometry(TestContext _)
    {
        float[] y = new float[4]; ConvolutionKernels.Conv([1,2,3,4,5,6], [1,1,2,3], [1,10], [1,1,1,2], [], y, [1,1,2,2], [1,2], [0,1,0,0], [1,1], 1); Eq([10,32,40,65], y);
        float[] z = new float[1]; ConvolutionKernels.Conv([1,2,3,4,5,6,7,8,9], [1,1,3,3], [1,1,1,1], [1,1,2,2], [], z, [1,1,1,1], [1,1], [0,0,0,0], [2,2], 1); Eq([20], z);
        float[] pad = new float[4]; ConvolutionKernels.Conv([1,2,3,4], [1,1,2,2], [1,1,1,1,1,1,1,1,1], [1,1,3,3], [], pad, [1,1,2,2], [1,1], [1,1,1,1], [1,1], 1); Eq([10,10,10,10], pad);
    }
    private static void Deconv(TestContext _)
    { float[] y = new float[4]; NchwKernels.ConvTranspose2([1,10], [1,2,1,1], [1,2,3,4,5,6,7,8], [2,1,2,2], [9], y, [1,1,2,2]); Eq([60,71,82,93], y); }
    private static void Resize(TestContext _)
    { float[] y = new float[12]; NchwKernels.ResizeNearest([1,2,3,4,5,6], [1,1,2,3], y, [1,1,3,4], [1,1,1.5f,1.5f]); Eq([1,1,2,3,1,1,2,3,4,4,5,6], y); }
    private static void Pool(TestContext _)
    {
        float[] y = new float[9]; NchwKernels.AveragePool([1,2,3,4], [1,1,2,2], y, [1,1,3,3], [2,2], [1,1], [1,1,1,1], false); Eq([1,1.5f,2,2,2.5f,3,3,3.5f,4], y);
        float[] z = new float[2]; NchwKernels.GlobalAveragePool([1,2,3,4,10,20,30,40], [1,2,2,2], z, [1,2,1,1]); Eq([2.5f,25], z);
    }
    private static void PoolF32(TestContext _)
    { float[] y = new float[1]; NchwKernels.GlobalAveragePool([16777216,1,-16777216],[1,1,1,3],y,[1,1,1,1]); Eq([0],y); }
    private static void Guards(TestContext _)
    {
        float[] x = [1,2,3,4], y = [99,99,99,99];
        float[] scales=[1,1,1,1]; AssertEx.Throws<ArgumentException>(()=>NchwKernels.ResizeNearest(x,[1,1,2,2],scales,[1,1,2,2],scales)); Eq([1,1,1,1],scales);
        AssertEx.Throws<ArgumentException>(() => ConvolutionKernels.Conv(x,[1,1,2,2],[1],[1,1,1,1],[],y,[1,1,2,2],[1,1],[0,0,0,0],[1,1],2)); Eq([99,99,99,99],y);
    }
    private static void Allocation(TestContext _)
    {
        float[] x = [1,2,3,4], w = [2], y = new float[4]; int[] sx = [1,1,2,2], sw = [1,1,1,1], st = [1,1], pad = [0,0,0,0];
        float[] scales = [1,1,1,1];
        void Run()
        {
            ConvolutionKernels.Conv(x,sx,w,sw,[],y,sx,st,pad,st,1);
            NchwKernels.ResizeNearest(x,sx,y,sx,scales);
            NchwKernels.AveragePool(x,sx,y,sx,st,st,pad,false);
        }
        for (int i = 0; i < 10; i++) Run();
        long before = GC.GetAllocatedBytesForCurrentThread(); for (int i = 0; i < 50; i++) Run();
        AssertEx.Equal(0L,GC.GetAllocatedBytesForCurrentThread()-before);
        ConvolutionKernels.Conv([], [0,1,2,2], w,sw,[],[],[0,1,2,2],st,pad,st,1);
    }
    private static void Cancellation(TestContext _)
    {
        float[] x=[1,2,3,4],y=[99,99,99,99]; CancellationToken ct=new(true);
        Action[] operations=[
            ()=>ConvolutionKernels.Conv(x,[1,1,2,2],[1],[1,1,1,1],[],y,[1,1,2,2],[1,1],[0,0,0,0],[1,1],1,ct),
            ()=>NchwKernels.ConvTranspose2([1],[1,1,1,1],x,[1,1,2,2],[],y,[1,1,2,2],ct),
            ()=>NchwKernels.GlobalAveragePool(x,[1,1,2,2],y.AsSpan(0,1),[1,1,1,1],ct),
            ()=>NchwKernels.AveragePool(x,[1,1,2,2],y,[1,1,2,2],[1,1],[1,1],[0,0,0,0],false,ct),
            ()=>NchwKernels.ResizeNearest(x,[1,1,2,2],y,[1,1,2,2],[1,1,1,1],ct),
        ];
        foreach(var operation in operations) { AssertEx.Throws<OperationCanceledException>(operation); Eq([99,99,99,99],y); }
    }
}
