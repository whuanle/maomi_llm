using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;

namespace Maomi.LLM.Runtime.Tests.Kernels;

internal static class OcrKernelTests
{
    internal static IReadOnlyList<TestCase> All { get; } =
    [
        new("row-mean-ordered-sums-and-tails", OrderedMeans),
        new("packed-channels-last-geometry-and-guards", ChannelsLast),
        new("conv-1x1-nonsquare-channels", ConvPoint), new("conv-3x3-independent-sums", ConvThree),
        new("conv-grouped-depthwise", ConvGroups), new("conv-asymmetric-stride-dilation", ConvGeometry),
        new("pointwise-batches-groups-tail-scalar-parity", PointwiseParity),
        new("conv-vector-blocks-groups-padding-bitwise", ConvParity),
        new("conv-vector-guards-cancellation", VectorGuards),
        new("conv-vector-warm-no-heap", VectorAllocation),
        new("conv-transpose-iohw-bias-once", Deconv), new("nearest-asymmetric-noninteger", Resize),
        new("pool-excludes-padding-global", Pool), new("global-pool-f32-spatial-reduction-order", PoolF32),
        new("zero-axes-warm-no-heap", Allocation), new("conv-guards", Guards), new("image-precancel-no-writes", Cancellation)
    ];
    private static void Eq(float[] expected, float[] actual, float tolerance = 0)
    { AssertEx.Equal(expected.Length, actual.Length); for (int i = 0; i < expected.Length; i++) AssertEx.True(float.IsFinite(actual[i]) && Math.Abs(expected[i] - actual[i]) <= tolerance, $"element {i}: expected {expected[i]}, actual {actual[i]}"); }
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
            AssertEx.True(System.Runtime.InteropServices.MemoryMarshal.AsBytes(expected.AsSpan())
                .SequenceEqual(System.Runtime.InteropServices.MemoryMarshal.AsBytes(actual.AsSpan())));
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
                AssertEx.True(System.Runtime.InteropServices.MemoryMarshal.AsBytes(expected.AsSpan())
                    .SequenceEqual(System.Runtime.InteropServices.MemoryMarshal.AsBytes(result)),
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
        Compare(2, 1, 1, 4, 40, 7, 7, 1, 1, [3,3,3,3], false);
        Compare(1, 480, 4, 3, 80, 1, 1, 1, 1, [0,0,0,0], false);
        Compare(2, 131, 3, 2, 40, 1, 3, 1, 1, [0,1,0,1], false);
        Compare(1, 37, 4, 1, 40, 1, 3, 1, 1, [0,1,0,1], true);
        Compare(3, 1, 1, 1, 40, 1, 5, 1, 1, [0,2,0,2], false);
        Compare(1, 2, 3, 7, 43, 3, 3, 1, 1, [2,2,2,2], true, dilation: 2);
        Compare(1, 2, 3, 4, 38, 5, 5, 1, 2, [6,7,3,4], false);
        Compare(1, 0, 4, 1, 24, 1, 1, 1, 1, [0,0,0,0], true);
        Compare(1, 2, 3, 0, 48, 3, 3, 1, 1, [2,2,2,2], true);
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
