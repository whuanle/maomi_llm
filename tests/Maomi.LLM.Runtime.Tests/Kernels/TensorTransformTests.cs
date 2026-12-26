using Maomi.LLM.Runtime.Kernels.Scalar;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;

namespace Maomi.LLM.Runtime.Tests.Kernels;

internal static class TensorTransformTests
{
    internal static IReadOnlyList<TestCase> All { get; } =
    [
        new("sequence-conv-fp32-fma-and-fallback", Sequence),
        new("fp32-erf-sigmoid-square", Functions),
        new("dispatched-batched-attention", Attention),
        new("softmax-normalization-gate-parity", Normalization),
        new("transpose-and-slice-runs", ContiguousRuns),
        new("compiled-tensor-graph", Graph), // Views share the source storage.
        new("projection-ties-guards", ProjectionGuards),
        new("fp32-panel-scratch-and-tails", FloatPanels),
        new("activation-tails-channel-last", ActivationTails),
        new("cpu-broadcast-planes", Planes),
        new("clip-simd-bitwise-and-guards", ClipParity),
        new("blocked-gemm-and-top1", Panels),
        new("packed-expanded-input-panels-and-fallback", ExpandedPanels),
        new("broadcast-rank-scalar-arithmetic", Broadcast),
        new("gemm-transpose-alpha-beta", Gemm), new("batched-matmul-broadcast", MatMul),
        new("reduce-negative-axis-keepdims", Reduce), new("transpose-five-dimensional", Transpose),
        new("reshape-squeeze-concat", ShapeTransforms), new("slice-exact-int64-sentinels", Slice),
        new("activations-softmax-opset12", Activations), new("shape-alias-overflow-cancel-guards", Guards),
        new("all-transform-primitives-warm-no-heap", TransformAllocation), new("every-primitive-precancel-no-writes", Cancellation)
    ];
    private static void Eq(float[] expected, float[] actual, float tolerance = 0)
    { AssertEx.Equal(expected.Length, actual.Length); for (int i = 0; i < expected.Length; i++) AssertEx.True(float.IsFinite(actual[i]) && Math.Abs(expected[i] - actual[i]) <= tolerance, $"element {i}: expected {expected[i]}, actual {actual[i]}"); }
    private static void ClipParity(TestContext _)
    {
        const TensorUnaryOperation op = TensorUnaryOperation.Clip;
        float[] samples = [-0f, 0f, float.NaN, float.NegativeInfinity, float.PositiveInfinity,
            -1f, 6f, 3f, BitConverter.Int32BitsToSingle(0x7fc12345), float.Epsilon];
        foreach (int count in new[] { 0, 7, 8, 9, 257, 263 })
        foreach (var (lower, upper) in new[] { (0f, 6f), (-1f, -0f), (-0f, 0f) })
        {
            var input = Enumerable.Range(0, count).Select(i => samples[i % samples.Length]).ToArray();
            var result = new float[count + 2];
            result[0] = result[^1] = -19;
            TensorTransformKernels.UnaryCore(input, result.AsSpan(1, count), op, lower, upper, true, default);
            for (int i = 0; i < count; i++)
                AssertEx.Equal(BitConverter.SingleToInt32Bits(Math.Clamp(input[i], lower, upper)),
                    BitConverter.SingleToInt32Bits(result[i + 1]));
            AssertEx.True(result[0] == -19 && result[^1] == -19);
        }
        var output = new float[samples.Length];
        AssertEx.Throws<ArgumentException>(() => TensorTransformKernels.UnaryCore(samples, output, op, 1, 0, true, default));
        AssertEx.Throws<ArgumentException>(() => TensorTransformKernels.UnaryCore(samples, samples, op, 0, 1, true, default));
        AssertEx.Throws<OperationCanceledException>(() => TensorTransformKernels.UnaryCore(samples, output, op, 0, 1, true, new(true)));
        AssertEx.True(output.All(x => x == 0));
    }

    private static void Sequence(TestContext _)
    {
        var fast = CpuKernelDispatch.Prepare(new() { AllowFp32Accumulation = true });
        var fallback = CpuKernelDispatch.Prepare(new() { AllowFp32Accumulation = true, Fma = FmaMode.Disabled });
        var rng = new Random(407);
        float[] Data(int n) => Enumerable.Range(0, n).Select(i => rng.NextSingle() * 2 - 1).ToArray();
        foreach (int taps in new[] { 1, 3 })
        foreach (int channels in new[] { 1, 2, 5 })
        foreach (bool biased in new[] { false, true })
        {
            const int groups = 2, inputs = 131, batches = 2;
            int outputs = groups * channels;
            int[] sx = [batches, groups * inputs, 1, 40], sw = [outputs, inputs, 1, taps], sy = [batches, outputs, 1, 40];
            int[] unit = [1,1], pads = [0,taps / 2,0,taps / 2];
            var x = Data(batches * groups * inputs * 40);
            var w = Data(outputs * inputs * taps);
            float[] b = biased ? Data(outputs) : [];
            var dst = new float[batches * outputs * 40];
            var strict = new float[dst.Length]; var fused = new float[dst.Length];
            for (int batch = 0; batch < batches; batch++)
            for (int o = 0; o < outputs; o++)
            for (int col = 0; col < 40; col++)
            {
                float sum = biased ? b[o] : 0;
                double exact = sum;
                for (int i = 0; i < inputs; i++)
                for (int tap = 0; tap < taps; tap++)
                {
                    int c = col + tap - taps / 2;
                    if ((uint)c >= 40) continue;
                    float value = x[((batch * groups + o / channels) * inputs + i) * 40 + c];
                    float scale = w[(o * inputs + i) * taps + tap];
                    sum = MathF.FusedMultiplyAdd(value, scale, sum);
                    exact += (double)value * scale;
                }
                int index = (batch * outputs + o) * 40 + col;
                strict[index] = (float)exact;
                fused[index] = sum;
            }
            foreach (var cpu in new[] { fast, fallback, CpuKernelDispatch.Prepare() })
            {
                cpu.Conv2D(x,sx,w,sw,b,dst,sy,unit,pads,unit,groups);
                Eq(cpu.UsesFp32Fma ? fused : strict, dst);
                long before = GC.GetAllocatedBytesForCurrentThread();
                cpu.Conv2D(x,sx,w,sw,b,dst,sy,unit,pads,unit,groups);
                AssertEx.Equal(0L, GC.GetAllocatedBytesForCurrentThread() - before);
            }
            Array.Fill(dst, 99f);
            AssertEx.Throws<OperationCanceledException>(() => fast.Conv2D(x,sx,w,sw,b,dst,sy,unit,pads,unit,groups,new(true)));
            AssertEx.True(dst.All(f => f == 99f));
        }
        float[] row = new float[40], result = new float[40];
        Array.Fill(row, 1f);
        fast.Conv2D(row,[1,1,1,40],[float.NaN,2,3],[1,1,1,3],[],result,[1,1,1,40],[1,1],[0,1,0,1],[1,1],1);
        AssertEx.True(result[0] == 5 && float.IsNaN(result[1]));
        AssertEx.Throws<ArgumentException>(() =>
            fast.Conv2D(row,[1,1,1,40],[1],[1,1,1,1],[],row,[1,1,1,40],[1,1],[0,0,0,0],[1,1],1));
    }

    private static void Functions(TestContext _)
    {
        var cpu = CpuKernelDispatch.Prepare(new() { AllowFp32Accumulation = true });
        float[] x = Enumerable.Range(-65536, 131073).Select(i => i / 8192f).ToArray();
        float[] expected = new float[x.Length], actual = new float[x.Length];
        TensorTransformKernels.Unary(x, expected, TensorUnaryOperation.Erf);
        cpu.Erf(x, actual);
        Eq(expected, actual, 6e-7f);
        TensorTransformKernels.Unary(x, expected, TensorUnaryOperation.Sigmoid);
        cpu.Sigmoid(x, actual);
        Eq(expected, actual, 1.2e-7f);
        float[] edge = [float.NaN, float.NegativeInfinity, float.PositiveInfinity, -0f, 0, float.MaxValue, float.MinValue, 1e-30f];
        float[] dest = new float[edge.Length];
        cpu.Erf(edge, dest);
        AssertEx.True(float.IsNaN(dest[0]) && dest[1] == -1 && dest[2] == 1 && float.IsNegative(dest[3]) &&
            dest[4] == 0 && dest[5] == 1 && dest[6] == -1 && MathF.Abs(dest[7]) < 1e-7f);
        cpu.Sigmoid(edge, dest);
        AssertEx.True(float.IsNaN(dest[0]) && dest.AsSpan(1).SequenceEqual([0f,1f,.5f,.5f,1f,0f,.5f]));
        AssertEx.Throws<ArgumentException>(() => cpu.Sigmoid(edge, edge));
        AssertEx.Throws<OperationCanceledException>(() => cpu.Sigmoid(edge, dest, new(true)));
        // Portable AOT can use MathF.Pow even on an AVX2 host. Only the FP32 fast
        // path replaces a broadcast exponent of two with a multiply.
        float[] exponent = [2f];
        var scalar = CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Scalar });
        foreach (var kernels in new[] { scalar, cpu })
        {
            kernels.Binary(x, [x.Length], exponent, [], actual, [x.Length], TensorBinaryOperation.Pow);
            Eq(x.Select(v => kernels.UsesFp32Fma ? v * v : MathF.Pow(v, exponent[0])).ToArray(), actual);
        }
        cpu.Binary([2,3,4,5,6,7],[2,3],[2,3],[2,1],actual.AsSpan(0,6),[2,3],TensorBinaryOperation.Pow);
        Eq([4,9,16,125,216,343],actual[..6]);
    }

    private static void Attention(TestContext _)
    {
        var rng = new Random(4071);
        float[] Data(int size) => Enumerable.Range(0, size).Select(i => rng.NextSingle() * 2 - 1).ToArray();
        var fast = CpuKernelDispatch.Prepare(new() { AllowFp32Accumulation = true });
        var separate = CpuKernelDispatch.Prepare(new() { Fma = FmaMode.Disabled });
        var scalar = CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Scalar });
        foreach ((int m, int k, int n) in new[] { (3,5,7), (4,1,8), (7,4,9), (40,40,15), (40,15,40), (8,0,13) })
        {
            int[] sa = [2,1,m,k], sb = [1,3,k,n], sy = [2,3,m,n];
            var a = Data(2*m*k); var b = Data(3*k*n);
            var expected = new float[6*m*n]; var actual = new float[expected.Length];
            TensorTransformKernels.MatMul(a, sa, b, sb, expected, sy);
            foreach (var cpu in new[] { scalar, separate, fast })
            {
                Array.Fill(actual, float.NaN);
                cpu.MatMul(a, sa, b, sb, actual, sy);
                Eq(expected, actual);
                long before = GC.GetAllocatedBytesForCurrentThread();
                cpu.MatMul(a, sa, b, sb, actual, sy);
                AssertEx.Equal(0L, GC.GetAllocatedBytesForCurrentThread() - before);
            }
        }
        var x = Data(64);
        AssertEx.Throws<ArgumentException>(() => fast.MatMul(x,[8,8],x,[8,8],x,[8,8]));
        AssertEx.Throws<ArgumentException>(() => fast.MatMul(x,[8,8],x,[4,16],new float[128],[8,16]));
        AssertEx.Throws<OperationCanceledException>(() => fast.MatMul(x,[8,8],x,[8,8],new float[64],[8,8],new(true)));
    }

    private static void Normalization(TestContext _)
    {
        var rng = new Random(721);
        foreach (var cpu in new[] { CpuKernelDispatch.Prepare(new() { AllowFp32Accumulation = true }),
            CpuKernelDispatch.Prepare(), CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Scalar }) })
        {
            foreach (int n in new[] { 1, 4, 7, 8, 13, 40, 257, 4097 })
            {
                var x = Enumerable.Range(0, n * 3).Select(i => rng.NextSingle() * 14 - 7).ToArray();
                var expected = new float[x.Length]; var actual = new float[x.Length];
                var divided = x.Select(v => v / 1.4142135f).ToArray();
                cpu.Erf(divided, expected);
                for (int j = 0; j < x.Length; j++) expected[j] = x[j] * (expected[j] + 1);
                cpu.ErfGate(x, actual, 1.4142135f, 1);
                Eq(expected, actual);
                x[0] = float.MinValue;
                x[1] = float.MaxValue;
                x[2] = float.MaxValue;
                TensorTransformKernels.Softmax(x, [3,1,n], expected, 1);
                cpu.Softmax(x, [3,1,n], actual, -2);
                Eq(expected, actual, 1e-7f);
                float[] inPlace = x.ToArray();
                cpu.Softmax(inPlace, [3,1,n], inPlace, -2);
                Eq(expected, inPlace, 1e-7f);
                int[] shape = [3,n];
                // Warm the exact measured calls, including the extreme-value paths.
                cpu.Softmax(x, shape, actual, -1);
                cpu.ErfGate(x, actual, 1.4142135f, 1);
                long before = GC.GetAllocatedBytesForCurrentThread();
                cpu.Softmax(x, shape, actual, -1);
                cpu.ErfGate(x, actual, 1.4142135f, 1);
                AssertEx.Equal(0L, GC.GetAllocatedBytesForCurrentThread() - before);
            }
            float[] logits = [0, 1e-8f, -1, -2, -3, -4, -5, -6, -7];
            float[] full = new float[9], score = new float[1];
            int[] ids = new int[1];
            cpu.Softmax(logits, [1,9], full, -1);
            PackedLinear.Pack(new float[9],1,9).Top1(cpu,[1],logits,new float[9],ids,score);
            AssertEx.Equal(Array.IndexOf(full, full.Max()), ids[0]);
            if (cpu.UsesFp32Fma) AssertEx.True(MathF.Abs(full.Max() - score[0]) <= 2e-7f);
            else AssertEx.Equal(full.Max(), score[0]);
            cpu.Softmax([], [3,0], [], -1);
            float[] dst = [1,1,1,1];
            AssertEx.Throws<ArgumentException>(() => cpu.Softmax([1,2,3,float.NaN],[2,2],dst,-1));
            AssertEx.Throws<ArgumentException>(() => cpu.ErfGate(dst,dst,1,1));
            AssertEx.Throws<ArgumentException>(() => cpu.ErfGate([1,2,3,4],dst,0,1));
            AssertEx.Throws<OperationCanceledException>(() => cpu.Softmax([1,2,3,4],[2,2],dst,-1,new(true)));
            AssertEx.Throws<OperationCanceledException>(() => cpu.ErfGate([1,2,3,4],dst,1,1,new(true)));
            Eq([1,1,1,1],dst);
        }
    }

    private static void ContiguousRuns(TestContext _)
    {
        float[] input = Enumerable.Range(0, 2*3*5*7).Select(i => (float)i).ToArray();
        var result = new float[input.Length];
        TensorTransformKernels.Transpose(input, [2,3,5,7], result, [5,2,7,3], [2,0,3,1]);
        for (int i = 0; i < input.Length; i++)
            AssertEx.Equal(input[((i / 21 % 2 * 3 + i % 3) * 5 + i / 42) * 7 + i / 3 % 7], result[i]);
        TensorTransformKernels.Transpose(input, [2,3,5,7], result, [3,2,5,7], [1,0,2,3]);
        for (int i = 0; i < input.Length; i++)
            AssertEx.Equal(input[(i / 35 % 2 * 3 + i / 70) * 35 + i % 35], result[i]);
        var slice = new float[2*2*3*7];
        TensorTransformKernels.Slice(input,[2,3,5,7],slice,[2,2,3,7],[1,0,1,0],[-1,2,1,1]);
        for (int i = 0; i < slice.Length; i++)
            AssertEx.Equal(input[((1 - i / 42) * 3 + (i / 21 % 2) * 2) * 35 + 7 + i % 21], slice[i]);
        var longRun = new float[9000];
        longRun[^1] = 7;
        var copy = new float[9000];
        TensorTransformKernels.Slice(longRun,[3,3000],copy,[3,3000],[0,0],[1,1]);
        Eq(longRun,copy);
        TensorTransformKernels.Transpose([4],[],copy.AsSpan(0,1),[],[]);
        AssertEx.Equal(4f,copy[0]);
        TensorTransformKernels.Slice([], [0,2], [], [0,1], [0,1], [1,1]);
    }

    private static void Graph(TestContext _)
    {
        GraphTensor[] tensors = [new("x", [2, 3], TensorSource.Input), new("bias", [3], TensorSource.Constant),
            new("y", [2, 3]), new("view", [6]), new("output", [6])];
        GraphStep[] steps = [new("bias", "Add", [0, 1], 2), new("flatten", "Reshape", [2], 3, view: true),
            new("activate", "Relu", [3], 4)];
        var plan = TensorGraph.Compile(tensors, steps, 4);
        AssertEx.Equal(plan.Offsets[2], plan.Offsets[3]);
        AssertEx.True(plan.Offsets[4] != plan.Offsets[3] && plan.Offsets[1] == -1);
        AssertEx.Equal(1, plan.Consumers[2]);
        AssertEx.Throws<ArgumentException>(() => TensorGraph.Compile(tensors, [steps[1],steps[0],steps[2]],4));
        AssertEx.Throws<ArgumentException>(() => TensorGraph.Compile(tensors, [steps[0],steps[0]],2));
        AssertEx.Throws<ArgumentException>(() => TensorGraph.Compile(tensors, [steps[0],new("bad","Reshape",[1],3,true),steps[2]],4));
    }

    private static void Planes(TestContext _)
    {
        var cpu = CpuKernelDispatch.Prepare();
        foreach (int n in new[] { 1, 7, 8, 31, 1025 })
        foreach (var op in new[] { TensorBinaryOperation.Add, TensorBinaryOperation.Sub, TensorBinaryOperation.Div, TensorBinaryOperation.Mul })
        {
            float[] x = Enumerable.Range(1, n*6).Select(i => i*.013f).ToArray(), z = [2,3,4];
            float[] expected = new float[x.Length], actual = new float[x.Length];
            TensorTransformKernels.Binary(z,[1,3,1,1],x,[2,3,1,n],expected,[2,3,1,n],op);
            cpu.Binary(z,[1,3,1,1],x,[2,3,1,n],actual,[2,3,1,n],op);
            Eq(expected, actual);
        }
    }

    private static void Panels(TestContext _)
    {
        var rng = new Random(407);
        foreach (int n in new[] { 1, 7, 8, 13, 32, 97 })
        foreach (int m in new[] { 1, 4, 7 })
        {
            const int k = 19;
            float[] Pick(int len) => Enumerable.Range(0,len).Select(i => rng.NextSingle()*2-1).ToArray();
            var x = Pick(m*k); var w = Pick(n*k); var b = Pick(n);
            float[] y = new float[m*n], reference = new float[m*n], probabilities = new float[m*n];
            TensorTransformKernels.Gemm(x,[m,k],w,[k,n],b,[n],reference,[m,n],false,false,1,1);
            TransformerKernels.SoftmaxRows(reference,probabilities,m,n);
            var packed = PackedLinear.Pack(w,k,n);
            foreach (var mode in new[]{CpuKernelMode.Scalar,CpuKernelMode.Auto})
            foreach (var fma in new[]{FmaMode.Disabled,FmaMode.Auto})
            {
                var cpu = CpuKernelDispatch.Prepare(new(){ Mode=mode, Fma=fma });
                cpu.Linear(x,w,b,y,m,k,n);
                Eq(reference,y);
                packed.Project(cpu,x,b,y);
                Eq(reference,y);
                int[] ids = new int[m]; float[] scores = new float[m];
                packed.Top1(cpu,x,b,y,ids,scores,default);
                for (int i=0;i<m;i++)
                {
                    var row=probabilities.AsSpan(i*n,n);
                    int id=0;
                    for(int j=1;j<n;j++) if(row[j]>row[id])id=j;
                    AssertEx.Equal(id,ids[i]);
                    AssertEx.Equal(row[id],scores[i]);
                }
            }
        }
    }

    private static void ExpandedPanels(TestContext _)
    {
        var random = new Random(3401);
        float[] Data(int length) => Enumerable.Range(0, length).Select(i => random.NextSingle() - .5f).ToArray();
        var scalar = CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Scalar });
        var choices = new List<CpuKernelDispatch> { CpuKernelDispatch.Prepare(),
            CpuKernelDispatch.Prepare(new() { Fma = FmaMode.Disabled }) };
        if (System.Runtime.Intrinsics.X86.Avx2.IsSupported)
            choices.Add(CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Avx2 }));
        foreach ((int k, int n) in new[] { (1, 256), (17, 255), (37, 263), (120, 6625), (256, 513), (257, 520) })
        {
            var head = PackedLinear.Pack(Data(k * n), k, n);
            var x = Data(4 * k);
            var bias = Data(n);
            var expected = new float[4 * n];
            head.Project(scalar, x, bias, expected);
            var ids = new int[4]; var scores = new float[4];
            var expectedIds = new int[4]; var expectedScores = new float[4];
            head.Top1(scalar, x, bias, new float[4 * n], expectedIds, expectedScores);
            foreach (var cpu in choices)
            foreach (int extra in new[] { 0, 8 * k - 1, 8 * k })
            {
                var buffer = new float[4 * n + extra + 2];
                buffer[0] = buffer[^1] = -19;
                void Run() => head.Top1(cpu, x, bias, buffer.AsSpan(1, buffer.Length - 2), ids, scores);
                Run();
                long before = GC.GetAllocatedBytesForCurrentThread();
                Run();
                AssertEx.Equal(0L, GC.GetAllocatedBytesForCurrentThread() - before);
                AssertEx.True(buffer[0] == -19 && buffer[^1] == -19);
                AssertEx.True(ids.SequenceEqual(expectedIds));
                for (int i = 0; i < scores.Length; i++)
                    AssertEx.Equal(BitConverter.SingleToInt32Bits(expectedScores[i]), BitConverter.SingleToInt32Bits(scores[i]));
                AssertEx.True(System.Runtime.InteropServices.MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(
                    System.Runtime.InteropServices.MemoryMarshal.AsBytes(buffer.AsSpan(1, expected.Length))));
            }
        }
    }

    private static void FloatPanels(TestContext _)
    {
        var cpu = CpuKernelDispatch.Prepare(new() { AllowFp32Accumulation = true });
        var rng = new Random(739);
        float[] Data(int size) => Enumerable.Range(0,size).Select(i => rng.NextSingle() - .5f).ToArray();
        foreach (int rows in new[] { 1, 4, 7, 8, 12, 17, 40 })
        foreach (int n in new[] { 8, 17, 80, 113 })
        {
            const int k = 37;
            var a = Data(rows * k); var b = Data(k * n); var bias = Data(n);
            var reference = new float[rows * n]; var logits = new float[rows * n];
            TensorTransformKernels.Gemm(a, [rows,k], b, [k,n], bias, [n], reference, [rows,n], false, false, 1, 1);
            cpu.Linear(a,b,bias,logits,rows,k,n);
            Eq(reference, logits, 2e-6f);
            TransformerKernels.SoftmaxRows(logits, reference, rows, n);
            var packed = PackedLinear.Pack(b,k,n);
            var packedOutput = new float[rows * n];
            packed.Project(cpu, a, bias, packedOutput);
            Eq(logits, packedOutput);
            foreach (int scratch in new[] { packed.ScratchElements, packed.PreferredScratchElements(cpu) })
            {
                int[] ids = new int[rows]; float[] scores = new float[rows];
                packed.Top1(cpu,a,bias,new float[scratch],ids,scores);
                for (int r = 0; r < rows; r++)
                {
                    var row = reference.AsSpan(r*n,n);
                    int best = 0;
                    for (int i = 1; i < n; i++) if (row[best] < row[i]) best = i;
                    AssertEx.Equal(best, ids[r]);
                    AssertEx.True(MathF.Abs(row[best] - scores[r]) <= 2e-7f);
                }
            }
        }
        var invalid = PackedLinear.Pack(new float[8],1,8);
        float[] b8 = new float[8];
        AssertEx.Throws<ArgumentException>(() => invalid.Project(cpu,[1],b8,b8));
        AssertEx.Throws<ArgumentException>(() => invalid.Project(cpu,[1],b8,new float[7]));
        AssertEx.Throws<OperationCanceledException>(() => invalid.Project(cpu,[1],b8,new float[8],new(true)));
        b8[4] = float.NaN;
        AssertEx.Throws<InvalidDataException>(() => invalid.Top1(cpu,[1],b8,new float[8],new int[1],new float[1]));
        var erf = Data(257); var target = new float[erf.Length]; var actual = new float[erf.Length];
        TensorTransformKernels.Unary(erf, target, TensorUnaryOperation.Erf);
        cpu.Erf(erf,actual);
        Eq(target, actual, 6e-7f);
    }

    private static void ProjectionGuards(TestContext _)
    {
        var cpu = CpuKernelDispatch.Prepare();
        var head = PackedLinear.Pack([0, 0, 0], 1, 3);
        float[] scratch = new float[3], scores = new float[1];
        int[] ids = [-1];
        foreach (float epsilon in new[] { 0f, 1e-9f })
        {
            head.Top1(cpu, [1], [-1, 0, epsilon], scratch, ids, scores);
            AssertEx.Equal(1, ids[0]);
            AssertEx.Equal((float)(1 / (2 + Math.Exp(-1))), scores[0]);
        }
        head.Top1(cpu, [1], [1, 1, 0], scratch, ids, scores, skipZeroClassScore: true);
        AssertEx.Equal(0, ids[0]);
        AssertEx.Equal(0f, scores[0]);
        var blank = PackedLinear.Pack([0, 0], 1, 2);
        blank.Top1(cpu, [1], [0, 1e-8f], scratch, ids, scores, skipZeroClassScore: true);
        AssertEx.Equal(0, ids[0]);
        AssertEx.Equal(0f, scores[0]);
        var cancelled = new CancellationToken(true);
        AssertEx.Throws<OperationCanceledException>(() => PackedLinear.Pack([1], 1, 1, cancelled));
        AssertEx.Throws<OperationCanceledException>(() => head.Top1(cpu, [1], [1, 2, 3], scratch, ids, scores, cancelled));
        AssertEx.Throws<ArgumentException>(() => head.Top1(cpu, [1], scratch, scratch, ids, scores));
        AssertEx.Throws<ArgumentException>(() => head.Top1(cpu, [1], [1, 2, 3], scratch, ids, scratch.AsSpan(1, 1)));
        AssertEx.Throws<ArgumentException>(() => head.Top1(cpu, [1], [1, 2, 3], scratch.AsSpan(1), ids, scores));
        AssertEx.Throws<ArgumentException>(() => PackedLinear.Pack([1], 2, 1));
    }

    private static void ActivationTails(TestContext _)
    {
        var cpu = CpuKernelDispatch.Prepare();
        var scalar = CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Scalar });
        float[] x = Enumerable.Range(-51, 103).Select(i => i / 7f).ToArray();
        float[] reference = new float[x.Length], actual = new float[x.Length];
        scalar.HardSwish(x, reference, 1f / 6, .5f);
        cpu.HardSwish(x, actual, 1f / 6, .5f);
        Eq(reference, actual);
        scalar.Erf(x, reference);
        cpu.Erf(x, actual);
        Eq(reference, actual, 1e-7f);
        float[] src = Enumerable.Range(0, 2 * 37 * 15).Select(i => (float)i).ToArray();
        float[] dst = new float[src.Length];
        TensorTransformKernels.Transpose(src, [2, 37, 3, 5], dst, [2, 3, 5, 37], [0, 2, 3, 1]);
        for (int n = 0; n < 2; n++)
        for (int c = 0; c < 37; c++)
        for (int t = 0; t < 15; t++)
            AssertEx.Equal(src[(n * 37 + c) * 15 + t], dst[(n * 15 + t) * 37 + c]);
        var squeezed = new float[src.Length];
        TensorTransformKernels.Transpose(src, [2, 37, 15], squeezed, [2, 15, 37], [0, 2, 1]);
        Eq(dst, squeezed);
    }

    private static void Broadcast(TestContext _)
    {
        float[] y = new float[6]; TensorTransformKernels.Binary([1,2,3,4,5,6], [1,2,3], [10,20], [2,1], y, [1,2,3], TensorBinaryOperation.Add); Eq([11,12,13,24,25,26], y);
        float[] z = new float[6]; TensorTransformKernels.Binary(y, [1,2,3], [2], [], z, [1,2,3], TensorBinaryOperation.Mul); Eq([22,24,26,48,50,52], z);
        TensorTransformKernels.Binary([2,3], [2], [3], [], z.AsSpan(0,2), [2], TensorBinaryOperation.Pow); AssertEx.Equal(8f,z[0]); AssertEx.Equal(27f,z[1]);
    }
    private static void Gemm(TestContext _)
    {
        float[] y = new float[4]; TensorTransformKernels.Gemm([1,4,2,5,3,6], [3,2], [1,2,3,4,5,6], [2,3], [1,2], [2], y, [2,2], true, true, 2, 3); Eq([31,70,67,160], y);
        TensorTransformKernels.Gemm([1,2,3,4], [2,2], [5,6,7,8], [2,2], [0], [], y, [2,2], false, false, 1, 1); Eq([19,22,43,50], y);
    }
    private static void MatMul(TestContext _)
    { float[] y = new float[4]; TensorTransformKernels.MatMul([1,2,3,4,5,6,7,8], [2,1,2,2], [10,20], [1,2,1], y, [2,1,2,1]); Eq([50,110,170,230], y); }
    private static void Reduce(TestContext _)
    {
        float[] y = new float[2]; TensorTransformKernels.ReduceMean([1,2,3,4,5,6], [1,2,3], y, [1,2,1], [-1], true); Eq([2,5], y);
        float[] z = new float[3]; TensorTransformKernels.ReduceMean([1,2,3,4,5,6], [1,2,3], z, [3], [0,1], false); Eq([2.5f,3.5f,4.5f], z);
    }
    private static void Transpose(TestContext _)
    { float[] y = new float[8]; TensorTransformKernels.Transpose([0,1,2,3,4,5,6,7], [2,1,2,1,2], y, [2,2,1,1,2], [2,0,3,1,4]); Eq([0,1,4,5,2,3,6,7], y); }
    private static void ShapeTransforms(TestContext _)
    {
        int[] shape = new int[2]; TensorTransformKernels.ReshapeShape([2,3,4], [0,-1], shape); AssertEx.True(shape.SequenceEqual([2,12]));
        TensorTransformKernels.SqueezeShape([1,2,1,3], [0,-2], shape); AssertEx.True(shape.SequenceEqual([2,3]));
        float[] y = new float[6]; TensorTransformKernels.ConcatPart([1,2], [2,1], y, [2,3], 1, 0); TensorTransformKernels.ConcatPart([3,4,5,6], [2,2], y, [2,3], 1, 1); Eq([1,3,4,2,5,6], y);
    }
    private static void Slice(TestContext _)
    {
        int[] shape = new int[1], offsets = new int[1]; long[] steps = new long[1];
        TensorTransformKernels.SliceParameters([5], [-1], [long.MinValue], [0], [-2], offsets, steps, shape); AssertEx.Equal(3,shape[0]);
        float[] y = new float[3]; TensorTransformKernels.Slice([1,2,3,4,5], [5], y, shape, offsets, steps); Eq([5,3,1], y);
        TensorTransformKernels.SliceParameters([5], [0], [long.MaxValue], [0], [2], offsets, steps, shape); TensorTransformKernels.Slice([1,2,3,4,5], [5], y, shape, offsets, steps); Eq([1,3,5], y);
        TensorTransformKernels.SliceParameters([5], [long.MinValue], [long.MaxValue], [0], [long.MaxValue], offsets, steps, shape); AssertEx.Equal(1,shape[0]);
    }
    private static void Activations(TestContext _)
    {
        float[] y = new float[3]; TensorTransformKernels.Unary([-10,0,10], y, TensorUnaryOperation.HardSigmoid, .2f,.5f); Eq([0,.5f,1],y);
        TensorTransformKernels.Unary([-10,0,10], y, TensorUnaryOperation.Clip,-2,3); Eq([-2,0,3],y);
        TensorTransformKernels.Unary([1,4,9], y, TensorUnaryOperation.Sqrt); Eq([1,2,3],y);
        float[] z = new float[4]; TensorTransformKernels.Softmax([0,0,0,0], [1,2,2], z, 1); Eq([.25f,.25f,.25f,.25f],z);
    }
    private static void Guards(TestContext _)
    {
        float[] x = [1,2,3,4], y = [99,99,99,99];
        AssertEx.Throws<ArgumentException>(() => TensorTransformKernels.Binary(x,[2,2],[1,2,3],[3],y,[2,2],TensorBinaryOperation.Add)); Eq([99,99,99,99],y);
        AssertEx.Throws<ArgumentException>(() => TensorTransformKernels.Binary([1],[],[2],[],y,[2,2],TensorBinaryOperation.Add)); Eq([99,99,99,99],y);
        foreach (int invalid in new[] { -1, (int)TensorBinaryOperation.Pow + 1, int.MaxValue })
        {
            AssertEx.Throws<ArgumentException>(() => TensorTransformKernels.Binary(x,[2,2],[1],[],y,[2,2],(TensorBinaryOperation)invalid));
            Eq([99,99,99,99],y);
        }
        int[] shape=[77,88]; AssertEx.Throws<ArgumentException>(()=>TensorTransformKernels.ReshapeShape([4],[-1,-1],shape)); AssertEx.True(shape.SequenceEqual([77,88]));
        AssertEx.Throws<ArgumentException>(() => TensorTransformKernels.Unary(x,x,TensorUnaryOperation.Relu));
        int[] aliasShape=[2,2,99,99]; AssertEx.Throws<ArgumentException>(()=>TensorTransformKernels.Copy([1,2,3,4],aliasShape.AsSpan(0,2),System.Runtime.InteropServices.MemoryMarshal.Cast<int,float>(aliasShape.AsSpan()),[2,2])); AssertEx.True(aliasShape.SequenceEqual([2,2,99,99]));
        AssertEx.Throws<OverflowException>(() => TensorTransformKernels.Count([int.MaxValue,2]));
        AssertEx.Throws<ArgumentException>(() => TensorTransformKernels.Transpose(x,[2,2],y,[2,2],[0,0])); Eq([99,99,99,99],y);
        AssertEx.Throws<OperationCanceledException>(() => TensorTransformKernels.Unary(x,y,TensorUnaryOperation.Relu,ct:new(true))); Eq([99,99,99,99],y);
        float[] guard = [-77,0,0,0,0,-88]; TensorTransformKernels.Unary(x,guard.AsSpan(1,4),TensorUnaryOperation.Relu); Eq([-77,1,2,3,4,-88],guard);
    }
    private static void TransformAllocation(TestContext _)
    {
        TensorTransformKernels.Binary([], [0,2],[1],[],[],[0,2],TensorBinaryOperation.Add);
        float[] x=[1,2,3,4],b=[1],y=new float[4];
        for (int i=0;i<8;i++) AllTransforms(x,b,y);
        long before=GC.GetAllocatedBytesForCurrentThread(); for(int i=0;i<16;i++) AllTransforms(x,b,y);
        AssertEx.Equal(0L,GC.GetAllocatedBytesForCurrentThread()-before);
    }
    private static void AllTransforms(float[] x,float[] b,float[] y)
    {
        ReadOnlySpan<int> shape = stackalloc int[] { 2,2 };
        ReadOnlySpan<int> perm = stackalloc int[] { 1,0 };
        ReadOnlySpan<int> reduced = stackalloc int[] { 2,1 };
        ReadOnlySpan<int> axis = stackalloc int[] { -1 };
        ReadOnlySpan<int> origin = stackalloc int[] { 0,0 };
        ReadOnlySpan<long> step = stackalloc long[] { 1,1 };
        ReadOnlySpan<int> flat = stackalloc int[] { 4 };
        TensorTransformKernels.Binary(x,shape,b,[],y,shape,TensorBinaryOperation.Add);
        TensorTransformKernels.Unary(x,y,TensorUnaryOperation.Relu);
        TensorTransformKernels.Transpose(x,shape,y,shape,perm);
        TensorTransformKernels.MatMul(x,shape,x,shape,y,shape);
        TensorTransformKernels.Gemm(x,shape,x,shape,b,[],y,shape,false,false,1,1);
        TensorTransformKernels.ReduceMean(x,shape,y.AsSpan(0,2),reduced,axis,true);
        TensorTransformKernels.Softmax(x,shape,y,-1);
        TensorTransformKernels.Slice(x,shape,y,shape,origin,step);
        TensorTransformKernels.ConcatPart(x,shape,y,shape,0,0);
        TensorTransformKernels.Copy(x,shape,y,flat);
    }
    private static void Cancellation(TestContext _)
    {
        float[] x=[1,2,3,4],y=[99,99,99,99]; CancellationToken ct=new(true);
        Action[] operations=[
            ()=>TensorTransformKernels.Binary(x,[2,2],[1],[],y,[2,2],TensorBinaryOperation.Add,ct),
            ()=>TensorTransformKernels.Unary(x,y,TensorUnaryOperation.Relu,ct:ct),
            ()=>TensorTransformKernels.Copy(x,[2,2],y,[4],ct),
            ()=>TensorTransformKernels.Transpose(x,[2,2],y,[2,2],[1,0],ct),
            ()=>TensorTransformKernels.ReduceMean(x,[2,2],y.AsSpan(0,1),[],[],false,ct),
            ()=>TensorTransformKernels.Slice(x,[2,2],y,[2,2],[0,0],[1,1],ct),
            ()=>TensorTransformKernels.ConcatPart(x,[2,2],y,[2,2],0,0,ct),
            ()=>TensorTransformKernels.Gemm(x,[2,2],x,[2,2],[1],[],y,[2,2],false,false,1,1,ct),
            ()=>TensorTransformKernels.MatMul(x,[2,2],x,[2,2],y,[2,2],ct),
            ()=>TensorTransformKernels.Softmax(x,[2,2],y,1,ct)
        ];
        foreach(var operation in operations) { AssertEx.Throws<OperationCanceledException>(operation); Eq([99,99,99,99],y); }

        // A single-CPU worker can finish a two-million-element write pass
        // in one time slice, before the cancelling thread gets scheduled.
        const int axis = 8_000_000;
        float[] largeInput = new float[axis], largeOutput = Enumerable.Repeat(77f, axis).ToArray();
        using var cancellation = new CancellationTokenSource();
        using var started = new ManualResetEventSlim();
        Task largeAxisRun = Task.Run(() =>
        {
            started.Set();
            TensorTransformKernels.Softmax(largeInput, [1, axis, 1], largeOutput,
                1, false, cancellation.Token);
        });
        AssertEx.True(started.Wait(TimeSpan.FromSeconds(10)));
        // SpinUntil eventually sleeps for a timer tick, longer than the entire
        // write pass on some hosts. Observe its first store without that delay.
        var wait = System.Diagnostics.Stopwatch.StartNew();
        while (Volatile.Read(ref largeOutput[0]) == 77f && wait.Elapsed < TimeSpan.FromSeconds(30))
            Thread.SpinWait(64);
        AssertEx.True(Volatile.Read(ref largeOutput[0]) != 77f);
        cancellation.Cancel();
        AssertEx.Throws<OperationCanceledException>(() => largeAxisRun.GetAwaiter().GetResult());
        AssertEx.Equal(77f, Volatile.Read(ref largeOutput[^1]));
    }
}
