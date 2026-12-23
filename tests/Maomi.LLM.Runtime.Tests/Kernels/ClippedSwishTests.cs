using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels.X86;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

namespace Maomi.LLM.Runtime.Tests.Kernels;

internal static class ClippedSwishTests
{
    private sealed class Trace : IFixedGraphTrace
    {
        public int Count { get; private set; }
        public void Node(string name, ReadOnlySpan<float> values) => Count++;
    }

    private enum Source { Input, Depthwise, Pointwise }

    private static FixedGraph Compile(bool extraConsumer, Source kind = Source.Input, int inputs = 64)
    {
        int[] shape = kind switch
        {
            Source.Pointwise => [1, inputs, 3, 80],
            Source.Depthwise => [1, 2, 5, 160],
            _ => [263]
        };
        float[][] weights = [[.58607715f], [3], [0], [6], [6], [.1675188f], [.0000347f]];
        List<FixedValue> values = [new("x", shape, -1, null)];
        for (int i = 0; i < weights.Length; i++)
            values.Add(new($"k{i}", [1], i, null));
        List<FixedNode> nodes = [];
        int source = 0;
        if (kind == Source.Pointwise)
        {
            weights = [.. weights, Enumerable.Range(0, 64 * inputs).Select(i => (i % 23 - 11) / 13f).ToArray()];
            values.Add(new("filters", [64, inputs, 1, 1], 7, null));
            source = values.Count;
            nodes.Add(new() { Name = "pointwise", Op = FixedOp.Conv, Inputs = [0, 8], Output = source,
                Pads = [0, 0, 0, 0], Strides = [1, 1], Dilations = [1, 1] });
            shape = [1, 64, 3, 80];
            values.Add(new("pointwise", shape, -1, null));
        }
        else if (kind == Source.Depthwise)
        {
            weights = [.. weights, Enumerable.Range(0, 18).Select(i => (i - 9) / 17f).ToArray(), [.2f, -.3f]];
            values.Add(new("filters", [2, 1, 3, 3], 7, null));
            values.Add(new("bias", [2], 8, null));
            source = values.Count;
            nodes.Add(new() { Name = "depthwise", Op = FixedOp.Conv, Inputs = [0, 8, 9], Output = source,
                Groups = 2, Pads = [1, 1, 1, 1], Strides = [1, 1], Dilations = [1, 1] });
            values.Add(new("depthwise", shape, -1, null));
        }
        int Add(FixedOp op, params int[] inputs)
        {
            string name = $"op{nodes.Count}";
            nodes.Add(new() { Name = name, Op = op, Inputs = inputs, Output = values.Count });
            values.Add(new(name, shape, -1, null));
            return values.Count - 1;
        }
        int value = Add(FixedOp.Add, source, 1);
        int biased = Add(FixedOp.Add, value, 2);
        int clip = Add(FixedOp.Clip, biased, 3, 4);
        int product = Add(FixedOp.Mul, value, clip);
        int divided = Add(FixedOp.Div, product, 5);
        int scaled = Add(FixedOp.Mul, 6, divided);
        int result = Add(FixedOp.Add, scaled, 7);
        if (extraConsumer) Add(FixedOp.Add, result, kind == Source.Input ? clip : source);
        var tensors = values.Select((v, i) => new GraphTensor(v.Name, v.Shape,
            i == 0 ? TensorSource.Input : v.Constant ? TensorSource.Constant : TensorSource.Intermediate)).ToArray();
        var steps = nodes.Select(n => new GraphStep(n.Name, n.Op.ToString(), n.Inputs, n.Output)).ToArray();
        var graph = new FixedGraph
        {
            Graph = TensorGraph.Compile(tensors, steps, values.Count - 1),
            Values = values.ToArray(), Nodes = nodes.ToArray(), Folded = weights,
            FuseHardSwish = new bool[nodes.Count]
        };
        ClippedSwish.Prepare(graph, new GraphSlots(default, weights), default);
        graph.PreparePointwise(default);
        return graph;
    }

    internal static void Graph(TestContext _)
    {
        AssertEx.True(Compile(true).Nodes[0].Activation is null);
        var g = Compile(false);
        AssertEx.True(g.Nodes[0].Activation is not null);
        var executor = new FixedGraphExecutor(g, CpuKernelDispatch.Prepare());
        var arena = new byte[g.Plan.PeakWorkspaceBytes];
        var input = Enumerable.Range(0, 263).Select(i => (i - 130) / 19f).ToArray();
        var trace = new Trace();
        input.CopyTo(executor.Input(arena));
        executor.Execute(arena, default, trace);
        AssertEx.Equal(7, trace.Count);
        var expected = executor.Output(arena).ToArray();
        input.CopyTo(executor.Input(arena));
        executor.Execute(arena, default);
        EqualBits(expected, executor.Output(arena));

        input.CopyTo(executor.Input(arena));
        executor.ExecutePrefix(arena, default, default, null, 3, arena.Length);
        var clip = executor.Buffer(arena, g.Nodes[2].Output);
        for (int i = 0; i < input.Length; i++)
            AssertEx.Equal(Math.Clamp(input[i] + .58607715f + 3f, 0f, 6f), clip[i]);
    }

    internal static void DepthwiseGraph(TestContext _) => ConvolutionGraph(Source.Depthwise);
    internal static void PointwiseGraph(TestContext _)
    {
        ConvolutionGraph(Source.Pointwise);

        // The smaller input shifts the planner's slots. The activation would
        // overwrite part of the compact prefix before it had been consumed.
        var graph = Compile(false, Source.Pointwise, inputs: 32);
        int conv = graph.Nodes[0].Output, result = graph.Nodes[7].Output;
        int distance = Math.Abs(graph.Offsets[result] - graph.Offsets[conv]);
        AssertEx.True(distance > 0 && distance < graph.Values[conv].Elements * sizeof(float));
        AssertEx.True(graph.Nodes[1].Activation is null);
        var exec = new FixedGraphExecutor(graph, CpuKernelDispatch.Prepare());
        var arena = new byte[graph.Plan.PeakWorkspaceBytes];
        var input = Enumerable.Range(0, graph.Values[0].Elements).Select(i => (i % 17 - 8) / 5f).ToArray();
        input.CopyTo(exec.Input(arena));
        exec.Execute(arena, default, new Trace());
        var expected = exec.Output(arena).ToArray();
        Array.Clear(arena);
        input.CopyTo(exec.Input(arena));
        exec.Execute(arena, default);
        EqualBits(expected, exec.Output(arena));
    }

    private static void ConvolutionGraph(Source kind)
    {
        foreach (bool branch in new[] { false, true })
        {
            var graph = Compile(branch, kind);
            AssertEx.True(graph.Nodes[1].Activation is not null, $"Missing activation for {kind}, branch={branch}, offsets={string.Join(',', graph.Offsets)}");
            AssertEx.Equal(!branch && kind == Source.Depthwise, DepthwiseSwish.Matches(graph, 0));
            var input = Enumerable.Range(0, graph.Values[0].Elements).Select(i => (i % 13 - 6) / 7f).ToArray();
            if (kind == Source.Pointwise)
            {
                for (int i = 0; i < input.Length; i += 80)
                    input.AsSpan(i + 27, 36).Fill(input[i + 26]);
                int start = graph.Nodes[0].PointwiseScratchOffset;
                AssertEx.True(start >= 0 && graph.Plan.PeakWorkspaceBytes - start >= 64 * (64 + 48) * sizeof(double),
                    $"Pointwise scratch starts at {start}, peak={graph.Plan.PeakWorkspaceBytes}");
                AssertEx.True(graph.Offsets[graph.Nodes[0].Output] != graph.Offsets[graph.Nodes[7].Output],
                    $"Expected distinct slots, branch={branch}, offsets={string.Join(',', graph.Offsets)}");
            }
            foreach (var options in new CpuKernelOptions[] { new(), new() { Fma = FmaMode.Disabled },
                new() { Mode = CpuKernelMode.Scalar } })
            {
                var exec = new FixedGraphExecutor(graph, CpuKernelDispatch.Prepare(options));
                var arena = new byte[graph.Plan.PeakWorkspaceBytes];
                var trace = new Trace();
                input.CopyTo(exec.Input(arena));
                exec.Execute(arena, default, trace);
                AssertEx.Equal(graph.Nodes.Length, trace.Count);
                var expected = exec.Output(arena).ToArray();
                input.CopyTo(exec.Input(arena));
                exec.Execute(arena, default);
                EqualBits(expected, exec.Output(arena));
                if (kind == Source.Pointwise)
                {
                    // Force compact packing to decline after graph matching.
                    graph.Nodes[0].PointwiseScratchOffset = arena.Length - 1;
                    input.CopyTo(exec.Input(arena));
                    exec.Execute(arena, default);
                    EqualBits(expected, exec.Output(arena));
                    graph.PreparePointwise(default);
                }
                foreach (int end in new[] { 1, 4, 7, 8 })
                {
                    int id = graph.Nodes[end - 1].Output;
                    input.CopyTo(exec.Input(arena));
                    exec.ExecutePrefix(arena, default, default, trace, end, arena.Length);
                    var partial = exec.Buffer(arena, id).ToArray();
                    Array.Clear(arena);
                    input.CopyTo(exec.Input(arena));
                    exec.ExecutePrefix(arena, default, default, null, end, arena.Length);
                    EqualBits(partial, exec.Buffer(arena, id));
                }
            }
        }
    }

    internal static void ExpandedRows(TestContext _)
    {
        var op = new ClippedSwish(.13f, 3f, 0f, 6f, 6f, .12345f, -.67f);
        foreach (int width in new[] { 16, 37, 80, 160, 512 })
        foreach (int kept in new[] { 1, 3, 7, 8, 9, 15, 28, 61, width - 8 })
        {
            if (kept > width - 8) continue;
            int skip = width - kept;
            var compact = Enumerable.Range(0, width * 3).Select(i => (i % 79 - 39) / 7f).ToArray();
            compact.AsSpan(3 * kept).Fill(float.NaN);
            var expected = new float[compact.Length];
            var result = new float[compact.Length + 2];
            result[0] = result[^1] = -99;
            for (int start = 1; start <= kept; start++)
            {
                for (int row = 0; row < 3; row++)
                for (int j = 0; j < width; j++)
                    expected[row * width + j] = compact[row * kept + (j < start ? j : Math.Max(start - 1, j - skip))];
                op.Run(expected, expected, default);
                var dst = result.AsSpan(1, expected.Length);
                dst.Fill(float.NaN);
                long before = GC.GetAllocatedBytesForCurrentThread();
                op.RunExpanded(compact, dst, width, start, skip, default);
                AssertEx.Equal(0L, GC.GetAllocatedBytesForCurrentThread() - before);
                EqualBits(expected, dst);
                AssertEx.True(result[0] == -99 && result[^1] == -99);
            }
        }
        var x = new float[160];
        var y = Enumerable.Repeat(18f, 160).ToArray();
        AssertEx.Throws<ArgumentException>(() => op.RunExpanded(x, x, 80, 1, 8, default));
        AssertEx.Throws<ArgumentException>(() => op.RunExpanded(x, y, 80, 0, 8, default));
        AssertEx.Throws<ArgumentException>(() => op.RunExpanded(x, y, 80, 73, 8, default));
        AssertEx.Throws<ArgumentException>(() => op.RunExpanded(x, y, 80, 1, 7, default));
        AssertEx.Throws<OperationCanceledException>(() => op.RunExpanded(x, y, 80, 1, 8, new(true)));
        AssertEx.True(y.All(v => v == 18f));
    }

    internal static void MixedTiles(TestContext _)
    {
        if (!Avx2.IsSupported || !Fma.IsSupported) return;
        const int inputs = 32, outputs = 68, plane = 240;
        var op = new ClippedSwish(.37f, 3f, 0f, 6f, 6f, .16f, .0001f);
        var random = new Random(651);
        float[] Data(int length) => Enumerable.Range(0, length).Select(_ => random.NextSingle() - .5f).ToArray();
        var weights = Data(inputs * outputs);
        var bias = Data(outputs);
        var expected = new float[outputs * plane];
        var compact = new float[expected.Length];
        var result = new float[expected.Length];
        var scratch = new byte[inputs * (64 + 48) * sizeof(double)];
        // A compact 3-row plane can end with 0, 1, 2 or 3 twelve-pixel tiles.
        foreach (int duplicates in new[] { 16, 28, 24, 20, 76 })
        {
            var x = Data(inputs * plane);
            for (int i = 0; i < x.Length; i += 80)
                x.AsSpan(i + 3, duplicates).Fill(x[i + 2]);
            Avx2Convolution.Pointwise(x, weights, bias, expected, plane, useFma: false);
            op.Run(expected, expected, default);
            foreach (bool wide in new[] { false, true })
            {
                compact.AsSpan().Fill(float.NaN);
                AssertEx.True(Avx2Convolution.TryPackedPointwiseCompact(x, weights, bias, compact, plane,
                    scratch, wide, default, 80, out int start, out int skip));
                AssertEx.Equal(3, start);
                AssertEx.Equal(duplicates, skip);
                AssertEx.True(float.IsNaN(compact[(80 - skip) * 3 * outputs]));
                op.RunExpanded(compact, result, 80, start, skip, default);
                EqualBits(expected, result);
            }
        }
    }

    internal static void DepthwiseWindows(TestContext _)
    {
        if (!Avx2.IsSupported || !Fma.IsSupported) return;
        var scalar = CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Scalar });
        var swish = new ClippedSwish(-0f, 3f, 0f, 6f, 6f, .117f, -0f);
        var random = new Random(579);
        float[] Data(int count) => Enumerable.Range(0, count).Select(_ => random.NextSingle() - .5f).ToArray();
        foreach (var (height, stride) in new[] { (1, 1), (5, 2), (12, 1), (24, 2) })
        foreach (int count in new[] { 0, 33, 34, 65, 66, 97, 98, 129, 130, 159 })
        foreach (int first in new[] { 1, 2, 3, 4, 160 - count })
        {
            if (first + count > 160) continue;
            int rows = (height - 1) / stride + 1;
            var x = Data(3 * height * 160);
            for (int r = 0; r < x.Length; r += 160)
                x.AsSpan(r + first, count).Fill(x[r + first - 1]);
            var weights = Data(27);
            float[] bias = [.125f, -0f, -.37f];
            var expected = new float[3 * rows * 160];
            var result = new float[x.Length + 41];
            void Check()
            {
                scalar.Conv2D(x, [1, 3, height, 160], weights, [3, 1, 3, 3], bias,
                    expected, [1, 3, rows, 160], [stride, 1], [1, 1, 1, 1], [1, 1], 3);
                swish.Run(expected, expected, default);
                foreach (int offset in new[] { 0, 39 })
                {
                    result[0] = result[^1] = -17;
                    x.CopyTo(result, offset + 1);
                    var src = result.AsSpan(offset + 1, x.Length);
                    var dst = result.AsSpan(1, expected.Length);
                    long before = GC.GetAllocatedBytesForCurrentThread();
                    DepthwiseSwish.Run(src, weights, bias, dst, height, stride, swish, default);
                    AssertEx.Equal(0L, GC.GetAllocatedBytesForCurrentThread() - before);
                    AssertEx.True(result[0] == -17 && result[^1] == -17);
                    EqualBits(expected, dst);
                }
            }
            Check();
            if (count < 34) continue;
            x[x.Length - 160 + first + count / 2] += 1;
            Check();
            weights[3] = float.PositiveInfinity;
            weights[5] = float.NegativeInfinity;
            Check();
            AssertEx.Throws<ArgumentException>(() => DepthwiseSwish.Run(result.AsSpan(0, x.Length), weights,
                bias, result.AsSpan(1, expected.Length), height, stride, swish, default));
            AssertEx.Throws<OperationCanceledException>(() => DepthwiseSwish.Run(x, weights, bias,
                result.AsSpan(0, expected.Length), height, stride, swish, new(true)));
        }
    }

    internal static void Buffers(TestContext _)
    {
        var op = new ClippedSwish(.5f, 3f, 0f, 6f, 6f, .117f, -.125f);
        foreach (int count in new[] { 0, 1, 7, 8, 9, 255, 256, 263 })
        {
            float[] x = Enumerable.Range(0, count).Select(i => (i % 43 - 22) / 4f).ToArray();
            float[] expected = x.Select(v =>
            {
                float a = v + .5f;
                return .117f * (a * Math.Clamp(a + 3f, 0f, 6f) / 6f) + -.125f;
            }).ToArray();
            op.Run(x, x, default);
            EqualBits(expected, x);
        }
        float[] buffer = Enumerable.Repeat(77f, 65).ToArray();
        AssertEx.Throws<ArgumentException>(() => op.Run(buffer.AsSpan(1), buffer.AsSpan(0, 64), default));
        AssertEx.Throws<ArgumentException>(() => op.Run(buffer, buffer.AsSpan(1), default));
        AssertEx.Throws<OperationCanceledException>(() => op.Run(buffer, buffer, new(true)));
        AssertEx.True(buffer.All(v => v == 77f));
    }

    private static void EqualBits(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual,
        [System.Runtime.CompilerServices.CallerLineNumber] int line = 0) =>
        AssertEx.True(MemoryMarshal.AsBytes(expected).SequenceEqual(MemoryMarshal.AsBytes(actual)), $"Bitwise mismatch at line {line}");
}
