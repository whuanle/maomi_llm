using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Onnx;

namespace Maomi.LLM.Runtime.Models.Vision.Yolo;

// Static 640x640 FP32 YOLOv8n, batch 1. Graph identity includes node inputs, attributes,
// output layout, split sizes, resize scales, DFL weights, anchors and strides. Only the
// 63 learned Conv pairs are variable. Other exports go through the normal ONNX compiler.
internal sealed class YoloV8Plan
{
    private const string Template = "310CB1CAC6F1D90B60FBDEB570C6B091ABAE28D7342233AC9AC1CE425622CF5B";
    internal required Step[] Steps { get; init; }
    // The padded 642x642x3 input and 322x322x16 first output coexist. Their
    // 64-byte aligned allocations set the peak in both validated schedules.
    private const int WorkspaceBytes = 11_581_760;
    internal const int SessionBytes = WorkspaceBytes + (3 * 640 * 640 + 84 * 8400) * sizeof(float) + 4096;
    internal const int WorkspaceElements = WorkspaceBytes / sizeof(float);

    internal static YoloV8Plan? TryCompile(YoloValidatedPackage package, CancellationToken token,
        Func<int, bool> reserveExpansion, bool allowAvx512)
    {
        if (package.Metadata.Opset != 17 || package.Metadata.Names.Length != 80 ||
            package.Metadata.OutputShape is not [1, 84, 8400]) return null;
        Dictionary<string, ReadOnlyMemory<byte>>? weights;
        try
        {
            weights = MatchWeights(package.OnnxBytes, token);
        }
        catch (Exception error) when (error is InvalidDataException or ArgumentException or OverflowException or IndexOutOfRangeException)
        {
            // The probe reads initializers before validating the model header. Let
            // the ONNX compiler determine the first error and its exception type.
            return null;
        }
        if (weights is null) return null;

        // Keep all existing type, operator, opset and shape validation, including the
        // ModelProto fields outside GraphProto. No generic execution workspace is retained.
        var compiled = Compiler.Compile(package.OnnxBytes, [1, 3, 640, 640], token);
        if (compiled.Opset != 17) return null;
        // 30 stride-one kernels with C >= 32 each expand from 9 to 16 coefficients.
        // Reserve up front. A tight or concurrently exhausted budget can still use
        // direct convolution with exactly the original parameter count.
        const int expansion = 5_612_544;
        bool winograd = reserveExpansion(expansion);
        var plan = new Builder(weights, token, winograd, allowAvx512).Build();
        int learnedBytes = weights.Values.Sum(data => data.Length);
        int packedBytes = plan.Steps.Sum(step => step.Kernel?.PackedBytes ?? 0);
        if (packedBytes != learnedBytes + (winograd ? expansion : 0))
            throw new InvalidOperationException("Inconsistent YOLOv8 weight layout.");
        return plan;
    }

    private static Dictionary<string, ReadOnlyMemory<byte>>? MatchWeights(byte[] image, CancellationToken token)
    {
        ReadOnlyMemory<byte> graph = new Proto(image).Bytes(7);
        if (graph.Length != 12_834_835) return null;

        var weights = new Dictionary<string, ReadOnlyMemory<byte>>(126, StringComparer.Ordinal);
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        Span<byte> extent = stackalloc byte[8];
        int position = 0;
        foreach (var data in new Proto(graph, 8192).Many(5))
        {
            token.ThrowIfCancellationRequested();
            var tensor = new Proto(data);
            string name = tensor.Text(8);
            if (name == "model.22.dfl.conv.weight" || !name.EndsWith(".weight", StringComparison.Ordinal) &&
                !name.EndsWith(".bias", StringComparison.Ordinal)) continue;
            if (!tensor.Has(9) || weights.Count >= 126) return null;
            var values = tensor.Bytes(9);
            if (!graph.Span.Overlaps(values.Span, out int start) || !weights.TryAdd(name, values)) return null;
            BinaryPrimitives.WriteInt32LittleEndian(extent, start);
            BinaryPrimitives.WriteInt32LittleEndian(extent[4..], values.Length);
            hash.AppendData(extent);
            hash.AppendData(graph.Span[position..start]);
            position = start + values.Length;
        }
        hash.AppendData(graph.Span[position..]);
        if (weights.Count != 126 || Convert.ToHexString(hash.GetHashAndReset()) != Template) return null;
        return weights;
    }

    internal enum Operation { Input, Conv, Pool, Join, Decode }

    // Each allocation includes a one-pixel zero border. Multiple views can write
    // disjoint channels of the same NHWC pixel, e.g. Split -> bottleneck -> Concat.
    internal sealed class Storage(int size, int channels, int first)
    {
        internal readonly int Size = size;
        internal readonly int Channels = channels;
        internal readonly int Row = (size + 2) * channels;
        internal readonly int First = first;
        internal bool NeedsBorder;
        internal int Last = first;
        internal int Offset;
    }

    internal sealed record Map(Storage Storage, int Channel, int Channels)
    {
        internal int Size => Storage.Size;
        internal int Pixel => Storage.Channels;
        internal int Row => Storage.Row;
        internal int Start => Storage.Offset + Row + Pixel + Channel;
        internal Map Slice(int start, int count)
        {
            if (start < 0 || count <= 0 || start + count > Channels)
                throw new InvalidOperationException("Invalid YOLOv8 channel view.");
            return new(Storage, Channel + start, count);
        }
    }

    internal sealed record Step(string Name, Operation Kind, Map Source, Map Target,
        Map? Extra = null, YoloV8Convolution? Kernel = null, int Anchor = 0);

    private sealed class Builder(Dictionary<string, ReadOnlyMemory<byte>> weights, CancellationToken token,
        bool winograd, bool allowAvx512)
    {
        private readonly List<Storage> _buffers = [];
        private readonly List<Step> _steps = [];

        internal YoloV8Plan Build()
        {
            Map input = Allocate(640, 3);
            Add(new("images", Operation.Input, input, input));
            Map x = Conv("0", input, 16, 3, 2);
            x = C2f("2", Conv("1", x, 32, 3, 2), 32, 1, true);
            Map p3 = C2f("4", Conv("3", x, 64, 3, 2), 64, 2, true);
            Map p4 = C2f("6", Conv("5", p3, 128, 3, 2), 128, 2, true);
            Map p5 = C2f("8", Conv("7", p4, 256, 3, 2), 256, 1, true);

            Map pool = Allocate(20, 512);
            x = Conv("9.cv1", p5, 128, target: pool.Slice(0, 128));
            for (int i = 1; i <= 3; i++)
            {
                Map next = pool.Slice(i * 128, 128);
                Add(new($"9.pool{i}", Operation.Pool, x, next));
                x = next;
            }
            Map deep = Conv("9.cv2", pool, 256);
            Map middle = C2f("12", Join("11", deep, p4), 128, 1, false);
            Map fine = C2f("15", Join("14", middle, p3), 64, 1, false);
            Head(fine, 0, 0);
            Map medium = C2f("18", Join("17", Conv("16", fine, 64, 3, 2), middle), 128, 1, false);
            Head(medium, 1, 6400);
            Map coarse = C2f("21", Join("20", Conv("19", medium, 128, 3, 2), deep), 256, 1, false);
            Head(coarse, 2, 8000);

            var lives = _buffers.Select((b, i) => new BufferLifetime($"map{i}",
                checked((b.Size + 2) * b.Row * sizeof(float)), 64, b.First, b.Last)).ToList();
            for (int i = 0; i < _steps.Count; i++)
                if (_steps[i].Kernel is { ScratchElements: > 0 } kernel)
                    lives.Add(new($"tiles{i}", kernel.ScratchElements * sizeof(float), 64, i, i));
            var plan = BufferLifetimePlanner.Plan(_steps.Select(s => s.Name).ToArray(), lives);
            for (int i = 0; i < _buffers.Count; i++) _buffers[i].Offset = plan.Buffers[i].Offset / sizeof(float);
            int scratch = _buffers.Count;
            foreach (var step in _steps)
                if (step.Kernel is { ScratchElements: > 0 } kernel)
                    kernel.ScratchOffset = plan.Buffers[scratch++].Offset / sizeof(float);
            if (plan.PeakWorkspaceBytes != WorkspaceBytes)
                throw new InvalidOperationException("Unexpected YOLOv8 workspace size.");
            return new() { Steps = _steps.ToArray() };
        }

        private Map Allocate(int size, int channels)
        {
            var storage = new Storage(size, channels, _steps.Count);
            _buffers.Add(storage);
            return new(storage, 0, channels);
        }

        private void Add(Step step)
        {
            step.Source.Storage.Last = step.Target.Storage.Last = _steps.Count;
            if (step.Extra is { } other) other.Storage.Last = _steps.Count;
            _steps.Add(step);
        }

        private Map Conv(string name, Map input, int channels, int kernel = 1, int stride = 1,
            Map? target = null, Map? residual = null, bool activate = true)
        {
            token.ThrowIfCancellationRequested();
            target ??= Allocate(input.Size / stride, channels);
            if (kernel == 3) input.Storage.NeedsBorder = true;
            string key = activate ? $"model.{name}.conv" : $"model.{name}";
            var convolution = new YoloV8Convolution(input, target, kernel, stride, activate, winograd, allowAvx512,
                MemoryMarshal.Cast<byte, float>(weights[key + ".weight"].Span),
                MemoryMarshal.Cast<byte, float>(weights[key + ".bias"].Span));
            Add(new(name, Operation.Conv, input, target, residual, convolution));
            return target;
        }

        private Map C2f(string name, Map input, int channels, int repeat, bool residual)
        {
            int half = channels / 2;
            Map joined = Allocate(input.Size, (repeat + 2) * half);
            Conv(name + ".cv1", input, channels, target: joined.Slice(0, channels));
            Map x = joined.Slice(half, half);
            for (int i = 0; i < repeat; i++)
            {
                Map branch = Conv($"{name}.m.{i}.cv1", x, half, 3);
                x = Conv($"{name}.m.{i}.cv2", branch, half, 3, target: joined.Slice((i + 2) * half, half),
                    residual: residual ? x : null);
            }
            return Conv(name + ".cv2", joined, channels);
        }

        private Map Join(string name, Map first, Map skip)
        {
            var output = Allocate(skip.Size, first.Channels + skip.Channels);
            Add(new(name, Operation.Join, first, output, skip));
            return output;
        }

        private void Head(Map input, int scale, int anchor)
        {
            Map Branch(int branch, int channels)
            {
                string name = $"22.cv{branch}.{scale}";
                Map hidden = Conv(name + ".0", input, channels, 3);
                hidden = Conv(name + ".1", hidden, channels, 3);
                return Conv(name + ".2", hidden, channels, activate: false);
            }
            Map boxes = Branch(2, 64);
            Map classes = Branch(3, 80);
            Add(new($"22.decode{scale}", Operation.Decode, boxes, classes, Anchor: anchor));
        }
    }
}
