using System.Buffers;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Onnx;

namespace Maomi.LLM.Runtime.Models.Ocr.Indra;

// The graph and its initializer names are specific to datalab-to/indra-ocr v1.2.0.
// Verify the entire image before interpreting any protobuf fields.
internal sealed class Weights
{
    private readonly Dictionary<string, float[]> _values = new(StringComparer.Ordinal);
    internal static readonly CpuKernelDispatch Cpu = CpuKernelDispatch.Prepare(new() { AllowFp32Accumulation = true });

    internal static byte[] Read(string directory, string name, CancellationToken ct)
    {
        (int length, string digest) = name switch
        {
            "rec.onnx" => (5040846, "f70335cbbe4162130a414d6c360857f05b6380d4f9af5d8980685508be7bb0f7"),
            "rec_cjk.onnx" => (10174686, "e4703a817d413713089a078acbb2ba022dc20e6d688abfa1e2ff3a3bcb904f61"),
            "meta.json" => (212035, "8c28c6f0aeb81fa23b39ba4e5a89279a19755719fde5b948e0c8dacd71700115"),
            "script.onnx" => (191630, "b6ce4e926e19c243faaf37bd46880398bf2cb4ae56a29e1177a3b017c1280e36"),
            "det.onnx" => (389948, "f2bd4cba23e9c328cf7ec824634e423e191a2c6aacbbf35c62bd79dd70f62f59"),
            _ => throw new ArgumentException("Unknown Indra file.", nameof(name))
        };
        ct.ThrowIfCancellationRequested();
        using var stream = File.OpenRead(Path.Combine(directory, name));
        if (stream.Length != length) throw new InvalidDataException($"Incorrect Indra file length: {name}");
        var data = new byte[length];
        stream.ReadExactly(data);
        if (!SHA256.HashData(data).AsSpan().SequenceEqual(Convert.FromHexString(digest)))
            throw new InvalidDataException($"Incorrect Indra SHA-256: {name}");
        ct.ThrowIfCancellationRequested();
        return data;
    }

    internal Weights(string directory, string name, CancellationToken ct)
    {
        var model = new Proto(Read(directory, name, ct));
        var graph = new Proto(model.Bytes(7), 1024);
        foreach (var raw in graph.Many(5))
        {
            ct.ThrowIfCancellationRequested();
            var tensor = new Proto(raw);
            if (tensor.Int(2) != 1) throw new InvalidDataException("Expected FP32 initializer.");
            _values.Add(tensor.Text(8), MemoryMarshal.Cast<byte, float>(tensor.Bytes(9).Span).ToArray());
        }
    }

    internal float[] this[string name] => _values[name];

    internal Linear Pack(string name, CancellationToken ct)
    {
        var weights = this[name + ".weight"];
        var bias = this[name + ".bias"];
        int n = bias.Length, k = weights.Length / n;
        float[] transposed = new float[weights.Length];
        for (int i = 0; i < n; i++)
        {
            if ((i & 255) == 0) ct.ThrowIfCancellationRequested();
            for (int j = 0; j < k; j++) transposed[j * n + i] = weights[i * k + j];
        }
        var packed = PackedLinear.Pack(transposed, k, n, ct);
        _values.Remove(name + ".weight");
        return new(packed, bias);
    }

    internal readonly record struct Linear(PackedLinear Matrix, float[] Bias)
    {
        internal void Run(ReadOnlySpan<float> x, Span<float> y, CancellationToken ct)
            => Matrix.Project(Cpu, x, Bias, y, ct);
    }

    internal static string ConvName(int id) => $"onnx::Conv_{id}";

    // All spatial tensors are NCHW. The exported conv numbers identify fused BN weights.
    internal Map Conv(Workspace work, Map x, int id, int stride = 1, bool depthwise = false, bool activate = true)
    {
        var w = this[ConvName(id)];
        var bias = this[ConvName(id + 1)];
        int groups = depthwise ? x.Channels : 1;
        int k = (int)Math.Sqrt(w.Length / bias.Length / (x.Channels / groups));
        int pad = k % 2 == 0 ? 0 : k / 2;
        var y = work.Map(bias.Length, x.Height / stride, x.Width / stride);
        Cpu.Conv2D(x.Data, [1, x.Channels, x.Height, x.Width], w, [bias.Length, x.Channels / groups, k, k],
            bias, y.Data, [1, y.Channels, y.Height, y.Width], [stride, stride], [pad, pad, pad, pad],
            [1, 1], groups, work.Token);
        if (activate) Swish(y.Data);
        return y;
    }

    internal static void Swish(Span<float> data)
    {
        foreach (ref float v in data) v *= Math.Clamp(v + 3, 0, 6) * (1f / 6);
    }
}

internal readonly record struct Map(float[] Buffer, int Channels, int Height, int Width)
{
    internal Span<float> Data => Buffer.AsSpan(0, Channels * Height * Width);
    internal Span<float> Plane(int c) => Data.Slice(c * Height * Width, Height * Width);
}

// Temporaries never escape a single line or detector pass, even on cancellation.
internal sealed class Workspace(CancellationToken token) : IDisposable
{
    private readonly List<float[]> _buffers = [];
    internal CancellationToken Token => token;

    internal Map Map(int channels, int height, int width)
    {
        token.ThrowIfCancellationRequested();
        var buffer = ArrayPool<float>.Shared.Rent(checked(channels * height * width));
        _buffers.Add(buffer);
        return new(buffer, channels, height, width);
    }

    internal Span<float> Rent(int count) => Map(1, 1, count).Data;

    internal void Release(Map map)
    {
        if (!_buffers.Remove(map.Buffer)) throw new InvalidOperationException();
        ArrayPool<float>.Shared.Return(map.Buffer, clearArray: true);
    }

    public void Dispose()
    {
        foreach (var buffer in _buffers) ArrayPool<float>.Shared.Return(buffer, clearArray: true);
        _buffers.Clear();
    }
}
