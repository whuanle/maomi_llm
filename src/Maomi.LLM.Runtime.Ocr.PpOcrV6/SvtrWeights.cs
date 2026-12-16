using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Maomi.LLM.Runtime.Formats.Gguf;
using Maomi.LLM.Runtime.Formats.Safetensors;
using Maomi.LLM.Runtime.Onnx;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;

// The embedded graph contains geometry, operators and small numeric literals only.
// Resolve one tensor at a time from the verified file without producing a converted model.
internal sealed class SvtrWeights(FileStream file, GgufDocument document, CancellationToken ct)
{
    private readonly Dictionary<string, GgufTensorInfo> _remaining = document.Tensors.ToDictionary(t => t.Name);
    private readonly Dictionary<string, byte[]> _bias = new();
    private readonly bool _safe = document.FileFormat == ModelFileFormat.Safetensors;

    internal static OnnxModel Load(ModelLoader loader, string path, V6Profile profile, CancellationToken ct)
    {
        if (profile.Format == "onnx") return loader.LoadOnnx(path, [1, 3, 48, 320], ct);
        if (!BitConverter.IsLittleEndian) throw new PlatformNotSupportedException();
        using var file = File.OpenRead(path);
        loader.VerifyModelIntegrity(file, ct);
        using var transient = loader.Budget.Reserve(96L << 20);
        if (profile.Config != null)
        {
            using var config = File.OpenRead(Path.Combine(Path.GetDirectoryName(file.Name)!, "config.json"));
            if (config.Length > 4096 || !Convert.ToHexString(SHA256.HashData(config)).Equals(profile.Config, StringComparison.OrdinalIgnoreCase))
                throw new EngineException(EngineError.InvalidModelSchema, "Unexpected PP-OCRv6 config.json.");
        }
        var doc = profile.Config == null ? GgufReader.Read(file, cancellationToken: ct)
            : SafetensorsReader.Read(file, cancellationToken: ct);
        if (!doc.HasCompleteTensorRanges || doc.Tensors.Any(t => t.Type is not (0 or 1)))
            throw new InvalidDataException("Unexpected recognition tensor layout.");
        var binder = new SvtrWeights(file, doc, ct);
        using var graph = V6Profile.Resource(profile.Size + ".graph");
        var bytes = new byte[graph.Length];
        graph.ReadExactly(bytes);
        long decoded = doc.Tensors.Sum(t => checked((long)t.ElementCount * sizeof(float)));
        var resident = loader.Budget.Reserve(decoded + (8 << 20));
        var model = OnnxLoaderExtensions.CompileImage(loader, bytes, [1, 3, 48, 320], resident,
            transient.Bytes, binder.Bind, ct);
        if (binder._remaining.Count == 0 && binder._bias.Count == 0) return model;
        model.Dispose();
        throw new InvalidDataException("Unused PP-OCRv6 parameters.");
    }

    private byte[] Read(string name)
    {
        ct.ThrowIfCancellationRequested();
        if (!_remaining.Remove(name, out var t)) throw new InvalidDataException("Missing tensor " + name);
        file.Position = checked((long)(document.DataOffset + t.RelativeOffset));
        var bytes = new byte[checked((int)t.ElementCount * sizeof(float))];
        int length = checked((int)t.ByteLength!.Value);
        file.ReadExactly(bytes.AsSpan(0, length));
        if (t.Type == 1)
        {
            // Widen in reverse so the source and destination can share one allocation.
            var src = MemoryMarshal.Cast<byte, Half>(bytes.AsSpan(0, length));
            var dst = MemoryMarshal.Cast<byte, float>(bytes.AsSpan());
            for (int i = src.Length - 1; i >= 0; i--) dst[i] = (float)src[i];
        }
        return bytes;
    }

    private static string SourceName(string key) => key.Replace("rec.bb.stem.", "model.backbone.encoder.convolution.")
        .Replace("rec.bb.blk.", "model.backbone.encoder.blocks.").Replace(".b.", ".blocks.")
        .Replace("rec.head.", "head.").Replace(".conv.", ".").Replace(".dw.", ".token_conv.")
        .Replace(".cm1.", ".channel_conv1.").Replace(".cm2.", ".channel_conv2.")
        .Replace(".se1.", ".token_squeeze_excitation.convolutions.0.")
        .Replace(".se2.", ".token_squeeze_excitation.convolutions.2.");

    private ReadOnlyMemory<byte> Bind(string key, int[] shape)
    {
        var data = Prepare(key, shape);
        // Medium contains many subnormal FP32 weights after BN folding. Match the
        // deployment export locally without changing the caller's floating-point mode.
        var values = MemoryMarshal.Cast<byte, float>(data.AsSpan());
        for (int i = 0; i < values.Length; i++)
            if (float.IsSubnormal(values[i])) values[i] = 0;
        return data;
    }

    private byte[] Prepare(string key, int[] shape)
    {
        bool transpose = key.StartsWith("transpose:", StringComparison.Ordinal);
        if (transpose) key = key["transpose:".Length..];
        if (_safe) key = SourceName(key);
        if (_bias.Remove(key, out var bias)) return bias;
        if (_safe && !_remaining.ContainsKey(key) && key.EndsWith(".weight", StringComparison.Ordinal))
            return Fold(key[..^"weight".Length]);
        var data = Read(key);
        if (!transpose) return data;
        var result = new byte[data.Length];
        var src = MemoryMarshal.Cast<byte, float>(data.AsSpan());
        var dst = MemoryMarshal.Cast<byte, float>(result.AsSpan());
        for (int i = 0; i < shape[1]; i++)
        {
            if ((i & 255) == 0) ct.ThrowIfCancellationRequested();
            for (int j = 0; j < shape[0]; j++) dst[j * shape[1] + i] = src[i * shape[0] + j];
        }
        return result;
    }

    private byte[] Fold(string prefix)
    {
        string bn = prefix + "normalization.";
        var data = Read(prefix + "convolution.weight");
        var offsets = Read(bn + "bias");
        var kernel = MemoryMarshal.Cast<byte, float>(data.AsSpan());
        var bias = MemoryMarshal.Cast<byte, float>(offsets.AsSpan());
        var scale = MemoryMarshal.Cast<byte, float>(Read(bn + "weight").AsSpan());
        var mean = MemoryMarshal.Cast<byte, float>(Read(bn + "running_mean").AsSpan());
        var variance = MemoryMarshal.Cast<byte, float>(Read(bn + "running_var").AsSpan());
        int width = kernel.Length / bias.Length;
        for (int c = 0; c < bias.Length; c++)
        {
            float factor = scale[c] / MathF.Sqrt(variance[c] + 1e-5f);
            bias[c] -= factor * mean[c];
            for (int j = c * width; j < (c + 1) * width; j++) kernel[j] *= factor;
        }
        _bias.Add(prefix + "bias", offsets);
        return data;
    }
}
