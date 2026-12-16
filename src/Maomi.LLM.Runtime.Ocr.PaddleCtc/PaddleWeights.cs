using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;

namespace Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

// One-shot binder for the exact, verified source inventory. Every source is consumed
// once and every FP32 graph slot must be assigned exactly once before execution.
internal sealed class PaddleWeights
{
    private readonly Dictionary<string, float[]> _source = new(StringComparer.Ordinal);
    private readonly Dictionary<string, FixedValue> _targets;
    private readonly Queue<FixedNode> _convolutions;
    private readonly FixedGraph _graph;
    private readonly float[][] _slots;
    private readonly CancellationToken _ct;
    internal bool IsGguf { get; }

    internal PaddleWeights(FixedGraph graph, IReadOnlyList<GgufTensorInfo> tensors, ModelLoadContext context, CancellationToken ct)
    {
        _ct = ct;
        _graph = graph;
        _targets = graph.Values.Where(v => v.TensorSlot >= 0).ToDictionary(v => v.Name);
        _slots = new float[_targets.Count][];
        _convolutions = new(graph.Nodes.Where(n => n.Op == FixedOp.Conv));
        IsGguf = tensors[0].SourceDtype is null;
        for (int i = 0; i < tensors.Count; i++)
        {
            ct.ThrowIfCancellationRequested();
            var tensor = tensors[i];
            var values = new float[checked((int)tensor.ElementCount)];
            context.WithTensorBytes(i, 0, checked((int)tensor.ByteLength!.Value), static (bytes, dst) =>
            {
                if (bytes.Length == dst.Length * sizeof(float)) MemoryMarshal.Cast<byte, float>(bytes).CopyTo(dst);
                else
                {
                    var half = MemoryMarshal.Cast<byte, Half>(bytes);
                    for (int j = 0; j < dst.Length; j++) dst[j] = (float)half[j];
                }
            }, values);
            _source.Add(tensor.Name, values);
        }
    }

    internal float[] Take(string name)
    {
        _ct.ThrowIfCancellationRequested();
        if (!_source.Remove(name, out var data)) throw new InvalidDataException("Missing source tensor " + name);
        return data;
    }

    internal bool Has(string name) => _source.ContainsKey(name);

    internal void Set(string name, float[] data)
    {
        if (!_targets.Remove(name, out var target) || data.Length != target.Elements)
            throw new InvalidDataException("Invalid graph tensor " + name);
        _slots[target.TensorSlot] = data;
    }

    internal void Conv(float[] weight, float[]? bias = null)
    {
        var inputs = _convolutions.Dequeue().Inputs;
        Set(_graph.Values[inputs[1]].Name, weight);
        if (inputs.Length == 3) Set(_graph.Values[inputs[2]].Name, bias ?? throw new InvalidDataException("Missing convolution bias."));
        else if (bias is not null) throw new InvalidDataException("Unexpected convolution bias.");
    }

    internal (float[] Scale, float[] Bias) Normalize(string prefix)
    {
        var scale = Take(prefix + ".weight");
        var bias = Take(prefix + ".bias");
        var mean = Take(prefix + ".running_mean");
        var variance = Take(prefix + ".running_var");
        for (int c = 0; c < scale.Length; c++)
        {
            scale[c] /= MathF.Sqrt(variance[c] + 1e-5f);
            bias[c] -= mean[c] * scale[c];
        }
        return (scale, bias);
    }

    internal (float[] Weight, float[] Bias) Fold(string prefix)
    {
        var weight = Take(prefix + ".convolution.weight");
        var (scale, bias) = Normalize(prefix + ".normalization");
        int width = weight.Length / scale.Length;
        for (int c = 0; c < scale.Length; c++)
            for (int i = c * width; i < (c + 1) * width; i++) weight[i] *= scale[c];
        return (weight, bias);
    }

    internal void Linear(int index, string prefix)
    {
        var weight = Take(prefix + ".weight");
        var bias = Take(prefix + ".bias");
        int inputs = weight.Length / bias.Length;
        var transposed = new float[weight.Length];
        for (int output = 0; output < bias.Length; output++)
        {
            if ((output & 255) == 0) _ct.ThrowIfCancellationRequested();
            for (int i = 0; i < inputs; i++) transposed[i * bias.Length + output] = weight[output * inputs + i];
        }
        Set($"linear_{index}.w_0", transposed);
        Set($"linear_{index}.b_0", bias);
    }

    internal float[][] Finish()
    {
        if (_source.Count + _targets.Count + _convolutions.Count != 0)
            throw new InvalidDataException($"Incomplete recognition binding {_source.Keys.FirstOrDefault()} {_targets.Keys.FirstOrDefault()}");
        return _slots;
    }
}
