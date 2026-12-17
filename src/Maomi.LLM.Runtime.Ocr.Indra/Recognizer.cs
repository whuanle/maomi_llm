using System.Text;
using System.Text.Json;
using static Maomi.LLM.Runtime.Models.Ocr.Indra.Weights;

namespace Maomi.LLM.Runtime.Models.Ocr.Indra;

internal sealed class Recognizer
{
    private readonly record struct Block(float[] Kernel, float[] Bias, Linear Expand, Linear Reduce, Linear Gate, Linear Project);
    private readonly Block[] _blocks = new Block[10];
    private readonly Linear _stem, _head;
    private readonly float[] _scale, _offset;
    private readonly string[] _tokens;
    private readonly Context? _context;

    internal Recognizer(string directory, JsonElement metadata, bool cjk, CancellationToken ct)
    {
        var w = new Weights(directory, cjk ? "rec_cjk.onnx" : "rec.onnx", ct);
        using var vocab = JsonDocument.Parse(metadata.GetProperty(cjk ? "vocab_cjk" : "vocab").GetString()!);
        _tokens = vocab.RootElement.GetProperty("chars").EnumerateArray().Select(c => c.GetString()!).ToArray();
        _head = w.Pack("rec.head", ct);
        if (_tokens.Length + 1 != _head.Matrix.Columns || vocab.RootElement.GetProperty("blank").GetInt32() != 0)
            throw new InvalidDataException("Mismatched Indra CTC vocabulary.");
        _stem = w.Pack("rec.stem", ct);
        if (!cjk) _context = new Context(w, ct);
        _scale = w["rec.stem_bn.weight"];
        _offset = w["rec.stem_bn.bias"];
        for (int i = 0; i < 128; i++)
        {
            _scale[i] /= MathF.Sqrt(w["rec.stem_bn.running_var"][i] + 1e-5f);
            _offset[i] -= _scale[i] * w["rec.stem_bn.running_mean"][i];
        }
        for (int i = 0; i < _blocks.Length; i++)
        {
            int id = (cjk ? 389 : 492) + 3 * i;
            string prefix = $"rec.blocks.{i}.";
            _blocks[i] = new(w[ConvName(id)], w[ConvName(id + 1)], w.Pack(prefix + "expand", ct),
                w.Pack(prefix + "se.fc1", ct), w.Pack(prefix + "se.fc2", ct), w.Pack(prefix + "project", ct));
        }
    }

    // The base model pools 24 rows of context using four independent attention heads.
    private sealed class Context(Weights weights, CancellationToken ct)
    {
        private readonly Linear _projection = weights.Pack("rec.context.proj", ct);

        internal void Add(Workspace work, Map crop, Span<float> stem)
        {
            var x = weights.Conv(work, crop, 486, stride: 4);
            int width = x.Width;
            var dw = work.Map(32, 24, width);
            Cpu.Conv2D(x.Data, [1,32,24,width], weights["rec.context.dw.weight"], [32,1,3,3], [],
                dw.Data, [1,32,24,width], [1,1], [1,1,1,1], [1,1], 32, work.Token);
            var features = weights.Conv(work, dw, 489);
            var scores = work.Map(4, 24, width);
            Cpu.Conv2D(features.Data, [1,64,24,width], weights["rec.context.score.weight"], [4,64,1,1],
                weights["rec.context.score.bias"], scores.Data, [1,4,24,width], [1,1], [0,0,0,0], [1,1], 1, work.Token);
            var prior = weights["rec.context.row_prior"];
            int steps = stem.Length / 128;
            var pooled = work.Rent(steps * 64);
            for (int t = 0; t < steps; t++)
            for (int head = 0; head < 4; head++)
            {
                var logits = scores.Plane(head);
                float max = float.NegativeInfinity;
                for (int y = 0; y < 24; y++)
                    max = Math.Max(max, logits[y * width + t] += prior[head * 24 + y]);
                float total = 0;
                for (int y = 0; y < 24; y++)
                {
                    int p = y * width + t;
                    logits[p] = MathF.Exp(logits[p] - max);
                    total += logits[p];
                }
                for (int c = head * 16; c < (head + 1) * 16; c++)
                {
                    var plane = features.Plane(c);
                    float sum = 0;
                    for (int p = t; p < plane.Length; p += width) sum += plane[p] * logits[p];
                    pooled[t * 64 + c] = sum / total;
                }
            }
            var projected = work.Rent(stem.Length);
            _projection.Run(pooled, projected, work.Token);
            for (int i = 0; i < stem.Length; i++) stem[i] += projected[i];
        }
    }

    internal OcrRecResult Run(Workspace work, Map crop, int validWidth)
    {
        // The graph masks every residual block. Dropping masked timesteps makes their
        // contributions to the depthwise convolution and the channel means exactly zero.
        int steps = (validWidth + 3) / 4;
        var patches = work.Rent(steps * 128);
        int startRow = (crop.Height - 32) / 2;
        for (int t = 0; t < steps; t++)
        for (int y = 0; y < 32; y++)
            crop.Data.Slice((startRow + y) * crop.Width + t * 4, 4).CopyTo(patches.Slice(t * 128 + y * 4));
        var state = work.Rent(steps * 128);
        _stem.Run(patches, state, work.Token);
        _context?.Add(work, crop, state);
        for (int i = 0; i < state.Length; i++)
            state[i] = state[i] * _scale[i % 128] + _offset[i % 128];
        Swish(state);

        Span<float> mean = stackalloc float[256], hidden = stackalloc float[64], gate = stackalloc float[256];
        var expanded = work.Rent(steps * 256);
        foreach (var block in _blocks)
        {
            work.Token.ThrowIfCancellationRequested();
            for (int t = 0; t < steps; t++)
            for (int c = 0; c < 128; c++)
            {
                float sum = block.Bias[c];
                for (int j = Math.Max(0, t-4); j <= Math.Min(steps-1, t+4); j++)
                    sum += state[j * 128 + c] * block.Kernel[c * 9 + j - t + 4];
                patches[t * 128 + c] = sum;
            }
            block.Expand.Run(patches, expanded, work.Token);
            Swish(expanded);
            mean.Clear();
            for (int i = 0; i < expanded.Length; i++) mean[i % 256] += expanded[i];
            for (int i = 0; i < mean.Length; i++) mean[i] /= steps;
            block.Reduce.Run(mean, hidden, work.Token);
            foreach (ref float v in hidden) v = Math.Max(0, v);
            block.Gate.Run(hidden, gate, work.Token);
            foreach (ref float v in gate) v = 1 / (1 + MathF.Exp(-v));
            for (int i = 0; i < expanded.Length; i++) expanded[i] *= gate[i % 256];
            block.Project.Run(expanded, patches, work.Token);
            for (int i = 0; i < state.Length; i++) state[i] += patches[i];
        }

        Span<int> ids = stackalloc int[steps];
        Span<float> probabilities = stackalloc float[steps];
        _head.Matrix.Top1(Cpu, state, _head.Bias, work.Rent(_head.Matrix.PreferredScratchElements(Cpu)),
            ids, probabilities, work.Token, skipZeroClassScore: true);
        return Decode(ids, probabilities, _tokens, _context is null);
    }

    internal static OcrRecResult Decode(Span<int> ids, Span<float> probabilities, string[] tokens, bool cjk)
    {
        int count = 0, previous = 0;
        double sum = 0;
        var text = new StringBuilder();
        bool command = false;
        for (int i = 0; i < ids.Length; i++)
        {
            int id = ids[i];
            if (id != 0 && id != previous)
            {
                string token = tokens[id - 1];
                if (command && char.IsLetter(token[0])) text.Append(' ');
                text.Append(token);
                command = token.Length > 2 && token[0] == '\\' && token.Skip(1).All(char.IsLetter);
                ids[count] = id;
                probabilities[count++] = probabilities[i];
                sum += probabilities[i];
            }
            previous = id;
        }
        float confidence = count > 0 ? (float)(sum / count) : 0;
        if (confidence < .5f) return OcrRecResult.Create("", confidence, [], []);
        string value = text.ToString();
        return OcrRecResult.Create(cjk ? value.Normalize() : value, confidence, ids[..count], probabilities[..count]);
    }
}
