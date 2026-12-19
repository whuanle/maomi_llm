using System.Diagnostics;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Onnx;

namespace Maomi.LLM.Runtime.Models.Vision.Yolo;

internal static class YoloOnnxGraphTests
{
    internal static void RunFixtures()
    {
        string directory = Path.Combine(AppContext.BaseDirectory, "fixtures");
        RunSplitSoftmax(Path.Combine(directory, "yolo_split_two.onnx"), 2);
        RunSplitSoftmax(Path.Combine(directory, "yolo_split_three.onnx"), 3);
        RunShapeSlice(Path.Combine(directory, "yolo_shape_slice.onnx"));
        RunOptionalResizeRoi(Path.Combine(directory, "yolo_resize_optional_roi.onnx"));
        Console.WriteLine("PASS YOLO ONNX graph compatibility fixtures.");
    }

    internal static void Probe(string path, bool benchmark)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        var loader = new ModelLoader(new EngineOptions
        {
            MaxControlledBytes = benchmark ? 2L << 30 : 1L << 30,
            MaxSessions = 1,
            MaxCpuConcurrency = benchmark ? Math.Max(1, Math.Min(4, Environment.ProcessorCount)) : 1,
        });
        var timer = Stopwatch.StartNew();
        using var model = loader.LoadOnnx(path);
        double loadMilliseconds = timer.Elapsed.TotalMilliseconds;
        using var session = model.CreateSession();
        float[] input = new float[model.Input.Elements];
        float[] output = new float[model.Output.Elements];
        session.Run(input, output);
        Check(output.All(float.IsFinite), "Synthetic YOLO graph output must be finite.");

        if (benchmark)
        {
            double[] samples = new double[5];
            for (int index = 0; index < samples.Length; index++)
            {
                timer.Restart();
                session.Run(input, output);
                samples[index] = timer.Elapsed.TotalMilliseconds;
            }
            Array.Sort(samples);
            double mean = samples.Average();
            double p95 = samples[(int)Math.Ceiling(samples.Length * .95) - 1];
            Console.WriteLine(FormattableString.Invariant(
                $"mean={mean:F3}ms p95={p95:F3}ms"));
        }

        Console.WriteLine(FormattableString.Invariant(
            $"opset={model.Opset} nodes={model.Graph.Steps.Count} workspace={model.WorkspaceBytes} input={string.Join('x', model.Input.Shape)} output={string.Join('x', model.Output.Shape)} loadMs={loadMilliseconds:F3} reserved={loader.Budget.ReservedBytes}"));
        Console.WriteLine("PASS YOLO ONNX graph.");
    }

    private static void RunSplitSoftmax(string path, int channels)
    {
        var loader = new ModelLoader();
        float[] input = [];
        float[] output = [];
        using (var model = loader.LoadOnnx(path))
        using (var session = model.CreateSession())
        {
            input = Enumerable.Range(1, model.Input.Elements).Select(value => (float)value).ToArray();
            output = new float[model.Output.Elements];
            session.Run(input, output);
        }

        float[] expected = new float[output.Length];
        for (int position = 0; position < 4; position++)
        {
            float maximum = float.NegativeInfinity;
            for (int channel = 0; channel < channels; channel++)
            {
                float value = input[channel * 4 + position];
                if (channels == 2) value += input[(channel + 2) * 4 + position];
                expected[channel * 4 + position] = value;
                maximum = MathF.Max(maximum, value);
            }

            float sum = 0;
            for (int channel = 0; channel < channels; channel++)
                sum += expected[channel * 4 + position] = MathF.Exp(expected[channel * 4 + position] - maximum);
            for (int channel = 0; channel < channels; channel++) expected[channel * 4 + position] /= sum;
        }

        Check(output.Zip(expected).All(pair => MathF.Abs(pair.First - pair.Second) <= 2e-6f),
            $"{channels}-way Split and axis Softmax values.");
        Check(loader.Budget.ReservedBytes == 0, "Split fixture releases the model budget.");
    }

    private static void RunShapeSlice(string path)
    {
        var loader = new ModelLoader();
        using (var model = loader.LoadOnnx(path))
        using (var session = model.CreateSession())
        {
            float[] input = Enumerable.Range(1, model.Input.Elements).Select(value => (float)value).ToArray();
            float[] output = new float[model.Output.Elements];
            session.Run(input, output);
            Check(output.SequenceEqual(input.AsSpan(0, 8).ToArray()),
                "Shape/Gather integer expression and Slice values.");
        }
        Check(loader.Budget.ReservedBytes == 0, "Shape fixture releases the model budget.");
    }

    private static void RunOptionalResizeRoi(string path)
    {
        var loader = new ModelLoader();
        using (var model = loader.LoadOnnx(path))
        using (var session = model.CreateSession())
        {
            float[] output = new float[model.Output.Elements];
            session.Run([1, 2, 3, 4], output);
            Check(output.SequenceEqual(new float[]
            {
                1, 1, 2, 2,
                1, 1, 2, 2,
                3, 3, 4, 4,
                3, 3, 4, 4,
            }), "Omitted Resize ROI and nearest upsampling values.");
        }
        Check(loader.Budget.ReservedBytes == 0, "Resize fixture releases the model budget.");
    }

    private static void Check(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException($"Test assertion failed: {message}");
    }
}
