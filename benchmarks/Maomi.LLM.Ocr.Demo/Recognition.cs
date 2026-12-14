using System.Diagnostics;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.Oxr;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV3;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV5;

internal sealed record Prediction(string Text, int Tokens, double? FirstLogitsMs = null, string? Termination = null,
    OxrStages? Stages = null);
internal sealed record OxrStages(double ToPatchesMs, double VisionMs, double VisualHeadMs,
    double VisualEmbeddingMs, double PrefillMs);

internal static class Recognition
{
    public static Func<Picture, Task<Prediction>> Open(string family, LoadedModel model, InferenceRuntime runtime)
    {
        if (family == "oxr")
        {
            var observer = new FirstLogits();
            var session = runtime.CreateOxrSession(model, observer: observer);
            return async picture =>
            {
                observer.Start();
                var request = OxrRequest.CopyFrom(picture.View, OxrTask.WholePage);
                var done = await session.Submit(request).Completion;
                if (done.Status != InferenceTaskStatus.Completed || done.Output is not { } result)
                    throw new InvalidOperationException($"{done.Status} {done.Error}");
                session.ResetSession();
                return new(result.Content, result.GeneratedTokenIds.Count, observer.Elapsed, result.Termination.ToString(), observer.Stages);
            };
        }
        if (family == "v4")
        {
            var session = runtime.CreatePpOcrV4RecSession(model);
            return picture => Read(session, PpOcrV4ImageSnapshot.CopyFrom(picture.View));
        }
        var paddle = family switch
        {
            "v3-en" or "v3-zh" => runtime.CreatePpOcrV3RecSession(model),
            "v5" => runtime.CreatePpOcrV5RecSession(model),
            _ => throw new ArgumentException(family)
        };
        return picture => Read(paddle, PaddleCtcImageSnapshot.CopyFrom(picture.View));
    }

    private static async Task<Prediction> Read<TInput>(InferenceSession<TInput, OcrRecResult> session, TInput input)
    {
        var done = await session.Submit(input).Completion;
        if (done.Status != InferenceTaskStatus.Completed || done.Output is not { } result)
            throw new InvalidOperationException($"{done.Status} {done.Error}");
        return new(result.Text, result.CharacterIds.Count);
    }

    private sealed class FirstLogits : OxrObserver
    {
        private long _start, _patches, _vision, _head, _embedded;
        internal OxrStages? Stages { get; private set; }
        public override void Patches(ReadOnlySpan<float> values, int gridHeight, int gridWidth)
            => _patches = Stopwatch.GetTimestamp();
        public override void VisionHidden(int layer, ReadOnlySpan<float> values)
            => _vision = Stopwatch.GetTimestamp();
        public override void VisualProbabilities(ReadOnlySpan<float> values)
            => _head = Stopwatch.GetTimestamp();
        public override void MultimodalEmbeddings(ReadOnlySpan<float> values)
            => _embedded = Stopwatch.GetTimestamp();
        internal double? Elapsed { get; private set; }
        internal void Start()
        {
            Elapsed = null;
            Stages = null;
            _start = Stopwatch.GetTimestamp();
        }
        public override void Logits(int generatedStep, ReadOnlySpan<float> values)
        {
            if (generatedStep != 0) return;
            long now = Stopwatch.GetTimestamp();
            static double Ms(long start, long end) => Stopwatch.GetElapsedTime(start, end).TotalMilliseconds;
            Elapsed = Ms(_start, now);
            Stages = new(Ms(_start, _patches), Ms(_patches, _vision), Ms(_vision, _head),
                Ms(_head, _embedded), Ms(_embedded, now));
        }
    }
}
