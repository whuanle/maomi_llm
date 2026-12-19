using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV3;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV5;

internal sealed record Prediction(string Text, int Tokens);

internal static class Recognition
{
    public static Func<Picture, Task<Prediction>> Open(string family, LoadedModel model, InferenceRuntime runtime)
    {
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
}
