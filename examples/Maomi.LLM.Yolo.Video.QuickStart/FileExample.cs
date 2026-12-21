using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Models.Vision.Yolo;

namespace Maomi.LLM.Yolo.Video.QuickStart;

internal static class FileExample
{
    public static async Task<int> RunAsync(string[] values)
    {
        Dictionary<string, string> arguments = QuickStartSupport.ParseArguments(
            values,
            "--model",
            "--video");
        string modelPath = QuickStartSupport.ModelDirectory(arguments);
        string videoPath = QuickStartSupport.FullPath(arguments, "--video");

        using var cancellation = QuickStartSupport.CreateConsoleCancellationSource();
        using YoloModel model = YoloRuntime.Load(modelPath);
        long frameCount = 0;
        await foreach (YoloVideoEvent item in model.DetectVideoFileAsync(
                           videoPath,
                           cancellationToken: cancellation.Token)
                           .WithCancellation(cancellation.Token))
        {
            if (item.Kind == YoloVideoEventKind.Frame)
                frameCount++;
            WriteEvent(item);
        }

        QuickStartSupport.WriteJson(new QuickStartCompleteOutput("complete", frameCount));
        return 0;
    }

    internal static void WriteEvent(YoloVideoEvent item)
    {
        if (item.Frame is { } frame)
        {
            QuickStartSupport.WriteJson(new QuickStartFrameOutput(
                "frame",
                frame.Frame.SequenceNumber,
                frame.Frame.ConnectionEpoch,
                frame.Frame.PresentationTimestamp?.SecondsFromEpoch,
                frame.Boxes,
                frame.QueueDelay,
                frame.ProcessingDuration,
                frame.DetectDuration,
                frame.FramesDroppedBefore));
            return;
        }

        YoloVideoSourceTransition transition = item.Transition ??
            throw new InvalidOperationException("Video event has no frame or transition.");
        QuickStartSupport.WriteJson(new QuickStartStateOutput(
            "state",
            transition.Kind,
            transition.ConnectionEpoch,
            transition.Attempt,
            transition.Reason,
            transition.RetryDelay.TotalMilliseconds));
    }
}
