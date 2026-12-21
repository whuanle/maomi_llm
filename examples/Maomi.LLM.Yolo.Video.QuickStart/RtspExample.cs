using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Models.Vision.Yolo;

namespace Maomi.LLM.Yolo.Video.QuickStart;

internal static class RtspExample
{
    public static async Task<int> RunAsync(string[] values)
    {
        Dictionary<string, string> arguments = QuickStartSupport.ParseArguments(
            values,
            "--model",
            "--uri");
        string modelPath = QuickStartSupport.ModelDirectory(arguments);
        if (!Uri.TryCreate(arguments["--uri"], UriKind.Absolute, out Uri? uri) ||
            !uri.Scheme.Equals("rtsp", StringComparison.OrdinalIgnoreCase))
        {
            throw new ArgumentException("--uri must be an absolute rtsp:// URI.");
        }

        using var cancellation = QuickStartSupport.CreateConsoleCancellationSource();
        using YoloModel model = YoloRuntime.Load(modelPath);
        long frameCount = 0;
        await foreach (YoloVideoEvent item in model.DetectRtspAsync(
                           uri,
                           cancellationToken: cancellation.Token)
                           .WithCancellation(cancellation.Token))
        {
            if (item.Kind == YoloVideoEventKind.Frame)
                frameCount++;
            FileExample.WriteEvent(item);
        }

        QuickStartSupport.WriteJson(new QuickStartCompleteOutput("complete", frameCount));
        return 0;
    }
}
