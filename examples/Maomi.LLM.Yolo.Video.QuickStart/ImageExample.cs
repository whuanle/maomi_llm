using Maomi.LLM.Runtime.Models.Vision.Yolo;

namespace Maomi.LLM.Yolo.Video.QuickStart;

internal static class ImageExample
{
    public static int Run(string[] values)
    {
        Dictionary<string, string> arguments = QuickStartSupport.ParseArguments(
            values,
            "--model",
            "--image");
        string modelPath = QuickStartSupport.ModelDirectory(arguments);
        string imagePath = QuickStartSupport.FullPath(arguments, "--image");

        using YoloModel model = YoloRuntime.Load(modelPath);
        using YoloSession session = model.CreateSession();
        IReadOnlyList<YoloBox> boxes = session.Detect(imagePath);
        QuickStartSupport.WriteJson(new QuickStartImageOutput("image", imagePath, boxes));
        return 0;
    }
}
