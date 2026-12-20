internal enum YoloBackend
{
    Managed,
    OnnxRuntime,
}

internal static class YoloBackendParser
{
    internal static YoloBackend Parse(string? value) => value switch
    {
        null or "managed" => YoloBackend.Managed,
        "onnxruntime" => YoloBackend.OnnxRuntime,
        _ => throw new ArgumentException(
            "Argument --backend must be 'managed' or 'onnxruntime'."),
    };

    internal static string GetName(YoloBackend backend) => backend switch
    {
        YoloBackend.Managed => "managed",
        YoloBackend.OnnxRuntime => "onnxruntime",
        _ => throw new ArgumentOutOfRangeException(nameof(backend)),
    };
}
