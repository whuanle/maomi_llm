using Maomi.LLM.Runtime.Onnx;

namespace Maomi.LLM.Runtime.Models.Vision.Yolo;

public static class YoloOnnxRuntime
{
    public static YoloModel Load(string directory, YoloOnnxRuntimeOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        options ??= new();
        options.Validate();
        return YoloRuntime.LoadWithFactory(directory, options.ExpectedModelSha256,
            package => new OnnxRuntimeYoloInferenceModel(package, options, cancellationToken),
            cancellationToken);
    }
}

public sealed record YoloOnnxRuntimeOptions
{
    public string? ExpectedModelSha256 { get; init; }
    public int IntraOpNumThreads { get; init; } = Math.Min(4, Environment.ProcessorCount);
    public int InterOpNumThreads { get; init; } = 1;
    public int MaxSessions { get; init; } = 4;

    internal void Validate()
    {
        if (ExpectedModelSha256 is { } digest &&
            (digest.Length != 64 || digest.Any(character => !Uri.IsHexDigit(character))))
            throw new ArgumentException("Expected SHA256 must contain 64 hex digits.", nameof(ExpectedModelSha256));
        ArgumentOutOfRangeException.ThrowIfLessThan(IntraOpNumThreads, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(InterOpNumThreads, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(MaxSessions, 1);
    }
}
