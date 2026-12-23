namespace Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

/// <summary>Trusted module declaration for one exact offline export, never selected from model-supplied code.</summary>
public sealed record PaddleCtcDefinition(string Architecture, string Profile, string PlanSha256, int PlanBytes,
    string StaticSha256, string MapSha256, string DictionarySha256, int Classes, int TensorCount, int NodeCount,
    int Opset, string InputName, string OutputName, int MaxWorkspaceBytes = 32 * 1024 * 1024)
{
    /// <summary>Permit a validated channels-last backbone when the host opts into FP32.</summary>
    public bool SupportsChannelsLast { get; init; }

    // Opt-in per pinned profile. Zero keeps the original dense input layout.
    internal int CompactMinimumChannels { get; init; }

    internal PaddleSource? Source { get; init; }

    internal void Validate()
    {
        foreach (string hash in new[] { PlanSha256, StaticSha256, MapSha256, DictionarySha256 })
            if (hash.Length != 64 || hash.Any(c => c is not (>= '0' and <= '9') and not (>= 'a' and <= 'f')))
                throw new ArgumentException("Pins require lowercase SHA256.");
        if (Classes is < 2 or > 32768 || TensorCount is < 1 or > 2048 || NodeCount is < 1 or > 2048 ||
            PlanBytes is < 1 or > 1048576 || MaxWorkspaceBytes is < 1 or > 64 * 1024 * 1024 ||
            Opset is < 11 or > 18 || string.IsNullOrWhiteSpace(Profile) || string.IsNullOrWhiteSpace(InputName) || string.IsNullOrWhiteSpace(OutputName))
            throw new ArgumentException("Definition exceeds bounded Paddle CTC capabilities.");
    }
}
