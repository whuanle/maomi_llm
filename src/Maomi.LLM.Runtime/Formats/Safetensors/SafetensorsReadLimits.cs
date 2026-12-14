namespace Maomi.LLM.Runtime.Formats.Safetensors;

/// <summary>Allocation and structural policy for native single-file safetensors.</summary>
public sealed record SafetensorsReadLimits
{
    public int MaxHeaderBytes { get; init; } = 512 * 1024;
    public int MaxTensorCount { get; init; } = 16384;
    public int MaxMetadataCount { get; init; } = 16384;
    public int MaxStringBytes { get; init; } = 65536;
    public int MaxRank { get; init; } = 32;
    public int MaxConfigBytes { get; init; } = 65536;

    internal long ReservationBytes => checked((long)MaxHeaderBytes * 32 + (long)MaxTensorCount * 1024 + (long)MaxConfigBytes * 16 + 163840);
    internal void Validate()
    {
        if (MaxHeaderBytes < 1 || MaxHeaderBytes > Array.MaxLength || MaxTensorCount < 0 || MaxMetadataCount < 0 ||
            MaxStringBytes < 1 || MaxRank is < 1 or > 64 || MaxConfigBytes < 1 || MaxConfigBytes > Array.MaxLength)
            throw new ArgumentOutOfRangeException(nameof(SafetensorsReadLimits));
        _ = ReservationBytes;
    }
}
