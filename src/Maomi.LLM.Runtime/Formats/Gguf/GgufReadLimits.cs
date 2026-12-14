namespace Maomi.LLM.Runtime.Formats.Gguf;

public sealed record GgufReadLimits
{
    public int MaxStringBytes { get; init; } = 1024 * 1024;
    // Conservative cumulative allocation accounting, covering metadata AND directory.
    public long MaxMetadataBytes { get; init; } = 16 * 1024 * 1024;
    public int MaxMetadataCount { get; init; } = 16384;
    public int MaxTensorCount { get; init; } = 16384;
    // Both a per-array bound and a whole-document cumulative array element bound.
    public int MaxArrayElements { get; init; } = 1048576;
    public int MaxArrayDepth { get; init; } = 16;
    public uint MaxAlignment { get; init; } = 4096;

    internal void Validate()
    {
        if (MaxStringBytes < 0 || MaxStringBytes > Array.MaxLength || MaxMetadataBytes < 1024 ||
            MaxMetadataCount < 0 || MaxMetadataCount > Array.MaxLength ||
            MaxTensorCount < 0 || MaxTensorCount > Array.MaxLength ||
            MaxArrayElements < 0 || MaxArrayElements > Array.MaxLength || MaxArrayDepth is < 1 or > 64 ||
            MaxAlignment < 32 || MaxAlignment % 8 != 0)
            throw new ArgumentOutOfRangeException(nameof(GgufReadLimits), "Invalid GGUF read limits.");
    }
}
