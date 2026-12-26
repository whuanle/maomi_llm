using System.Text.Json.Serialization;

namespace Maomi.LLM.Embedding.Community.Tests;

internal sealed class ReferenceData
{
    public required ReferenceModel Model { get; init; }
    public required ReferenceRecord[] Records { get; init; }
    public int Layers { get; init; }
    public int Dimensions { get; init; }
    public required int[][] RetrievalRankings { get; init; }
    public double RetrievalRecallAt1 { get; init; }
    public double FixedQualityFloor { get; init; }
}
internal sealed class ReferenceModel
{
    public required string Id { get; init; }
    public required string Repo { get; init; }
    public required string Revision { get; init; }
    public required ReferenceAsset[] Files { get; init; }
}
internal sealed record ReferenceAsset(string Path, long Bytes, string Sha256);
internal sealed class ReferenceRecord
{
    public required string Key { get; init; }
    public required string Role { get; init; }
    public required string Text { get; init; }
    public required int[] Ids { get; init; }
    public bool Truncated { get; init; }
    public required float[] Vector { get; init; }
    public required HiddenSample[] Hidden { get; init; }
}
internal sealed record HiddenSample(int Layer, int[] Indices, float[] Values);
internal sealed class QualityReport
{
    public required string Model { get; init; }
    public required string RequestedMode { get; init; }
    public required string ActualMode { get; init; }
    public bool Fma { get; init; }
    public bool Packed { get; init; }
    public int Records { get; init; }
    public int Dimensions { get; init; }
    public double MaximumComponentError { get; init; }
    public double MinimumCosine { get; init; }
    public double MaximumHiddenSampleError { get; init; }
    public double RecallAt1 { get; init; }
    public long FinalReservedBytes { get; init; }
    public int FinalSessions { get; init; }
    public bool DynamicCode { get; init; }
}
[JsonSourceGenerationOptions(PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase, WriteIndented = true)]
[JsonSerializable(typeof(ReferenceData))]
[JsonSerializable(typeof(QualityReport[]))]
[JsonSerializable(typeof(TokenCase[]))]
[JsonSerializable(typeof(string))]
internal partial class ReferenceJson : JsonSerializerContext;
