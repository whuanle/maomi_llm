using System.Text.Json.Serialization;

namespace Maomi.LLM.Cli;

[JsonSourceGenerationOptions(PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase, GenerationMode = JsonSourceGenerationMode.Serialization)]
[JsonSerializable(typeof(InspectOutput))]
[JsonSerializable(typeof(EventOutput))]
[JsonSerializable(typeof(ErrorOutput))]
[JsonSerializable(typeof(DecisionCliOutput))]
[JsonSerializable(typeof(Maomi.LLM.Runtime.Models.Jev.JevOS.JevOsOutput), TypeInfoPropertyName = "JevV4Output")]
[JsonSerializable(typeof(Maomi.LLM.Runtime.Models.Jev.JevOS.Q4.JevOsOutput), TypeInfoPropertyName = "JevV4Q4Output")]
[JsonSerializable(typeof(Maomi.LLM.Runtime.Models.Jev.JevOS.V5.JevOsOutput), TypeInfoPropertyName = "JevV5Output")]
[JsonSerializable(typeof(Maomi.LLM.Runtime.Models.Jev.JevOS.JevOsResult), TypeInfoPropertyName = "JevV4Result")]
[JsonSerializable(typeof(Maomi.LLM.Runtime.Models.Jev.JevOS.Q4.JevOsResult), TypeInfoPropertyName = "JevV4Q4Result")]
[JsonSerializable(typeof(Maomi.LLM.Runtime.Models.Jev.JevOS.V5.JevOsResult), TypeInfoPropertyName = "JevV5Result")]
[JsonSerializable(typeof(IReadOnlyList<Maomi.LLM.Runtime.Models.Jev.JevOS.JevOsResult>), TypeInfoPropertyName = "JevV4Batch")]
[JsonSerializable(typeof(IReadOnlyList<Maomi.LLM.Runtime.Models.Jev.JevOS.Q4.JevOsResult>), TypeInfoPropertyName = "JevV4Q4Batch")]
[JsonSerializable(typeof(IReadOnlyList<Maomi.LLM.Runtime.Models.Jev.JevOS.V5.JevOsResult>), TypeInfoPropertyName = "JevV5Batch")]
[JsonSerializable(typeof(Maomi.LLM.Runtime.Models.Jev.JevOS.JevOsChoiceResult), TypeInfoPropertyName = "JevV4Choice")]
[JsonSerializable(typeof(Maomi.LLM.Runtime.Models.Jev.JevOS.Q4.JevOsChoiceResult), TypeInfoPropertyName = "JevV4Q4Choice")]
[JsonSerializable(typeof(Maomi.LLM.Runtime.Models.Jev.JevOS.V5.JevOsChoiceResult), TypeInfoPropertyName = "JevV5Choice")]
[JsonSerializable(typeof(Maomi.LLM.Runtime.Models.Jev.JevOS.JevOsScoreResult), TypeInfoPropertyName = "JevV4Score")]
[JsonSerializable(typeof(Maomi.LLM.Runtime.Models.Jev.JevOS.Q4.JevOsScoreResult), TypeInfoPropertyName = "JevV4Q4Score")]
[JsonSerializable(typeof(Maomi.LLM.Runtime.Models.Jev.JevOS.V5.JevOsScoreResult), TypeInfoPropertyName = "JevV5Score")]
[JsonSerializable(typeof(Maomi.LLM.Runtime.Inference.InferenceFailure))]
internal partial class CliJsonContext : JsonSerializerContext;

internal sealed record ErrorOutput(string Code, string Message);
internal sealed record IssueOutput(string Code, string Object, ulong? Offset, string Message);
internal sealed record TensorOutput(string Name, ulong[] Dimensions, uint Type, ulong? Bytes,
    ulong RelativeOffset, string StorageLayout, string Compute, string? SourceDtype = null);
internal sealed record InspectOutput(uint? Version, string? Architecture, string? Profile, uint? SchemaVersion,
    string? Name, ulong? FileBytes, ulong? WeightBytes, ulong? KnownWeightBytes, ulong? EstimatedMetadataBytes,
    ulong? EstimatedConstantBytes, ulong? EstimatedModelBytes, ulong? EstimatedSessionWorkspaceBytes,
    long ParseReservationBytes, string Format, string ArchitectureStatus, string Compute, TensorOutput[] Tensors,
    IssueOutput[] Issues, string? FileFormat = null);
internal sealed record EventOutput(int Line, int[] Logits, int[] Scores, int[] NextState);

internal sealed class CliInputException(string code, string message, int exitCode) : Exception(message)
{
    internal string Code { get; } = code;
    internal int ExitCode { get; } = exitCode;
}

internal sealed record DecisionCliAnswer(string Id,string Kind,int BestIndex,string Label,double Confidence,double Entropy,double? ExpectedLevel,double? YesProbability,float[] Logits,double[] Probabilities);
internal sealed record DecisionCliResult(DecisionCliAnswer[] Answers,int ComputedTokens,IReadOnlyDictionary<string,IReadOnlyList<float>>? Diagnostics);
internal sealed record DecisionCliOutput(DecisionCliResult? Result,int[]? Tokens,IReadOnlyList<Maomi.LLM.Runtime.Models.Decision.DecisionTokenSequence>? Sequences,Maomi.LLM.Runtime.Models.Decision.DecisionLayout? Layout,IReadOnlyList<string>? TruncatedFields);
