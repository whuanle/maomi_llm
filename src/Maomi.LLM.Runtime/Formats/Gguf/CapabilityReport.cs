namespace Maomi.LLM.Runtime.Formats.Gguf;

public enum FormatStatus { Valid, Invalid, Partial }
public enum SupportStatus { Supported, Unsupported, NotEvaluated }

// Metadata semantic failures may have no wire offset; never invent an offset for them.
public sealed record CapabilityIssue(EngineError Code, string ObjectName, ulong? Offset, string Message);

public sealed record TensorCapability(GgufTensorInfo Tensor, SupportStatus StorageLayout, SupportStatus Compute);

public sealed class CapabilityReport
{
    internal CapabilityReport(FormatStatus format, SupportStatus architecture, SupportStatus compute,
        IEnumerable<CapabilityIssue> issues, IEnumerable<TensorCapability> tensors)
    {
        Format = format;
        Architecture = architecture;
        Compute = compute;
        Issues = Array.AsReadOnly(issues.ToArray());
        Tensors = Array.AsReadOnly(tensors.ToArray());
    }

    public FormatStatus Format { get; }
    public SupportStatus Architecture { get; }
    public SupportStatus Compute { get; }
    public IReadOnlyList<CapabilityIssue> Issues { get; }
    public IReadOnlyList<TensorCapability> Tensors { get; }
}
