using Maomi.LLM.Runtime.Formats.Gguf;

namespace Maomi.LLM.Runtime.Extensibility;

/// <summary>Schema-order bindings and accounting frozen once by the constructor.</summary>
public abstract class ValidatedModelProfile
{
    /// <summary>Copies bindings in schema order and freezes both ledgers. Duplicate bindings support shared weights.</summary>
    protected ValidatedModelProfile(IEnumerable<GgufTensorInfo> tensors, ulong constantBytes, ulong sessionWorkspaceBytes)
    {
        ArgumentNullException.ThrowIfNull(tensors);
        Tensors = Array.AsReadOnly(tensors.ToArray());
        ConstantBytes = constantBytes;
        SessionWorkspaceBytes = sessionWorkspaceBytes;
    }
    public IReadOnlyList<GgufTensorInfo> Tensors { get; }
    /// <summary>Optional adapter-supplied identity for native source containers.</summary>
    public virtual string? ProfileName => null;
    public ulong ConstantBytes { get; }
    public ulong SessionWorkspaceBytes { get; }
    internal void Verify(GgufDocument document, int maximumBindings)
    {
        if (!document.HasCompleteTensorRanges || Tensors.Count > maximumBindings) throw new EngineException(EngineError.InvalidModelSchema, "Incomplete or excessive profile bindings.", "maomi.profile");
        // Temporary identity index lives under the existing parser reservation. Small profiles
        // avoid an extra collection; large directories must not scan N tensors for each binding.
        HashSet<GgufTensorInfo>? identities = document.Tensors.Count > 32
            ? new(document.Tensors, ReferenceEqualityComparer.Instance) : null;
        foreach (var tensor in Tensors)
            if (tensor is null || !(identities?.Contains(tensor) ?? ContainsReference(document.Tensors, tensor)) || tensor.ByteLength is null)
                throw new EngineException(EngineError.InvalidModelSchema, "Profile binding does not belong to this document.", "maomi.profile");
        try
        {
            _ = checked((long)ConstantBytes);
            _ = checked((long)SessionWorkspaceBytes);
        }
        catch (OverflowException error)
        {
            throw new EngineException(EngineError.BudgetExceeded,
                "Profile accounting exceeds the supported byte range.", "maomi.profile", innerException: error);
        }
    }

    internal static bool ContainsReference(IReadOnlyList<GgufTensorInfo> tensors, GgufTensorInfo tensor)
    {
        for (int i = 0; i < tensors.Count; i++)
            if (ReferenceEquals(tensors[i], tensor)) return true;
        return false;
    }
}
