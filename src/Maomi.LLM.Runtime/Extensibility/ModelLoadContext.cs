using System.Buffers;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Formats.Gguf;

namespace Maomi.LLM.Runtime.Extensibility;

/// <summary>Only schema-validated tensor slots are available while the builder callback is active.</summary>
public readonly ref struct ModelLoadContext
{
    private readonly WeightMapping _mapping;
    private readonly GgufDocument _document;
    private readonly ValidatedModelProfile _profile;
    private readonly AdapterScope _scope;
    internal ModelLoadContext(WeightMapping mapping, GgufDocument document, ValidatedModelProfile profile, AdapterScope scope)
    {
        _mapping = mapping;
        _document = document;
        _profile = profile;
        _scope = scope;
    }
    /// <summary>Synchronously borrows a checked interval within a validated schema slot. The callback must not retain its span.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The slot or relative interval is outside the immutable profile binding.</exception>
    /// <exception cref="EngineException">Disposed after the builder callback has ended.</exception>
    public void WithTensorBytes<TArg>(int slot, long offset, int count, ReadOnlySpanAction<byte, TArg> action, TArg argument)
#if NET9_0_OR_GREATER
        where TArg : allows ref struct
#endif
    {
        _scope.Check();
        ArgumentNullException.ThrowIfNull(action);
        _mapping.WithBytes(TensorOffset(slot, offset, count), count, action, argument);
    }

#if NET8_0
    internal WeightMapping.ReadScope BorrowTensor(int slot, long offset, int count)
    {
        _scope.Check();
        return _mapping.Borrow(TensorOffset(slot, offset, count), count);
    }
#endif

    private long TensorOffset(int slot, long offset, int count)
    {
        if ((uint)slot >= (uint)_profile.Tensors.Count) throw new ArgumentOutOfRangeException(nameof(slot));
        ArgumentOutOfRangeException.ThrowIfNegative(offset);
        ArgumentOutOfRangeException.ThrowIfNegative(count);
        var tensor = _profile.Tensors[slot];
        long length = checked((long)tensor.ByteLength!.Value);
        if (offset > length || count > length - offset) throw new ArgumentOutOfRangeException(nameof(count));
        return checked((long)checked(_document.DataOffset + tensor.RelativeOffset) + offset);
    }
}
