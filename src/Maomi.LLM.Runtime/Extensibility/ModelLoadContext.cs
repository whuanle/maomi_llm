using System.Buffers;
using Maomi.LLM.Runtime.Execution;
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
    private readonly ModelSourceFiles? _sourceFiles;
    private readonly CpuScheduler? _scheduler;

    internal CpuScheduler? CpuScheduler
    {
        get { _scope.Check(); return _scheduler; }
    }

    /// <summary>Reads a bounded companion after resident admission and rechecks the bytes before parsing.</summary>
    public byte[] ReadCompanion(ModelCompanion companion, CancellationToken cancellationToken = default)
    {
        _scope.Check();
        if (_sourceFiles is null) throw new EngineException(EngineError.UnsupportedProfile, "Companion files are unavailable for this source.", companion.Name);
        byte[] bytes = _sourceFiles.Read(companion.Name, companion.Bytes, cancellationToken);
        if (!companion.Matches(bytes))
            throw new EngineException(EngineError.InvalidModelSchema, "Unexpected companion content.", companion.Name);
        cancellationToken.ThrowIfCancellationRequested();
        return bytes;
    }

    internal ModelLoadContext(WeightMapping mapping, GgufDocument document, ValidatedModelProfile profile,
        AdapterScope scope, string? directory = null, CpuScheduler? scheduler = null)
    {
        _mapping = mapping;
        _document = document;
        _profile = profile;
        _scope = scope;
        _scheduler = scheduler;
        _sourceFiles = directory is null ? null : new(directory, checked((long)profile.ConstantBytes));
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

    /// <summary>Hints that later reads of this tensor will touch sparse, changing subsets of rows.
    /// The first such hint may enable a periodically recycled read-only view for this model.</summary>
    public void PreferSparseTensorReads(int slot)
    {
        _scope.Check();
        long start = TensorOffset(slot, 0, 0);
        ulong bytes = _profile.Tensors[slot].ByteLength!.Value;
        if (bytes <= int.MaxValue) _mapping.PreferSparseReads(start, (int)bytes);
    }

    /// <summary>Reads a checked tensor interval for one-time packing. When available, a temporary
    /// read-only view is unmapped after the callback so the source pages can leave the working set.
    /// The callback must not retain its span. Later reads still use the original model file.</summary>
    public void WithTransientTensorBytes<TArg>(int slot, long offset, int count, ReadOnlySpanAction<byte, TArg> action, TArg argument)
#if NET9_0_OR_GREATER
        where TArg : allows ref struct
#endif
    {
        _scope.Check();
        ArgumentNullException.ThrowIfNull(action);
        _mapping.WithTransientBytes(TensorOffset(slot, offset, count), count, action, argument);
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
