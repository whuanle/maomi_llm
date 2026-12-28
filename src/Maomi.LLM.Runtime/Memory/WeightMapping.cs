using System.Buffers;
using System.IO.MemoryMappedFiles;

namespace Maomi.LLM.Runtime.Memory;

// Owns the same stream that was parsed. Only lease-scoped read-only spans leave this class.
internal sealed class WeightMapping : IDisposable
{
    private readonly FileStream _stream;
    private readonly MemoryMappedFile _file;
    private readonly MemoryMappedViewAccessor _view;
    private int _disposed;

    internal WeightMapping(FileStream stream)
    {
        _stream = stream;
        MappedFileBytes = stream.Length;
        if (MappedFileBytes <= 0 || (ulong)MappedFileBytes > (ulong)nint.MaxValue)
            throw new EngineException(EngineError.LimitExceeded, "Model mapping exceeds platform address range.", "mapping");
        MemoryMappedFile? file = null;
        try
        {
            file = MemoryMappedFile.CreateFromFile(stream, null, 0, MemoryMappedFileAccess.Read,
                HandleInheritability.None, leaveOpen: true);
            _view = file.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
            _file = file;
        }
        catch { file?.Dispose(); throw; }
    }

    internal long MappedFileBytes { get; }

    internal void WithBytes<TArg>(long offset, int count, ReadOnlySpanAction<byte, TArg> action, TArg argument)
#if NET9_0_OR_GREATER
        where TArg : allows ref struct
#endif
    {
        ArgumentNullException.ThrowIfNull(action);
        using var read = Borrow(offset, count);
        action(read.Bytes, argument);
    }

    internal unsafe void WithTransientBytes<TArg>(long offset, int count, ReadOnlySpanAction<byte, TArg> action, TArg argument)
#if NET9_0_OR_GREATER
        where TArg : allows ref struct
#endif
    {
        ArgumentNullException.ThrowIfNull(action);
        // Borrow checks the range and keeps a fallback available without faulting in any pages.
        using var fallback = Borrow(offset, count);
        using var view = TryCreateTransientView(offset, count);
        if (view is null)
        {
            action(fallback.Bytes, argument);
            return;
        }

        byte* pointer = null;
        view.SafeMemoryMappedViewHandle.AcquirePointer(ref pointer);
        try
        {
            // The mapping starts on an allocation boundary, often before the requested tensor.
            action(new ReadOnlySpan<byte>(pointer + view.PointerOffset, count), argument);
        }
        finally { view.SafeMemoryMappedViewHandle.ReleasePointer(); }
    }

    private MemoryMappedViewAccessor? TryCreateTransientView(long offset, int count)
    {
        // Zero means map to EOF. A second view can also exceed process address-space limits.
        if (count == 0 || !Environment.Is64BitProcess) return null;
        try { return _file.CreateViewAccessor(offset, count, MemoryMappedFileAccess.Read); }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or OutOfMemoryException)
        {
            return null;
        }
    }

    internal readonly ref struct ReadScope(WeightMapping owner, ReadOnlySpan<byte> bytes)
    {
        internal readonly ReadOnlySpan<byte> Bytes = bytes;
        public void Dispose() => owner._view.SafeMemoryMappedViewHandle.ReleasePointer();
    }

    internal unsafe ReadScope Borrow(long offset, int count)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(offset);
        ArgumentOutOfRangeException.ThrowIfNegative(count);
        if (offset > MappedFileBytes || count > MappedFileBytes - offset)
            throw new ArgumentOutOfRangeException(nameof(count));
        if (Volatile.Read(ref _disposed) != 0) throw new EngineException(EngineError.Disposed, "Weight mapping is disposed.", "mapping");
        byte* pointer = null;
        try
        {
            _view.SafeMemoryMappedViewHandle.AcquirePointer(ref pointer);
            long adjustment = checked(_view.PointerOffset + offset);
            if ((ulong)adjustment > (ulong)nint.MaxValue || (ulong)count > (ulong)nint.MaxValue - (ulong)adjustment)
                throw new EngineException(EngineError.LimitExceeded, "Mapped read exceeds platform pointer range.", "mapping");
            return new ReadScope(this, new ReadOnlySpan<byte>(pointer + (nint)adjustment, count));
        }
        catch { if (pointer != null) _view.SafeMemoryMappedViewHandle.ReleasePointer(); throw; }
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        try { _view.Dispose(); }
        finally { try { _file.Dispose(); } finally { _stream.Dispose(); } }
    }
}

