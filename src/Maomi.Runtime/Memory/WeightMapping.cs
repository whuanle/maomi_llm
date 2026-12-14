using System.Buffers;
using System.IO.MemoryMappedFiles;

namespace Maomi.Runtime.Memory;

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

    internal unsafe void WithBytes<TArg>(long offset, int count, ReadOnlySpanAction<byte, TArg> action, TArg argument) where TArg : allows ref struct
    {
        ArgumentNullException.ThrowIfNull(action);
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
            action(new ReadOnlySpan<byte>(pointer + (nint)adjustment, count), argument);
        }
        finally { if (pointer != null) _view.SafeMemoryMappedViewHandle.ReleasePointer(); }
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        try { _view.Dispose(); }
        finally { try { _file.Dispose(); } finally { _stream.Dispose(); } }
    }
}

