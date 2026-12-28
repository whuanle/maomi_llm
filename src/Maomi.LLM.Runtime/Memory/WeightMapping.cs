using System.Buffers;
using System.IO.MemoryMappedFiles;

namespace Maomi.LLM.Runtime.Memory;

// Owns the same stream that was parsed. Only lease-scoped read-only spans leave this class.
internal sealed class WeightMapping : IDisposable
{
    private readonly FileStream _stream;
    private readonly MemoryMappedFile _file;
    private readonly MemoryMappedViewAccessor _view;
    private SparseView? _sparse;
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
        if (_sparse is { } sparse && sparse.TryAcquire(offset, count, out var view))
        {
            try { WithView(view, checked((int)(offset - sparse.Start)), count, action, argument); }
            finally { sparse.Release(); }
            return;
        }
        action(read.Bytes, argument);
    }

    internal void PreferSparseReads(long offset, int count)
    {
        using var range = Borrow(offset, count);
        if (Environment.Is64BitProcess && count > 0)
            _sparse ??= new SparseView(this, offset, count);
    }

    // A sparse consumer touches different rows on each pass. Reusing the view for
    // a bounded number of reads amortizes mapping costs while letting old pages go.
    private sealed class SparseView(WeightMapping mapping, long start, int length) : IDisposable
    {
        internal long Start => start;
        // Large vocabularies span hundreds of MiB. Keep their sparse rows
        // across more projections to amortize page faults and view creation.
        // Linux reads in more neighbouring pages, so recycle its views sooner.
        private const int LargeTensorBytes = 256 * 1024 * 1024;
        private readonly int _readsPerView = OperatingSystem.IsLinux()
            ? (length >= LargeTensorBytes ? 256 : 32)
            : (length >= LargeTensorBytes ? 4096 : 1024);
        private MemoryMappedViewAccessor? _view;
        private int _reads, _active;
        private bool _disabled;

        internal bool TryAcquire(long offset, int count, out MemoryMappedViewAccessor view)
        {
            view = null!;
            if (offset < start || offset - start > length - count) return false;
            lock (this)
            {
                if (_disabled) return false;
                _view ??= mapping.TryCreateTransientView(start, length);
                if (_view is null)
                {
                    _disabled = true;
                    return false;
                }
                view = _view;
                _reads++;
                _active++;
                return true;
            }
        }

        internal void Release()
        {
            lock (this)
            {
                if (--_active == 0 && (_disabled || _reads >= _readsPerView))
                {
                    _view!.Dispose();
                    _view = null;
                    _reads = 0;
                }
            }
        }

        public void Dispose()
        {
            lock (this)
            {
                _disabled = true;
                if (_active == 0) _view?.Dispose();
            }
        }
    }

    internal void WithTransientBytes<TArg>(long offset, int count, ReadOnlySpanAction<byte, TArg> action, TArg argument)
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

        WithView(view, 0, count, action, argument);
    }

    private static unsafe void WithView<TArg>(MemoryMappedViewAccessor view, int offset, int count,
        ReadOnlySpanAction<byte, TArg> action, TArg argument)
#if NET9_0_OR_GREATER
        where TArg : allows ref struct
#endif
    {
        byte* pointer = null;
        view.SafeMemoryMappedViewHandle.AcquirePointer(ref pointer);
        try
        {
            // The mapping starts on an allocation boundary, often before the requested tensor.
            action(new ReadOnlySpan<byte>(pointer + view.PointerOffset + offset, count), argument);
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
        try { _sparse?.Dispose(); }
        finally { DisposeFile(); }
    }

    private void DisposeFile()
    {
        try { _view.Dispose(); }
        finally { try { _file.Dispose(); } finally { _stream.Dispose(); } }
    }
}

