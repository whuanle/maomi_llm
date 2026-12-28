using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Memory;

namespace Maomi.LLM.Runtime.State;

/// <summary>Session-owned, budgeted KV blocks. All mutation and copying is serialized by this owner's gate.</summary>
public sealed class KvCache : IDisposable
{
    internal readonly object Gate;
    internal readonly MemoryBudget Budget;
    private readonly MemoryReservation _metadata;
    private Block? _first, _last;
    private int _capacity;
    private int _committed;
    private long _revision;
    private bool _closing;
    private KvCacheTransaction? _writer;

    public KvCache(MemoryBudget budget, KvCacheLayout layout)
    {
        ArgumentNullException.ThrowIfNull(budget); ArgumentNullException.ThrowIfNull(layout);
        Budget = budget; Layout = layout;
        _metadata = budget.Reserve(256);
        try { Gate = new object(); }
        catch { _metadata.Dispose(); throw; }
    }

    public KvCacheLayout Layout { get; }
    public long Revision { get { lock (Gate) return _revision; } }
    public int CommittedTokenCount { get { lock (Gate) return _committed; } }
    /// <summary>Payload and conservative object/array metadata allowances, including the active writer.</summary>
    public long ControlledBytes
    {
        get
        {
            lock (Gate)
            {
                long bytes = _metadata.Bytes + (_writer?.Allowance.Bytes ?? 0);
                for (Block? block = _first; block is not null; block = block.Next) bytes = checked(bytes + block.Allowance.Bytes);
                return bytes;
            }
        }
    }

    public KvCacheTransaction BeginTransaction(long expectedRevision)
    {
        lock (Gate)
        {
            ThrowIfClosing();
            if (expectedRevision != _revision) throw new InvalidOperationException($"Stale KV cache revision: expected {expectedRevision}, current {_revision}.");
            if (_writer is not null) throw new InvalidOperationException("A KV cache transaction is already active.");
            MemoryReservation allowance = Budget.Reserve(checked(384L + Layout.Layers * 8L));
            try { return _writer = new KvCacheTransaction(this, _committed, allowance); }
            catch { allowance.Dispose(); throw; }
        }
    }

    public void ReadTokenIds(int offset, Span<int> destination)
    {
        lock (Gate) { ThrowIfClosing(); ValidateRange(offset, destination.Length, _committed); CopyIds(offset, destination); }
    }

    public void Reset() => Reset(0);

    internal void Reset(int retainedBlocks)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(retainedBlocks);
        lock (Gate)
        {
            ThrowIfClosing();
            if (_writer is not null) throw new InvalidOperationException("Cannot reset a KV cache with an active transaction.");
            long revision = checked(_revision + 1);
            // Only reuse blocks already charged to this cache. A reset never
            // grows capacity and never makes previous tokens valid again.
            Trim((int)Math.Min(_capacity, (long)retainedBlocks * Layout.BlockTokens));
            for (var block = _first; block != null; block = block.Next)
            {
                Array.Clear(block.Ids);
                block.ClearFrom(0);
            }
            _committed = 0; _revision = revision;
        }
    }

    public void Dispose()
    {
        lock (Gate)
        {
            _closing = true;
            if (_writer is null) Release();
        }
    }

    internal void CheckWriter(KvCacheTransaction transaction)
    {
        if (!ReferenceEquals(_writer, transaction)) throw new ObjectDisposedException(nameof(KvCacheTransaction));
        ThrowIfClosing();
    }
    private void ThrowIfClosing() { ObjectDisposedException.ThrowIf(_closing, this); }

    internal void EnsureCapacity(int tokens)
    {
        ValidateRange(0, tokens, Layout.MaxTokens);
        if (tokens <= _capacity) return;
        Block? first = null, last = null;
        int capacity = _capacity;
        try
        {
            while (capacity < tokens)
            {
                int count = Math.Min(Layout.BlockTokens, Layout.MaxTokens - capacity);
                int arrayBytes = checked((int)(Layout.BytesPerLayerToken * count));
                long bytes = checked(Layout.BytesPerToken * count + count * 4L + 512L + Layout.Layers * 160L);
                MemoryReservation allowance = Budget.Reserve(bytes);
                Block block;
                try { block = new Block(Layout.Layers, capacity, count, arrayBytes, allowance); }
                catch { allowance.Dispose(); throw; }
                if (last is null) first = block; else last.Next = block;
                last = block; capacity += count;
            }
        }
        catch
        {
            ReleaseChain(first); throw;
        }
        if (_last is null) _first = first; else _last.Next = first;
        _last = last; _capacity = capacity;
    }

    internal static void ValidateRange(int offset, int count, int limit)
    {
        if (offset < 0 || count < 0 || offset > limit || count > limit - offset)
            throw new ArgumentOutOfRangeException(nameof(offset), "KV token range is outside the available range.");
    }

    private Block Find(int token)
    {
        if (_last is not null && token >= _last.Start && token < _last.Start + _last.Count) return _last;
        Block? block = _first;
        while (block is not null && token >= block.Start + block.Count) block = block.Next;
        return block ?? throw new InvalidOperationException("KV capacity has not been allocated.");
    }

    internal void WriteBytes(bool keys, int layer, int tokenOffset, ReadOnlySpan<byte> source)
    {
        if (source.IsEmpty) return;
        Block block = Find(tokenOffset); int stride = checked((int)Layout.BytesPerLayerToken);
        while (!source.IsEmpty)
        {
            int local = tokenOffset - block.Start;
            int count = (int)Math.Min(source.Length, (long)(block.Count - local) * stride);
            source[..count].CopyTo(block.Layer(keys, layer).Slice(local * stride, count));
            GC.KeepAlive(block);
            source = source[count..]; tokenOffset += count / stride;
            if (!source.IsEmpty) block = block.Next!;
        }
    }

    internal void ReadBytes(bool keys, int layer, int tokenOffset, Span<byte> destination)
    {
        if (destination.IsEmpty) return;
        Block block = Find(tokenOffset); int stride = checked((int)Layout.BytesPerLayerToken);
        while (!destination.IsEmpty)
        {
            int local = tokenOffset - block.Start;
            int count = (int)Math.Min(destination.Length, (long)(block.Count - local) * stride);
            block.Layer(keys, layer).Slice(local * stride, count).CopyTo(destination[..count]);
            GC.KeepAlive(block);
            destination = destination[count..]; tokenOffset += count / stride;
            if (!destination.IsEmpty) block = block.Next!;
        }
    }

    internal void WriteIds(int offset, ReadOnlySpan<int> source)
    {
        if (source.IsEmpty) return;
        Block block = Find(offset);
        while (!source.IsEmpty)
        {
            int local = offset - block.Start, count = Math.Min(source.Length, block.Count - local);
            source[..count].CopyTo(block.Ids.AsSpan(local, count)); source = source[count..]; offset += count;
            if (!source.IsEmpty) block = block.Next!;
        }
    }

    internal void CopyIds(int offset, Span<int> destination)
    {
        if (destination.IsEmpty) return;
        Block block = Find(offset);
        while (!destination.IsEmpty)
        {
            int local = offset - block.Start, count = Math.Min(destination.Length, block.Count - local);
            block.Ids.AsSpan(local, count).CopyTo(destination[..count]); destination = destination[count..]; offset += count;
            if (!destination.IsEmpty) block = block.Next!;
        }
    }

    internal void Finish(KvCacheTransaction transaction, bool commit)
    {
        if (!ReferenceEquals(_writer, transaction)) return;
        bool rejected = commit && _closing;
        // Check overflow before modifying committed state. A failed commit leaves the writer available for disposal.
        long revision = commit && !rejected ? checked(_revision + 1) : _revision;
        if (commit && !rejected) { _committed = transaction.ValidCount; _revision = revision; }
        Trim(_committed);
        _writer = null; transaction.End();
        if (_closing) Release();
        if (rejected) throw new ObjectDisposedException(nameof(KvCache));
    }

    private void Trim(int tokens)
    {
        Block? block = _first, previous = null;
        while (block is not null && block.Start < tokens) { previous = block; block = block.Next; }
        if (previous is null) _first = null; else previous.Next = null;
        _last = previous; _capacity = previous is null ? 0 : previous.Start + previous.Count;
        ReleaseChain(block);
        if (previous is not null && tokens < _capacity)
        {
            int local = tokens - previous.Start;
            previous.Ids.AsSpan(local).Clear();
            int byteOffset = checked((int)(local * Layout.BytesPerLayerToken));
            previous.ClearFrom(byteOffset);
        }
    }
    private static void ReleaseChain(Block? block)
    {
        while (block is not null)
        {
            block.Dispose();
            Block? next = block.Next;
            block.Next = null;
            block = next;
        }
    }
    private void Release() { Trim(0); _metadata.Dispose(); }

    private sealed class Block : IDisposable
    {
        private readonly int _layers, _layerBytes;
        private readonly NativeBlock? _storage;
        private readonly byte[][]? _keys, _values;
        internal readonly int Start, Count;
        internal readonly MemoryReservation Allowance;
        internal readonly int[] Ids;
        internal Block? Next;

        internal Block(int layers, int start, int count, int arrayBytes, MemoryReservation allowance)
        {
            Allowance = allowance;
            Start = start;
            Count = count;
            Ids = new int[count];
            _layers = layers;
            _layerBytes = arrayBytes;
            // Large short-lived blocks otherwise leave many arrays behind after each reset.
            // Keep segmented storage for layouts requiring very large contiguous allocations.
            long bytes = 2L * layers * arrayBytes;
            if (bytes is >= 256 * 1024 and <= 16 * 1024 * 1024)
            {
                _storage = new NativeBlock((int)bytes);
                return;
            }
            _keys = new byte[layers][];
            _values = new byte[layers][];
            for (int layer = 0; layer < layers; layer++)
            {
                _keys[layer] = new byte[arrayBytes];
                _values[layer] = new byte[arrayBytes];
            }
        }

        // Callers hold Gate throughout the copy and keep this block alive until the last access.
        internal Span<byte> Layer(bool keys, int layer)
        {
            if (_storage is null) return (keys ? _keys! : _values!)[layer];
            int index = keys ? layer : layer + _layers;
            return _storage.Bytes.Slice(index * _layerBytes, _layerBytes);
        }

        internal void ClearFrom(int offset)
        {
            for (int layer = 0; layer < _layers; layer++)
            {
                Layer(true, layer)[offset..].Clear();
                Layer(false, layer)[offset..].Clear();
            }
            GC.KeepAlive(this);
        }

        public void Dispose()
        {
            _storage?.Dispose();
            Allowance.Dispose();
        }
    }

    private sealed unsafe class NativeBlock : SafeHandle
    {
        private readonly int _length;

        internal NativeBlock(int length) : base(IntPtr.Zero, ownsHandle: true)
        {
            _length = length;
            SetHandle((nint)NativeMemory.AllocZeroed((nuint)length));
        }

        public override bool IsInvalid => handle == IntPtr.Zero;
        internal Span<byte> Bytes => new((void*)handle, _length);

        protected override bool ReleaseHandle()
        {
            Bytes.Clear();
            NativeMemory.Free((void*)handle);
            return true;
        }
    }
}
