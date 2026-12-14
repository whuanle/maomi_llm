using System.Runtime.InteropServices;

namespace Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

/// <summary>Borrowed, transient Core scratch. Mixer/MLP lifetimes share the two 6144-wide matrices.</summary>
internal readonly ref struct IndexTranslateBuffers(Span<byte> arena)
{
    internal const int Rows = 513, CacheRows = 671;
    // Three additional rows hold the observed convolution's right-padding tail in diagnostics.
    private const int StorageRows = Rows + 3;
    private const int Matrix = StorageRows * 2048, Wide = StorageRows * 6144;
    private const int WideStart = 3 * Matrix, SmallStart = WideStart + 2 * Wide;
    // Full attention uses only 3072 floats per row of WideB. Its upper half
    // can gather the two cache slices. Linear layers never use these slices.
    private const int CacheStart = WideStart + Wide + StorageRows * 3072, Cached = CacheRows * 512;
    private const int TileStart = SmallStart + 2 * StorageRows * 16, TileSize = 64 * 6144;
    // Four disjoint head groups fit inside the expired projection tile.
    internal const int HeadScratch = 8 * 64 * 128 + 2 * 64 * 64 + 3 * 64;
    private const int ChunkSize = 4 * HeadScratch;
    private const int SavedStart = TileStart + TileSize;
    internal const int Bytes = (SavedStart + IndexTranslateProfile.VocabularySize + CacheRows) * 4;
    private readonly Span<float> _data = MemoryMarshal.Cast<byte, float>(arena);
    internal Span<float> Hidden(int rows) => _data[..(rows * 2048)];
    internal Span<float> Norm(int rows) => _data.Slice(Matrix, rows * 2048);
    internal Span<float> Projected(int rows) => _data.Slice(2 * Matrix, rows * 2048);
    internal Span<float> WideA(int rows) => _data.Slice(WideStart, rows * 6144);
    internal Span<float> WideB(int rows) => _data.Slice(WideStart + Wide, rows * 6144);
    // The gate expires before output projection. The mixed result is
    // written after splitting Q/gate or updating the convolution history.
    internal Span<float> Z(int rows) => Projected(rows);
    internal Span<float> Attended(int rows) => _data.Slice(WideStart, rows * 2048);
    internal Span<float> A(int rows) => _data.Slice(SmallStart, rows * 16);
    internal Span<float> B(int rows) => _data.Slice(SmallStart + StorageRows * 16, rows * 16);
    internal Span<float> CachedKeys(int rows) => _data.Slice(CacheStart, rows * 512);
    internal Span<float> CachedValues(int rows) => _data.Slice(CacheStart + Cached, rows * 512);
    internal Span<float> Tile => _data.Slice(TileStart, TileSize);
    // Chunk runs between projections after the convolution weights expire.
    internal Span<float> Chunk => Tile[..ChunkSize];
    internal Span<float> Logits => _data.Slice(WideStart, IndexTranslateProfile.VocabularySize);
    internal Span<float> BatchLogits(int count) => _data.Slice(WideStart, count * IndexTranslateProfile.VocabularySize);
    internal Span<float> SavedLogits => _data.Slice(SavedStart, IndexTranslateProfile.VocabularySize);
    internal Span<float> Scores => _data.Slice(SavedStart + IndexTranslateProfile.VocabularySize, CacheRows);
}

/// <summary>Exclusive operation state, acquired only inside the first admitted CPU fragment.</summary>
internal sealed class IndexTranslateLinearState : IDisposable
{
    internal const int RecurrentFloats = 18 * 16 * 128 * 128, ConvFloats = 18 * 6144 * 4;
    internal const int RawBytes = (RecurrentFloats + ConvFloats) * 4;
    private readonly IndexTranslateStatePool? _pool;
    private IndexTranslateStateArrays? _arrays;
    private readonly int _retention;
    internal IndexTranslateLinearState(IndexTranslateStatePool? pool = null, int retention = 1)
    {
        _pool = pool;
        _retention = retention;
        _arrays = pool?.Take() ?? new IndexTranslateStateArrays();
    }
    private IndexTranslateStateArrays Arrays => _arrays ?? throw new ObjectDisposedException(nameof(IndexTranslateLinearState));
    internal Span<float> Recurrent(int index) => Arrays.Recurrent.AsSpan(index * 16 * 128 * 128, 16 * 128 * 128);
    internal Span<float> Conv(int index) => Arrays.Conv.AsSpan(index * 6144 * 4, 6144 * 4);
    public void Dispose() => Dispose(null);
    internal void Dispose(IIndexTranslateTrace? trace)
    {
        var arrays = Interlocked.Exchange(ref _arrays, null);
        if (arrays is null) return;
        arrays.Recurrent.AsSpan().Clear();
        arrays.Conv.AsSpan().Clear();
        trace?.LinearStateCleared(arrays.Recurrent, arrays.Conv);
        _pool?.Return(arrays, _retention);
    }
}

internal sealed class IndexTranslateStateArrays
{
    internal readonly float[] Recurrent = new float[IndexTranslateLinearState.RecurrentFloats];
    internal readonly float[] Conv = new float[IndexTranslateLinearState.ConvFloats];
}

// Idle pairs are covered by the model. Active pairs are covered by each operation's
// allowance. Never hold the lock during allocation, computation or clearing.
internal sealed class IndexTranslateStatePool : IDisposable
{
    internal const ulong Allowance = 20UL * 1024 * 1024;
    internal const int Capacity = 4;
    private readonly Lock _gate = new();
    private readonly Stack<IndexTranslateStateArrays> _idle = new(Capacity);
    private bool _closed;

    internal IndexTranslateStateArrays? Take()
    {
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_closed, this);
            return _idle.TryPop(out var arrays) ? arrays : null;
        }
    }

    internal void Return(IndexTranslateStateArrays arrays, int retention)
    {
        lock (_gate)
            if (!_closed && _idle.Count < retention && _idle.Count < Capacity) _idle.Push(arrays);
    }

    public void Dispose()
    {
        lock (_gate) { _closed = true; _idle.Clear(); }
    }
}
