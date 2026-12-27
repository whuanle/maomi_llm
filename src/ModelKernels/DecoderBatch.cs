using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models;

// Per-operation K/V can reach 48 MiB for the source plus 15 MiB for a
// decoder mirror. Release it at operation teardown, before Core returns the
// allowance, instead of leaving a stream of short-lived large arrays on the LOH.
// The operation owns cross K/V. Rows own mirror blocks and borrow cross K/V
// only under the row lock, which also excludes a peer during cancellation.
internal sealed unsafe class TranslationKvBuffer : SafeHandle
{
    private readonly int _length;

    internal TranslationKvBuffer(int length) : base(IntPtr.Zero, ownsHandle: true)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(length);
        _length = length;
        SetHandle((nint)NativeMemory.Alloc((nuint)length, sizeof(float)));
    }

    public override bool IsInvalid => handle == IntPtr.Zero;

    // Every slice is fully overwritten by the encoder or decoder before use.
    internal Span<float> Span
    {
        get
        {
            ObjectDisposedException.ThrowIf(IsClosed, this);
            return new((void*)handle, _length);
        }
    }

    protected override bool ReleaseHandle()
    {
        new Span<float>((void*)handle, _length).Clear();
        NativeMemory.Free((void*)handle);
        return true;
    }
}

// The next permit holder takes up to three ready inputs. Peers keep their own
// transactions and may resume or cancel at any point between compute slices.
internal sealed partial class DecoderBatch
{
    internal const int Capacity = 3;
    internal const int Pending = -3;
    internal const int BlockTokens = 8;
    private readonly List<Row> _waiting = new(VocabularyBatch.Capacity);

    // One embedding and the bounded K/V mirror. The extra KiB covers the
    // twenty handles and references. Object and array headers are included
    // in the program's managed state allowance.
    internal static long RequestBytes(int layers) =>
        (1L + 2L * layers * MaximumNewTokens) * HiddenSize * sizeof(float) + 1024;

    internal enum Stage { New, Queued, Computing, Ready, Retry, Closed }

    internal sealed class Row(DecoderBatch owner, TranslationKvBuffer cross, int source, int layers) : IDisposable
    {
        private readonly TranslationKvBuffer?[] _blocks = new TranslationKvBuffer[MaximumNewTokens / BlockTokens];
        private readonly Row?[] _group = new Row?[Capacity];
        private TranslationKvBuffer? _cross = cross;
        internal float[] Hidden { get; private set; } = new float[HiddenSize];
        internal int Source => source;
        internal int Position { get; private set; }
        internal int Synced { get; private set; }
        internal volatile Stage Status;

        internal void Prepare(int position)
        {
            Position = position;
            for (int i = Synced / BlockTokens; i <= position / BlockTokens; i++)
                _blocks[i] ??= new(checked(2 * layers * BlockTokens * HiddenSize));
        }

        internal void Prepare(InferenceContext context, int position, CancellationToken ct)
        {
            Prepare(position);
            // Only forced or individually computed steps are missing from the mirror.
            for (int start = Synced; start < position;)
            {
                int count = Math.Min(BlockTokens - start % BlockTokens, position - start);
                for (int layer = 0; layer < layers; layer++)
                {
                    ct.ThrowIfCancellationRequested();
                    context.Cache.ReadKeys(layer, start, MemoryMarshal.AsBytes(Self(layer, 0, start, count)));
                    context.Cache.ReadValues(layer, start, MemoryMarshal.AsBytes(Self(layer, 1, start, count)));
                }
                start += count;
            }
        }

        internal void Append(InferenceContext context, ReadOnlySpan<int> id, CancellationToken ct)
        {
            // Only the original caller may append to its Core transaction.
            for (int layer = 0; layer < layers; layer++)
            {
                ct.ThrowIfCancellationRequested();
                context.Cache.WriteKeys(layer, Position, MemoryMarshal.AsBytes(Self(layer, 0, Position, 1)));
                context.Cache.WriteValues(layer, Position, MemoryMarshal.AsBytes(Self(layer, 1, Position, 1)));
            }
            context.Cache.WriteTokenIds(Position, id);
            context.Cache.AdvanceTo(Position + 1);
        }

        internal Span<float> Self(int layer, int side, int start, int count)
        {
            int offset = (layer * 2 + side) * BlockTokens + start % BlockTokens;
            return _blocks[start / BlockTokens]!.Span.Slice(offset * HiddenSize, count * HiddenSize);
        }

        internal ReadOnlySpan<float> Cross(int layer, int side) =>
            _cross!.Span.Slice((layer * 2 + side) * source * HiddenSize, source * HiddenSize);

        private VocabularyBatch.Request? _vocabulary;
        private const int MaxDeferrals = 6;
        private int _deferrals;
        internal bool Submitted { get; private set; }

        internal bool Submit(VocabularyBatch.Request? vocabulary = null)
        {
            lock (owner._waiting)
            {
                if (owner._waiting.Count == VocabularyBatch.Capacity) return false;
                _vocabulary = vocabulary;
                _deferrals = 0;
                Submitted = false;
                Status = Stage.Queued;
                owner._waiting.Add(this);
                return true;
            }
        }

        internal ReadOnlySpan<Row?> Claim()
        {
            lock (owner._waiting)
            {
                if (Status != Stage.Queued) return default;
                // With enough concurrent requests, give other ready operations a bounded
                // chance to fill this tile. Never wait while holding a compute permit.
                if (owner._waiting.Count < Capacity && _deferrals < MaxDeferrals &&
                    _vocabulary?.Owner.HasBacklog(Capacity) == true)
                {
                    _deferrals++;
                    return default;
                }
                owner._waiting.Remove(this);
                Status = Stage.Retry;
                if (owner._waiting.Count == 0) return default;
                _group[0] = this;
                int peers = Math.Min(Capacity - 1, owner._waiting.Count);
                for (int i = 0; i < peers; i++)
                {
                    var peer = owner._waiting[i];
                    peer.Status = Stage.Computing;
                    _group[i + 1] = peer;
                }
                owner._waiting.RemoveRange(0, peers);
                return _group.AsSpan(0, peers + 1);
            }
        }

        internal void Publish(int rows, ReadOnlySpan<float> output)
        {
            for (int i = 0; i < rows; i++)
            {
                var row = _group[i]!;
                _group[i] = null;
                lock (row)
                {
                    if (row.Status == Stage.Closed) continue;
                    if (!output.IsEmpty)
                    {
                        var state = output.Slice(i * HiddenSize, HiddenSize);
                        // Submit each row early to improve batching. Another worker can
                        // claim between rows. Each peer still appends its own KV
                        // before consuming its result.
                        row.Submitted = row._vocabulary?.TrySubmit(state) == true;
                        if (!row.Submitted) state.CopyTo(row.Hidden);
                    }
                    row.Status = output.IsEmpty ? Stage.Retry : Stage.Ready;
                }
            }
        }

        internal void Commit()
        {
            Synced = Position + 1;
            Status = Stage.New;
        }

        public void Dispose()
        {
            lock (owner._waiting) owner._waiting.Remove(this);
            // A leader only reads a peer's storage under this peer's lock.
            // Release storage before the request's operation allowance is returned.
            lock (this)
            {
                Status = Stage.Closed;
                _vocabulary = null;
                Array.Clear(Hidden);
                foreach (var block in _blocks)
                    block?.Dispose();
                Array.Clear(_blocks);
                Hidden = Array.Empty<float>();
                _cross = null;
            }
        }
    }

    internal static void Gather(Row row, int layer, int side, ReadOnlySpan<float> current, Span<float> heads)
    {
        current.CopyTo(row.Self(layer, side, row.Position, 1));
        int keys = row.Position + 1;
        for (int start = 0; start < keys; start += BlockTokens)
        {
            int count = Math.Min(BlockTokens, keys - start);
            var block = row.Self(layer, side, start, count);
            for (int head = 0; head < AttentionHeads; head++)
            for (int i = 0; i < count; i++)
                block.Slice(i * HiddenSize + head * HeadWidth, HeadWidth)
                    .CopyTo(heads.Slice((head * keys + start + i) * HeadWidth, HeadWidth));
        }
    }
}
