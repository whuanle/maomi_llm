using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models;

// VNNI estimates only eliminate logits whose upper bound is strictly below
// an already evaluated FP32 logit. The selected score always uses mapped FP32.
internal sealed class VocabularyFilter
{
    internal static ulong StorageBytes(int hidden, int columns)
    {
#if NET10_0_OR_GREATER
        if (AvxVnni.IsSupported && Avx2.IsSupported && Fma.IsSupported)
            return 4096UL + (ulong)((columns + 31) & ~31) * (ulong)(hidden + 20)
                + (ulong)hidden * (sizeof(float) + VocabularyBatch.Capacity);
#endif
        return 0;
    }

    internal static VocabularyFilter? Create(ModelLoadContext context, int slot, int? bias,
        int hidden, int columns, bool center, CancellationToken ct, CpuScheduler? scheduler)
    {
#if NET10_0_OR_GREATER
        if (StorageBytes(hidden, columns) != 0)
        {
            var filter = new VocabularyFilter(slot, hidden, columns);
            if (bias.HasValue)
                context.WithTensorBytes(bias.Value, 0, columns * sizeof(float), static (data, f) =>
                    MemoryMarshal.Cast<byte, float>(data).CopyTo(f._bias), filter);
            context.WithTransientTensorBytes(slot, 0, hidden * columns * sizeof(float), static (data, s) =>
            {
                var weights = MemoryMarshal.Cast<byte, float>(data);
                if (s.Center && s.Scheduler is { MaxConcurrency: > 1 })
                    s.Filter.PackCentered(weights, s.Scheduler, s.Token);
                else
                    s.Filter.Pack(weights, s.Center, s.Token);
            }, (Filter: filter, Center: center, Scheduler: scheduler, Token: ct));
            if (filter._valid)
            {
                // SMALL-100 and Marian touch a changing set of exact rows across decoding steps.
                if (center || bias.HasValue) context.PreferSparseTensorReads(slot);
                return filter;
            }
        }
#endif
        return null;
    }

    internal bool TrySearch(InferenceContext context, VocabularyBatch batch, int count, Workers? workers, CancellationToken ct)
    {
#if NET10_0_OR_GREATER
        if (!_ready) return false;
        context.WithTensorBytes(_slot, 0, _width * _columns * sizeof(float), static (data, s) =>
        {
            var weights = MemoryMarshal.Cast<byte, float>(data);
            if (s.Workers?.TryRun(s.Filter, weights, s.Batch, s.Count, s.Token) != true)
                s.Filter.Search(weights, s.Batch, s.Count, s.Token);
        }, (Filter: this, Batch: batch, Count: count, Workers: workers, Token: ct));
        return true;
#else
        return false;
#endif
    }

    // The caller owns the tensor lease and the batch participation until every
    // borrower has finished. All workers claim disjoint chunks from the same cursor.
    // One helper captures most of the latency gain from this bandwidth-bound
    // scan. Leave the other permits available to concurrent translations.
    internal sealed class Workers(CpuScheduler scheduler, int threads, Func<IThreadPoolWorkItem, bool>? queueOverride = null)
        : SpareCpuWork(scheduler, Math.Min(2, threads), queueOverride)
    {
#if NET10_0_OR_GREATER
        private VocabularyFilter? _filter;
        private VocabularyBatch? _batch;
        private nint _weights;
        private int _length, _count;
        private CancellationToken _token;

        internal unsafe bool TryRun(VocabularyFilter filter, ReadOnlySpan<float> weights, VocabularyBatch batch,
            int count, CancellationToken ct)
        {
            if (batch.Rows != 1) return false;
            int degree = Math.Min(AvailableWorkers, (count + VocabularyBatch.Chunk - 1) / VocabularyBatch.Chunk);
            if (degree <= 1) return false;
            ct.ThrowIfCancellationRequested();
            Enter();
            fixed (float* data = weights)
            {
                _filter = filter;
                _batch = batch;
                _weights = (nint)data;
                _length = weights.Length;
                _count = count;
                _token = ct;
                try { RunWorkers(degree); }
                finally
                {
                    _weights = 0;
                    _filter = null;
                    _batch = null;
                    _token = default;
                    Exit();
                }
            }
            ct.ThrowIfCancellationRequested();
            return true;
        }

        protected override unsafe void Drain() =>
            _filter!.Search(new ReadOnlySpan<float>((void*)_weights, _length), _batch!, _count, _token);
#else
        protected override void Drain() => throw new PlatformNotSupportedException();
#endif
    }

#if NET10_0_OR_GREATER
    private readonly int _slot, _width, _columns;
    private readonly sbyte[] _codes;
    private readonly int _codeStart;
    private readonly float[] _norm, _error, _scale, _bias;
    private readonly int[] _offset;
    private bool _valid;
    private readonly float[] _center;
    private readonly sbyte[] _activations;
    private readonly Estimate[] _estimates = new Estimate[VocabularyBatch.Capacity];
    private float _centerNorm;
    private bool _ready;
    private readonly float[] _lower = new float[VocabularyBatch.Capacity];

    private unsafe VocabularyFilter(int slot, int width, int columns)
    {
        _slot = slot;
        _width = width;
        _columns = columns;
        _center = new float[width];
        _activations = new sbyte[VocabularyBatch.Capacity * width];
        int padded = (columns + 31) & ~31;
        // Keep the four 32-byte loads per VNNI iteration within cache lines.
        // The existing metadata allowance covers up to 31 bytes of padding.
        _codes = GC.AllocateUninitializedArray<sbyte>(padded * width + 31, pinned: true);
        _codeStart = (int)(-(nint)Unsafe.AsPointer(ref _codes[0]) & 31);
        // The tail panel is read in full even though unselectable lanes are masked.
        if (padded != columns) _codes.AsSpan(_codeStart + (columns & ~31) * width).Clear();
        _norm = new float[padded];
        _error = new float[padded];
        _scale = new float[padded];
        _bias = new float[padded];
        _offset = new int[padded];
    }

    private readonly record struct Estimate(float Scale, float Norm, float Error, float Shift = 0, float Margin = 0);

    private readonly struct Activation;
    private readonly struct Weight;
    private readonly struct CenteredWeight;

    private static Estimate Quantize<T>(ReadOnlySpan<float> vector, Span<sbyte> codes, out int sum,
        ReadOnlySpan<float> center = default) where T : struct
    {
        sum = 0;
        // The supported hidden widths (512 and 1024) are multiples of eight.
        ref float values = ref MemoryMarshal.GetReference(vector);
        ref float offsets = ref MemoryMarshal.GetReference(center);
        var max = Vector256.Create(1e-15f).AsUInt32();
        for (nuint i = 0; i < (nuint)vector.Length; i += 8)
        {
            var value = Vector256.LoadUnsafe(ref values, i);
            if (typeof(T) == typeof(CenteredWeight)) value -= Vector256.LoadUnsafe(ref offsets, i);
            // Max on unsigned bits retains NaN and infinity for the range check.
            max = Vector256.Max(max, Vector256.Abs(value).AsUInt32());
        }
        var peak = Vector128.Max(max.GetLower(), max.GetUpper());
        peak = Vector128.Max(peak, Sse2.Shuffle(peak, 0x4e));
        peak = Vector128.Max(peak, Sse2.Shuffle(peak, 0xb1));
        if (peak.ToScalar() > BitConverter.SingleToUInt32Bits(65536f)) return default;

        float scale = peak.AsSingle().ToScalar() / 127;
        var inverseScale = Vector256.Create(1f / scale);
        Vector256<double> norm = default, error = default;
        var totals = Vector256<int>.Zero;
        for (nuint i = 0; i < (nuint)vector.Length; i += 8)
        {
            var value = Vector256.LoadUnsafe(ref values, i);
            var shift = typeof(T) == typeof(CenteredWeight) ? Vector256.LoadUnsafe(ref offsets, i) : Vector256<float>.Zero;
            // Compute the residual of the actual rounded code below, including
            // any difference from rounding a division at a half-integer.
            var rounded = Avx.RoundToNearestInteger((value - shift) * inverseScale);
            var ints = Avx.ConvertToVector256Int32WithTruncation(rounded);
            if (typeof(T) == typeof(Activation))
            {
                var shorts = Sse2.PackSignedSaturate(ints.GetLower(), ints.GetUpper());
                var bytes = Sse2.PackSignedSaturate(shorts, shorts).GetLower();
                // VNNI takes unsigned activations. Fold the signed-to-unsigned
                // shift into the pack instead of walking the row a second time.
                (bytes ^ Vector64.Create(sbyte.MinValue)).StoreUnsafe(ref MemoryMarshal.GetReference(codes), i);
            }
            else
            {
                // Each rounded code is in [-127, 127]. Gather the four low bytes
                // in each half directly into the two words consumed by VNNI.
                totals += ints;
                var packed = Avx2.Shuffle(ints.AsByte(), Vector256.Create(0x0c080400).AsByte()).AsInt32();
                var words = MemoryMarshal.Cast<sbyte, int>(codes);
                int offset = (int)i / 4 * 32;
                words[offset] = packed.GetLower().ToScalar();
                words[offset + 32] = packed.GetUpper().ToScalar();
            }

            Accumulate(value.GetLower(), shift.GetLower(), rounded.GetLower(), scale, ref norm, ref error);
            Accumulate(value.GetUpper(), shift.GetUpper(), rounded.GetUpper(), scale, ref norm, ref error);
        }
        sum = Vector256.Sum(totals);
        return new(scale, (float)Math.Sqrt(Vector256.Sum(norm)), (float)Math.Sqrt(Vector256.Sum(error)));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Accumulate(Vector128<float> value, Vector128<float> center, Vector128<float> code,
        double scale, ref Vector256<double> norm, ref Vector256<double> error)
    {
        // Subtract in double precision so the residual includes centering roundoff.
        var actual = Avx.ConvertToVector256Double(value) - Avx.ConvertToVector256Double(center);
        var delta = Fma.MultiplyAddNegated(Avx.ConvertToVector256Double(code), Vector256.Create(scale), actual);
        norm = Fma.MultiplyAdd(actual, actual, norm);
        error = Fma.MultiplyAdd(delta, delta, error);
    }

    private void Pack(ReadOnlySpan<float> weights, bool centerWeights, CancellationToken ct)
    {
        _valid = PrepareCenter(weights, centerWeights) && PackRows(weights, centerWeights, 0, _columns, ct);
    }

    internal void PackCentered(ReadOnlySpan<float> weights, CpuScheduler scheduler, CancellationToken ct,
        Func<IThreadPoolWorkItem, bool>? queueOverride = null)
    {
        ct.ThrowIfCancellationRequested();
        if (!PrepareCenter(weights, true)) return;
        _valid = new IndexPacker(scheduler, queueOverride).Run(this, weights, ct);
    }

    private bool PrepareCenter(ReadOnlySpan<float> weights, bool centerWeights)
    {
        Span<sbyte> codes = stackalloc sbyte[_width];
        // SMALL-100 shares large offsets across vocabulary rows. Centering tightens
        // the residual bounds. The same offset is added back for every token.
        for (int sample = 0; centerWeights && sample < 256; sample++)
        {
            var row = weights.Slice((int)((long)sample * _columns / 256) * _width, _width);
            for (nuint i = 0; i < (nuint)_width; i += 8)
            {
                var value = Vector256.LoadUnsafe(ref MemoryMarshal.GetReference(row), i);
                var previous = Vector256.LoadUnsafe(ref _center[0], i);
                (previous + value * (1f / 256)).StoreUnsafe(ref _center[0], i);
            }
        }
        var center = Quantize<Activation>(_center, codes, out _);
        if (center.Scale == 0) return false;
        _centerNorm = center.Norm;
        return true;
    }

    private bool PackRows(ReadOnlySpan<float> weights, bool centerWeights, int start, int end, CancellationToken ct)
    {
        for (int col = start; col < end; col++)
        {
            if ((col & 31) == 0) ct.ThrowIfCancellationRequested();
            var row = weights.Slice(col * _width, _width);
            int offset = (col & ~31) * _width + (col & 31) * 4;
            var target = _codes.AsSpan(_codeStart + offset);
            var info = centerWeights
                ? Quantize<CenteredWeight>(row, target, out int sum, _center)
                : Quantize<Weight>(row, target, out sum);
            if (info.Scale == 0 || !(MathF.Abs(_bias[col]) <= 65536)) return false;
            _norm[col] = info.Norm;
            _error[col] = info.Error;
            _scale[col] = info.Scale;
            _offset[col] = sum * 128;
        }
        return true;
    }

    // Only original SMALL-100 opts into parallel packing. Assign whole 32-row
    // panels so workers write disjoint regions of the existing index.
    private sealed class IndexPacker : SpareCpuWork
    {
        private const int RowsPerChunk = 256;
        private readonly CpuScheduler _scheduler;
        private VocabularyFilter? _filter;
        private nint _weights;
        private int _length, _next;
        private volatile bool _invalid;
        private CancellationToken _token;

        internal IndexPacker(CpuScheduler scheduler, Func<IThreadPoolWorkItem, bool>? queueOverride)
            : base(scheduler, 4, queueOverride) => _scheduler = scheduler;

        internal unsafe bool Run(VocabularyFilter filter, ReadOnlySpan<float> weights, CancellationToken ct)
        {
            fixed (float* data = weights)
            {
                _filter = filter;
                _weights = (nint)data;
                _length = weights.Length;
                _token = ct;
                try
                {
                    // A loader normally has no permit. Never queue behind inference
                    // or borrow an extra permit from a nested scheduler callback.
                    if (!_scheduler.TryExecuteSpare(() => RunWorkers(AvailableWorkers)))
                        return filter.PackRows(weights, true, 0, filter._columns, ct);
                    ct.ThrowIfCancellationRequested();
                    return !_invalid;
                }
                finally
                {
                    _weights = 0;
                    _filter = null;
                    _token = default;
                }
            }
        }

        protected override unsafe void Drain()
        {
            var filter = _filter!;
            var weights = new ReadOnlySpan<float>((void*)_weights, _length);
            while (!_invalid && !Failed)
            {
                int start = Interlocked.Add(ref _next, RowsPerChunk) - RowsPerChunk;
                if (start >= filter._columns) return;
                int end = Math.Min(start + RowsPerChunk, filter._columns);
                if (!filter.PackRows(weights, true, start, end, _token)) _invalid = true;
            }
        }
    }

    internal void Prepare(ReadOnlySpan<float> hidden)
    {
        _ready = false;
        for (int row = 0; row < hidden.Length / _width; row++)
        {
            var target = _activations.AsSpan(row * _width, _width);
            var input = hidden.Slice(row * _width, _width);
            var estimate = Quantize<Activation>(input, target, out _);
            if (estimate.Scale == 0) return;
            _estimates[row] = estimate with { Shift = Dot(input, _center), Margin = estimate.Norm * _centerNorm * 0.0001f };
        }
        Array.Fill(_lower, float.NegativeInfinity);
        _ready = true;
    }

    internal void Clear()
    {
        Array.Clear(_lower);
        Array.Clear(_activations);
        Array.Clear(_estimates);
        _ready = false;
    }

    private void Search(ReadOnlySpan<float> weights, VocabularyBatch batch, int count, CancellationToken ct)
    {
        Span<float> best = stackalloc float[batch.Rows];
        Span<float> scores = stackalloc float[batch.Rows];
        Span<int> winners = stackalloc int[batch.Rows];
        best.Fill(float.NegativeInfinity);
        var words = MemoryMarshal.Cast<sbyte, int>(_activations.AsSpan());
        Span<uint> masks = stackalloc uint[3];
        int wordCount = _width / 4;
        for (int start = batch.ClaimColumn(); start < count; start = batch.ClaimColumn())
        {
            ct.ThrowIfCancellationRequested();
            int end = Math.Min(start + VocabularyBatch.Chunk, count);
            for (int row = 0; row < batch.Rows; row++)
            {
                best[row] = MathF.Max(best[row], Volatile.Read(ref _lower[row]));
                if (float.IsNegativeInfinity(best[row]) && end - start >= 32)
                {
                    // Seed a cold worker with one exact logit instead of faulting in
                    // all 32 FP32 rows. The regular scan still evaluates the seed in
                    // token order, so an earlier tie wins even across workers.
                    Candidates<Probe>(start, words.Slice(row * wordCount, wordCount), row, best, masks);
                    int token = Take(ref masks[0], start);
                    float dot = Dot(batch.Inputs.Slice(row * _width, _width), weights.Slice(token * _width, _width));
                    best[row] = dot + _bias[token];
                    if (best[row] > Volatile.Read(ref _lower[row]))
                        Volatile.Write(ref _lower[row], best[row]);
                }
            }
            scores.Fill(float.NegativeInfinity);
            winners.Clear();
            // Reuse each 16/32 KiB tile before advancing to the next weight block.
            for (int col = start; col < end; col += 32)
            for (int first = 0; first < batch.Rows; first += 3)
            {
                int rows = Math.Min(batch.Rows - first, 3);
                var activation = words.Slice(first * wordCount, rows * wordCount);
                if (rows == 3)
                    Candidates<Triple>(col, activation, first, best, masks);
                else if (rows == 2)
                    Candidates<Pair>(col, activation, first, best, masks);
                else
                    Candidates<Single>(col, activation, first, best, masks);
                for (int i = 0; i < rows; i++)
                {
                    uint mask = masks[i];
                    if (mask == 0) continue;
                    int row = first + i;
                    var x = batch.Inputs.Slice(row * _width, _width);
                    if (end - col < 32) mask &= (1u << (end - col)) - 1;
                    while (System.Numerics.BitOperations.PopCount(mask) >= 4)
                    {
                        int t0 = Take(ref mask, col);
                        int t1 = Take(ref mask, col);
                        int t2 = Take(ref mask, col);
                        int t3 = Take(ref mask, col);
                        var values = DotFour(x, weights, t0, t1, t2, t3);
                        Update(t0, values.GetElement(0), ref best[row], ref scores[row], ref winners[row]);
                        Update(t1, values.GetElement(1), ref best[row], ref scores[row], ref winners[row]);
                        Update(t2, values.GetElement(2), ref best[row], ref scores[row], ref winners[row]);
                        Update(t3, values.GetElement(3), ref best[row], ref scores[row], ref winners[row]);
                    }
                    while (mask != 0)
                    {
                        int token = Take(ref mask, col);
                        float dot = Dot(x, weights.Slice(token * _width, _width));
                        Update(token, dot, ref best[row], ref scores[row], ref winners[row]);
                    }
                }
            }
            for (int row = 0; row < batch.Rows; row++)
            {
                batch.Record(start, row, scores[row], winners[row]);
                // A stale bound only costs more exact evaluations. Equal scores
                // must survive to allow a lower token ID in an earlier chunk.
                if (scores[row] > Volatile.Read(ref _lower[row]))
                    Volatile.Write(ref _lower[row], scores[row]);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Take(ref uint mask, int col)
    {
        int token = col + System.Numerics.BitOperations.TrailingZeroCount(mask);
        mask &= mask - 1;
        return token;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void Update(int token, float dot, ref float best, ref float score, ref int winner)
    {
        float exact = dot + _bias[token];
        if (exact >= best && exact > score)
        {
            score = best = exact;
            winner = token;
        }
    }

    // Interleave independent FMA chains without changing any one logit's reduction order.
    private static Vector128<float> DotFour(ReadOnlySpan<float> input, ReadOnlySpan<float> weights,
        int t0, int t1, int t2, int t3)
    {
        ref float w0 = ref Unsafe.AsRef(in weights[t0 * input.Length]);
        ref float w1 = ref Unsafe.AsRef(in weights[t1 * input.Length]);
        ref float w2 = ref Unsafe.AsRef(in weights[t2 * input.Length]);
        ref float w3 = ref Unsafe.AsRef(in weights[t3 * input.Length]);
        Vector256<float> a = default, b = default, c = default, d = default;
        for (nuint k = 0; k < (nuint)input.Length; k += 8)
        {
            var x = Vector256.LoadUnsafe(ref MemoryMarshal.GetReference(input), k);
            a = Fma.MultiplyAdd(x, Vector256.LoadUnsafe(ref w0, k), a);
            b = Fma.MultiplyAdd(x, Vector256.LoadUnsafe(ref w1, k), b);
            c = Fma.MultiplyAdd(x, Vector256.LoadUnsafe(ref w2, k), c);
            d = Fma.MultiplyAdd(x, Vector256.LoadUnsafe(ref w3, k), d);
        }
        var abLow = Avx.UnpackLow(a, b);
        var abHigh = Avx.UnpackHigh(a, b);
        var cdLow = Avx.UnpackLow(c, d);
        var cdHigh = Avx.UnpackHigh(c, d);
        var lane04 = Avx.Shuffle(abLow, cdLow, 0x44);
        var lane15 = Avx.Shuffle(abLow, cdLow, 0xee);
        var lane26 = Avx.Shuffle(abHigh, cdHigh, 0x44);
        var lane37 = Avx.Shuffle(abHigh, cdHigh, 0xee);
        return Vector128<float>.Zero + lane04.GetLower() + lane15.GetLower() + lane26.GetLower() + lane37.GetLower()
            + lane04.GetUpper() + lane15.GetUpper() + lane26.GetUpper() + lane37.GetUpper();
    }

    private static float Dot(ReadOnlySpan<float> input, ReadOnlySpan<float> weights)
    {
        var sum = Vector256<float>.Zero;
        for (int k = 0; k < input.Length; k += 8)
            sum = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref MemoryMarshal.GetReference(input), (nuint)k),
                Vector256.LoadUnsafe(ref MemoryMarshal.GetReference(weights), (nuint)k), sum);
        float value = 0;
        for (int i = 0; i < 8; i++) value += sum.GetElement(i);
        return value;
    }

    private readonly struct Single;
    private readonly struct Pair;
    private readonly struct Triple;
    private readonly struct Probe;

    private void Candidates<TRows>(int col, ReadOnlySpan<int> activation, int row, ReadOnlySpan<float> best,
        Span<uint> masks) where TRows : struct
    {
        bool pair = typeof(TRows) == typeof(Pair) || typeof(TRows) == typeof(Triple);
        bool triple = typeof(TRows) == typeof(Triple);
        ref sbyte weights = ref _codes[_codeStart + col * _width];
        Vector256<int> a = default, b = default, c = default, d = default;
        Vector256<int> e = default, f = default, g = default, h = default;
        Vector256<int> j = default, l = default, m = default, n = default;
        int width = _width / 4;
        // Validate each complete row once, before the inner VNNI loop.
        ref int first = ref MemoryMarshal.GetReference(activation[..width]);
        ref int second = ref MemoryMarshal.GetReference(pair ? activation.Slice(width, width) : default);
        ref int third = ref MemoryMarshal.GetReference(triple ? activation.Slice(2 * width, width) : default);
        for (int i = 0; i < width; i++)
        {
            var x = Vector256.Create(Unsafe.Add(ref first, i)).AsByte();
            var y = pair ? Vector256.Create(Unsafe.Add(ref second, i)).AsByte() : default;
            var z = triple ? Vector256.Create(Unsafe.Add(ref third, i)).AsByte() : default;
            nuint k = (nuint)i * 128;
            // Twelve sums and three broadcasts leave one AVX2 register for the current weights.
            var w0 = Vector256.LoadUnsafe(ref weights, k);
            a = AvxVnni.MultiplyWideningAndAdd(a, x, w0);
            if (pair) e = AvxVnni.MultiplyWideningAndAdd(e, y, w0);
            if (triple) j = AvxVnni.MultiplyWideningAndAdd(j, z, w0);
            var w1 = Vector256.LoadUnsafe(ref weights, k + 32);
            b = AvxVnni.MultiplyWideningAndAdd(b, x, w1);
            if (pair) f = AvxVnni.MultiplyWideningAndAdd(f, y, w1);
            if (triple) l = AvxVnni.MultiplyWideningAndAdd(l, z, w1);
            var w2 = Vector256.LoadUnsafe(ref weights, k + 64);
            c = AvxVnni.MultiplyWideningAndAdd(c, x, w2);
            if (pair) g = AvxVnni.MultiplyWideningAndAdd(g, y, w2);
            if (triple) m = AvxVnni.MultiplyWideningAndAdd(m, z, w2);
            var w3 = Vector256.LoadUnsafe(ref weights, k + 96);
            d = AvxVnni.MultiplyWideningAndAdd(d, x, w3);
            if (pair) h = AvxVnni.MultiplyWideningAndAdd(h, y, w3);
            if (triple) n = AvxVnni.MultiplyWideningAndAdd(n, z, w3);
        }
        if (typeof(TRows) == typeof(Probe))
        {
            masks[0] = ProbeMask(col, a, b, c, d, _estimates[row]);
            return;
        }
        masks[0] = Mask32(col, a, b, c, d, _estimates[row], best[row]);
        if (pair) masks[1] = Mask32(col, e, f, g, h, _estimates[row + 1], best[row + 1]);
        if (triple) masks[2] = Mask32(col, j, l, m, n, _estimates[row + 2], best[row + 2]);
    }

    private uint ProbeMask(int col, Vector256<int> a, Vector256<int> b, Vector256<int> c, Vector256<int> d,
        Estimate input)
    {
        Span<float> scores = stackalloc float[32];
        Score(col, a, input, out _).CopyTo(scores);
        Score(col + 8, b, input, out _).CopyTo(scores[8..]);
        Score(col + 16, c, input, out _).CopyTo(scores[16..]);
        Score(col + 24, d, input, out _).CopyTo(scores[24..]);
        int best = 0;
        for (int i = 1; i < scores.Length; i++)
            if (scores[i] > scores[best]) best = i;
        return 1u << best;
    }

    private uint Mask32(int col, Vector256<int> a, Vector256<int> b, Vector256<int> c, Vector256<int> d,
        Estimate input, float best) =>
        Mask(col, a, input, best) | Mask(col + 8, b, input, best) << 8 |
        Mask(col + 16, c, input, best) << 16 | Mask(col + 24, d, input, best) << 24;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private Vector256<float> Score(int col, Vector256<int> sum, Estimate input, out Vector256<float> bias)
    {
        var dot = Vector256.ConvertToSingle(sum - Vector256.LoadUnsafe(ref _offset[col]));
        var scale = Vector256.LoadUnsafe(ref _scale[col]) * input.Scale;
        bias = Vector256.LoadUnsafe(ref _bias[col]);
        return Fma.MultiplyAdd(dot, scale, bias) + Vector256.Create(input.Shift);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private uint Mask(int col, Vector256<int> sum, Estimate input, float best)
    {
        var score = Score(col, sum, input, out var bias);
        // ||dx|| ||w|| + ||x + dx|| ||dw|| bounds the dot error.
        var error = Vector256.LoadUnsafe(ref _norm[col]) * (input.Error + 0.0001f * input.Norm)
            + Vector256.LoadUnsafe(ref _error[col]) * (input.Norm + input.Error)
            + Vector256.Abs(bias) * 0.0001f;
        var upper = score + error * 1.001f + Vector256.Create(input.Margin + 1e-20f);
        return Vector256.GreaterThanOrEqual(upper, Vector256.Create(best)).ExtractMostSignificantBits();
    }
#else
    internal void Prepare(ReadOnlySpan<float> hidden) { }
    internal void Clear() { }
#endif
}
