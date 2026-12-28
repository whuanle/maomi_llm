using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Models;
using Maomi.LLM.Runtime.Models.Translation.M2M100;

static partial class Suite
{
    internal static void CheckPackedProjection()
    {
        CheckVocabularyQueue();
        CheckTokenizerPreparation();
#if NET10_0_OR_GREATER
        CheckIndexPacking();
        CheckFilteredWorkers();
#endif
        CheckDecoderQueue();
        CheckDecoderDeferral();
        var cpu = CpuKernelDispatch.Prepare();
        if (cpu.Mode != CpuKernelMode.Avx2 || !cpu.UsesFma)
        {
            Console.WriteLine("SKIP AVX2/FMA compact decoder");
            return;
        }
        using var scheduler = new CpuScheduler(2, 0);
        var projection = new CompactDecoderProjection(scheduler, 2);
        foreach (int width in new[] { 1024, 4096 })
        {
            const int rows = 1028;
            var random = new Random(20261223);
            var matrix = new float[rows * width];
            for (int i = 0; i < matrix.Length; i++)
                matrix[i] = (float)(Half)(random.NextSingle() - 0.5f);
            matrix[0] = -0f;
            matrix[1] = 0f;
            matrix[^1] = (float)Half.Epsilon;
            var raw = MemoryMarshal.Cast<float, int>(matrix);
            var packed = new ushort[matrix.Length + rows];
            Check.Equal(true, CompactDecoderProjection.TryPack(raw, packed, rows, default), "lossless compact storage");
            var input = Enumerable.Range(0, width).Select(_ => random.NextSingle() - 0.5f).ToArray();
            var expected = new float[rows];
            var guarded = Enumerable.Repeat(float.NaN, rows + 2).ToArray();
            Check.Equal(true, MappedLinear.TryFloat32(cpu, MemoryMarshal.AsBytes(matrix.AsSpan()), input, expected, 1), "mapped reference");
            scheduler.Execute(ct => projection.Project(packed, input, guarded.AsSpan(1, rows), ct));
            Check.Equal(true, MemoryMarshal.AsBytes(guarded.AsSpan(1, rows)).SequenceEqual(
                MemoryMarshal.AsBytes(expected.AsSpan())), "compact vs mapped bits");
            Check.Equal(true, float.IsNaN(guarded[0]) && float.IsNaN(guarded[^1]), "output guard words");
            Check.Throws<OperationCanceledException>(() => projection.Project(packed, input,
                guarded.AsSpan(1, rows), new(true)), "cancelled compact projection");
            int capacity = width == 1024 ? VocabularyBatch.Capacity : DecoderBatch.Capacity;
            for (int count = 1; count <= capacity; count++)
            {
                var inputs = new float[count * width];
                var outputs = new float[count * rows];
                for (int i = 0; i < inputs.Length; i++) inputs[i] = random.NextSingle() - 0.5f;
                CompactDecoderProjection.ProjectBatch(packed, inputs, outputs, count, width, default);
                for (int r = 0; r < count; r++)
                {
                    projection.Project(packed, inputs.AsSpan(r * width, width), expected, default);
                    Check.Equal(true, MemoryMarshal.AsBytes(outputs.AsSpan(r * rows, rows)).SequenceEqual(
                        MemoryMarshal.AsBytes(expected.AsSpan())), "batched projection vs single bits");
                }
            }
            Check.Throws<OperationCanceledException>(() => CompactDecoderProjection.ProjectBatch(
                packed, input, expected, 1, width, new(true)), "cancelled batch projection");
            foreach (float invalid in new[] { float.Epsilon, float.PositiveInfinity, float.NaN, float.MaxValue, MathF.BitIncrement(1f) })
            {
                matrix[^1] = invalid;
                Check.Equal(false, CompactDecoderProjection.TryPack(raw, packed, rows, default), "reject lossy weight");
            }
            Check.Equal(0, scheduler.ActiveCompute, "no borrowed permit");
        }
        Console.WriteLine("PASS compact decoder bit parity, signed zeros, tails, lossy fallback and cancellation");
    }

    private static void CheckVocabularyQueue()
    {
        const int columns = 1028;
        var batch = new VocabularyBatch(1024, columns, columns);
        using var first = batch.Open();
        using var cancelled = batch.Open();
        using var invalid = batch.Open();
        var hidden = new float[1024];
        hidden[0] = 7;
        Check.Equal(true, first.TrySubmit(hidden) && cancelled.TrySubmit(hidden) &&
            invalid.TrySubmit(hidden) && batch.TryJoin(first), "claim queued rows");
        var copy = cancelled.Hidden;
        cancelled.Dispose();
        Check.Equal(0f, copy[0], "clear cancelled hidden");
        Check.Equal(0, cancelled.Hidden.Length, "release cancelled array before batch publication");
        Check.Equal(7f, batch.Inputs[1024], "claimed copy independent of cancellation");
        for (int col = batch.ClaimColumn(); col < columns; col = batch.ClaimColumn())
        {
            int width = Math.Min(VocabularyBatch.Chunk, columns - col);
            var tile = new float[width * batch.Rows].AsSpan();
            tile.Clear();
            tile[width - 1] = col;
            if (col == 0) tile[2 * width] = float.NaN;
            batch.Reduce(col, width, tile);
        }
        batch.Leave(true);
        Check.Equal(columns - 1, first.Result, "final column is selectable");
        Check.Equal(VocabularyBatch.RetryIndividually, invalid.Result, "only retry nonfinite row");
        Check.Equal(true, first.TrySubmit(hidden) && batch.TryJoin(first), "reuse after cancellation");
        batch.Leave(false);
        Check.Equal(VocabularyBatch.RetryIndividually, first.Result, "interrupted tile cannot publish");
        Check.Equal(true, first.TrySubmit(hidden) && batch.TryJoin(first), "retry after interruption");
        batch.Reduce(1024, 4, new float[] { 10, -1, 3, 10 });
        var earlier = new float[1024];
        earlier[3] = earlier[99] = 10;
        batch.Reduce(0, 1024, earlier);
        batch.Leave(true);
        Check.Equal(3, first.Result, "ties retain earliest token regardless of completion order");
        Console.WriteLine("PASS vocabulary row ownership, cancellation, last column and failure isolation");
    }

    private static void CheckTokenizerPreparation()
    {
        using var scheduler = new CpuScheduler(2, 0);
        int calls = 0;
        var late = new M2M100Constants.TokenizerPreparation(scheduler, () => calls++);
        late.Join();
        late.Execute();
        Check.Equal(0, calls, "unstarted tokenizer revoked");
        var busy = new M2M100Constants.TokenizerPreparation(scheduler, () => calls++);
        scheduler.Execute(_ => busy.Execute());
        busy.Join();
        Check.Equal(0, calls, "nested loader keeps tokenizer on caller");

        using var started = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        var timeout = TimeSpan.FromSeconds(5);
        var failure = new IOException("Tokenizer failure");
        var active = new M2M100Constants.TokenizerPreparation(scheduler, () =>
        {
            calls++;
            started.Set();
            Check.Equal(true, release.Wait(timeout), "release tokenizer");
            throw failure;
        });
        var helper = new Thread(active.Execute) { IsBackground = true };
        helper.Start();
        Check.Equal(true, started.Wait(timeout), "tokenizer gets spare permit");
        Check.Equal(1, scheduler.ActiveCompute, "one helper");
        release.Set();
        active.Join();
        Check.Equal(true, helper.Join(timeout), "tokenizer exits");
        Check.Equal(0, scheduler.ActiveCompute, "tokenizer returns permit");
        Check.Throws<IOException>(active.ThrowIfFailed, "propagate tokenizer failure");
        active.Execute();
        Check.Equal(1, calls, "tokenizer runs once");
        Console.WriteLine("PASS tokenizer helper starvation, admission, failure and shutdown");
    }

#if NET10_0_OR_GREATER
    [UnsafeAccessor(UnsafeAccessorKind.Constructor)]
    private static extern VocabularyFilter Create(int slot, int width, int columns);
    [UnsafeAccessor(UnsafeAccessorKind.Method, Name = "Pack")]
    private static extern void Pack(VocabularyFilter filter, ReadOnlySpan<float> weights, bool center, CancellationToken ct);

    private static void CheckIndexPacking()
    {
        const int width = M2M100Profile.HiddenSize, columns = 1027;
        if (VocabularyFilter.StorageBytes(width, columns) == 0) return;
        var weights = new float[columns * width];
        var random = new Random(455);
        for (int i = 0; i < weights.Length; i++) weights[i] = random.NextSingle() - 64;
        using var scheduler = new CpuScheduler(2, 0);
        var baseline = Create(0, width, columns);
        Pack(baseline, weights, true, default);
        Check.Equal(true, Valid(baseline), "serial filter");

        var packed = Create(0, width, columns);
        packed.PackCentered(weights, scheduler, default, item =>
        {
            // Admit a helper before the caller can claim the tiny fixture's last panel.
            var helper = new Thread(item.Execute) { IsBackground = true };
            helper.Start();
            Check.Equal(true, helper.Join(TimeSpan.FromSeconds(5)), "packing helper finished");
            return true;
        });
        Check.Equal(2, scheduler.HighWaterCompute, "packing helper admitted");
        Check.Equal(true, Valid(packed) && Panel(baseline).SequenceEqual(Panel(packed)), "parallel index including tail");

        Check.Equal(true, Offsets(baseline).SequenceEqual(Offsets(packed)) &&
            Norms(baseline).SequenceEqual(Norms(packed)) && Errors(baseline).SequenceEqual(Errors(packed)) &&
            Scales(baseline).SequenceEqual(Scales(packed)), "parallel filter metadata");

        var nested = Create(0, width, columns);
        scheduler.Execute(ct => nested.PackCentered(weights, scheduler, ct, _ => throw new InvalidOperationException()));
        Check.Equal(true, Valid(nested) && Panel(baseline).SequenceEqual(Panel(nested)), "nested serial fallback");

        using var stop = new CancellationTokenSource();
        IThreadPoolWorkItem? delayed = null;
        var cancelled = Create(0, width, columns);
        Check.Throws<OperationCanceledException>(() => cancelled.PackCentered(weights, scheduler, stop.Token, item =>
        {
            delayed = item;
            stop.Cancel();
            return true;
        }), "cancel after helper queued");
        delayed!.Execute();
        Check.Equal(false, Valid(cancelled), "cancelled index unpublished");
        var failed = Create(0, width, columns);
        Check.Throws<IOException>(() => failed.PackCentered(weights, scheduler, default,
            _ => throw new IOException()), "queue exception");
        Check.Equal(false, Valid(failed), "failed index unpublished");
        weights[^1] = float.NaN;
        var invalid = Create(0, width, columns);
        invalid.PackCentered(weights, scheduler, default);
        Check.Equal(false, Valid(invalid), "invalid tail invalidates entire index");
        Check.Equal(0, scheduler.ActiveCompute, "packing permits returned");
        Console.WriteLine("PASS centered vocabulary packing, fallback, cancellation and cleanup");

        static ReadOnlySpan<sbyte> Panel(VocabularyFilter filter) =>
            Codes(filter).AsSpan(CodeStart(filter), ((columns + 31) & ~31) * width);
        [UnsafeAccessor(UnsafeAccessorKind.Field, Name = "_valid")]
        static extern ref bool Valid(VocabularyFilter filter);
        [UnsafeAccessor(UnsafeAccessorKind.Field, Name = "_codes")]
        static extern ref sbyte[] Codes(VocabularyFilter filter);
        [UnsafeAccessor(UnsafeAccessorKind.Field, Name = "_codeStart")]
        static extern ref int CodeStart(VocabularyFilter filter);
        [UnsafeAccessor(UnsafeAccessorKind.Field, Name = "_offset")]
        static extern ref int[] Offsets(VocabularyFilter filter);
        [UnsafeAccessor(UnsafeAccessorKind.Field, Name = "_norm")]
        static extern ref float[] Norms(VocabularyFilter filter);
        [UnsafeAccessor(UnsafeAccessorKind.Field, Name = "_error")]
        static extern ref float[] Errors(VocabularyFilter filter);
        [UnsafeAccessor(UnsafeAccessorKind.Field, Name = "_scale")]
        static extern ref float[] Scales(VocabularyFilter filter);
    }

    private static void CheckFilteredWorkers()
    {
        const int width = M2M100Profile.HiddenSize, columns = 3 * VocabularyBatch.Chunk + 1;
        if (VocabularyFilter.StorageBytes(width, columns) == 0) return;
        var weights = new float[width * columns];
        weights[3 * width] = 1;
        weights[(columns - 1) * width] = 2;
        var input = new float[width];
        input[0] = 1;
        var batch = new VocabularyBatch(width, columns, columns);
        var filter = Create(0, width, columns);
        Pack(filter, weights, false, default);
        Filter(batch) = filter;
        using var request = batch.Open();
        using var scheduler = new CpuScheduler(3, 0);
        using var stop = new CancellationTokenSource();
        using var cancelling = new ManualResetEventSlim();
        var timeout = TimeSpan.FromSeconds(5);
        var delayed = new Queue<IThreadPoolWorkItem>();
        bool defer = false, sawJoin = false;
        var workers = new VocabularyFilter.Workers(scheduler, 2, item =>
        {
            if (defer) delayed.Enqueue(item);
            else
            {
                bool cancel = !stop.IsCancellationRequested;
                var helper = new Thread(item.Execute) { IsBackground = true };
                helper.Start();
                Check.Equal(true, cancel ? cancelling.Wait(timeout) : helper.Join(timeout), "filtered helper started");
            }
            return true;
        });

        // Only the helper goes through this delegate. Cancel after its first
        // real chunk, then keep the spare permit until the owner closes admission.
        var drain = Drain(workers);
        Drain(workers) = () =>
        {
            Search(filter, weights, batch, VocabularyBatch.Chunk, stop.Token);
            stop.Cancel();
            cancelling.Set();
            sawJoin = SpinWait.SpinUntil(() => Volatile.Read(ref Slots(workers)) < 0, timeout);
            drain();
        };
        void Submit() => Check.Equal(true, request.TrySubmit(input) && batch.TryJoin(request), "submit filtered row");
        void Run(CancellationToken ct) =>
            Check.Equal(true, workers.TryRun(filter, weights, batch, columns, ct), "parallel filtered scan");
        scheduler.Execute(ct =>
        {
            Submit();
            Check.Throws<OperationCanceledException>(() => Run(stop.Token), "cancel inside borrowed scan");
            Check.Equal(true, sawJoin, "owner joined the in-flight helper");
            Check.Equal(2, scheduler.HighWaterCompute, "helper acquired the spare permit");
            Check.Equal(1, scheduler.ActiveCompute, "only owner remains after cancellation");
            Check.Equal(VocabularyBatch.Pending, request.Result, "partial winner stays private");
            batch.Leave(false);
            Check.Equal(VocabularyBatch.RetryIndividually, request.Result, "cancelled scan must replay");

            Drain(workers) = drain;
            for (int i = 0; i < 3; i++)
            {
                Submit();
                Run(ct);
                batch.Leave(true);
                Check.Equal(columns - 1, request.Result, "retry includes the tail winner");
                defer = true;
            }
            Check.Equal(1, delayed.Count, "at most one delayed callback across repeated scans");
        });
        Submit();
        delayed.Dequeue().Execute();
        Check.Equal(0, batch.ClaimColumn(), "expired callback cannot consume a new batch");
        batch.Leave(false);
        Check.Equal(0, scheduler.ActiveCompute, "all permits returned");
        Console.WriteLine("PASS filtered helper admission, cancellation, join, reuse and delayed callbacks");

        [UnsafeAccessor(UnsafeAccessorKind.Method, Name = "Search")]
        static extern void Search(VocabularyFilter filter, ReadOnlySpan<float> weights, VocabularyBatch batch, int count, CancellationToken ct);
        [UnsafeAccessor(UnsafeAccessorKind.Field, Name = "_filter")]
        static extern ref VocabularyFilter? Filter(VocabularyBatch batch);
        [UnsafeAccessor(UnsafeAccessorKind.Field, Name = "_drain")]
        static extern ref Action Drain(SpareCpuWork workers);
        [UnsafeAccessor(UnsafeAccessorKind.Field, Name = "_slots")]
        static extern ref int Slots(SpareCpuWork workers);
    }
#endif

    private static void CheckDecoderDeferral()
    {
        const int width = M2M100Profile.HiddenSize;
        var queue = new DecoderBatch();
        var vocabulary = new VocabularyBatch(width, 4, 4);
        using var first = vocabulary.Open();
        using var second = vocabulary.Open();
        using var third = vocabulary.Open();
        using var fourth = vocabulary.Open();
        using var leaderCross = new TranslationKvBuffer(6 * width);
        using var leader = new DecoderBatch.Row(queue, leaderCross, 1, 3);
        using var peerCross = new TranslationKvBuffer(6 * width);
        using var peer = new DecoderBatch.Row(queue, peerCross, 1, 3);
        using var lastCross = new TranslationKvBuffer(6 * width);
        using var last = new DecoderBatch.Row(queue, lastCross, 1, 3);
        Check.Equal(true, leader.Submit(first) && peer.Submit(second), "partial group under load");
        Check.Equal(true, leader.Claim().IsEmpty && leader.Status == DecoderBatch.Stage.Queued,
            "leave a partial tile queued for a later scheduler turn");
        Check.Equal(true, last.Submit(third), "fill the tile");
        Check.Equal(3, peer.Claim().Length, "full tile starts immediately on any ready peer");
        peer.Publish(3, default);

        Check.Equal(true, leader.Submit(first) && peer.Submit(second) && last.Submit(),
            "forced row fills a mixed group");
        Check.Equal(3, last.Claim().Length, "forced language row can lead");
        last.Publish(3, new float[3 * width]);
        Check.Equal(false, last.Submitted, "forced language row skips token selection");
        Check.Equal(true, leader.Submitted && peer.Submitted && vocabulary.TryJoin(first), "both ordinary rows submitted");
        Check.Equal(2, vocabulary.Rows, "forced row does not occupy a vocabulary slot");
        vocabulary.Leave(false);

        Check.Equal(true, leader.Submit(first), "retry with a single ready caller");
        for (int attempt = 0; attempt < 8 && leader.Status == DecoderBatch.Stage.Queued; attempt++)
            Check.Equal(true, leader.Claim().IsEmpty, "no peer");
        Check.Equal(true, leader.Status == DecoderBatch.Stage.Retry, "bounded fallback despite active peers");

        Check.Equal(true, leader.Submit(first) && peer.Submit(second), "resubmit after fallback");
        Check.Equal(true, leader.Claim().IsEmpty && leader.Status == DecoderBatch.Stage.Queued,
            "a new submission resets the deferral limit");
        fourth.Dispose();
        Check.Equal(2, leader.Claim().Length, "claim partial tile when demand drops");
        leader.Publish(2, default);
        Console.WriteLine("PASS bounded decoder deferral, group fill, reset and demand drop");
    }

    private static void CheckDecoderQueue()
    {
        const int width = M2M100Profile.HiddenSize;
        var queue = new DecoderBatch();
        using var firstCross = new TranslationKvBuffer(6 * width);
        using var first = new DecoderBatch.Row(queue, firstCross, 1, 3);
        using var cancelledCross = new TranslationKvBuffer(12 * width);
        using var cancelled = new DecoderBatch.Row(queue, cancelledCross, 2, 3);
        using var lastCross = new TranslationKvBuffer(18 * width);
        using var last = new DecoderBatch.Row(queue, lastCross, 3, 3);
        first.Prepare(15);
        first.Self(2, 1, 15, 1).Fill(1);
        last.Prepare(159);
        last.Self(2, 1, 159, 1).Fill(2);
        Check.Equal(true, first.Submit() && cancelled.Submit() && last.Submit(), "queued decoder inputs");
        var group = first.Claim();
        Check.Equal(3, group.Length, "three ready rows");
        Check.Equal(true, last.Claim().IsEmpty, "in-flight row cannot lead twice");
        var hidden = cancelled.Hidden;
        hidden[0] = 10;
        cancelledCross.Span[^1] = 45;
        Check.Equal(45f, cancelled.Cross(2, 1)[^1], "last cross KV element");
        cancelled.Dispose();
        Check.Equal(false, cancelledCross.IsClosed, "row borrows the operation's cross KV");
        cancelledCross.Dispose();
        Check.Throws<ObjectDisposedException>(() => _ = cancelledCross.Span.Length, "cross KV released");
        var results = new float[3 * width];
        results[0] = 12;
        results[2 * width] = 34;
        first.Publish(group.Length, results);
        Check.Equal(0f, hidden[0], "cancelled buffer cleared");
        Check.Equal(0, cancelled.Hidden.Length, "cancelled row released");
        Check.Equal(12f, first.Hidden[0], "leading row output");
        Check.Equal(34f, last.Hidden[0], "last output remains in its slot");
        Check.Equal(2f, last.Self(2, 1, 159, 1)[^1], "last possible KV element");
        first.Commit();
        first.Prepare(32);
        Check.Equal(16, first.Synced, "copy only missing tokens");
        first.Self(2, 1, 16, 1).Fill(3);
        Check.Equal(1f, first.Self(2, 1, 15, 1)[^1], "block boundary has distinct storage");
        using var peerCross = new TranslationKvBuffer(6 * width);
        using var peer = new DecoderBatch.Row(queue, peerCross, 1, 3);
        Check.Equal(true, first.Submit() && peer.Submit(), "reuse batch after cancellation");
        int count = peer.Claim().Length;
        Check.Equal(2, count, "two ready rows");
        peer.Publish(count, default);
        Check.Equal(true, first.Status == DecoderBatch.Stage.Retry && peer.Status == first.Status,
            "failed leader releases both rows for individual retry");
        Check.Equal(16, first.Synced, "failed computation did not advance the mirror");
        // The vocabulary batch may complete before a peer resumes its transaction.
        var batch = new VocabularyBatch(width, 4, 4);
        using var left = batch.Open();
        using var right = batch.Open();
        Check.Equal(true, first.Submit(left) && peer.Submit(right), "queue decoder with vocabulary");
        count = first.Claim().Length;
        first.Publish(count, results.AsSpan(0, count * width));
        Check.Equal(true, first.Submitted && peer.Submitted && batch.TryJoin(left), "submit peers together");
        Check.Equal(2, batch.Rows, "one vocabulary batch");
        Check.Equal(12f, batch.Inputs[0], "first hidden row");
        Check.Equal(0f, batch.Inputs[width], "peer hidden row");
        batch.Reduce(0, 4, new float[] { 0, 1, 0, 0, 0, 0, 2, 2 });
        batch.Leave(true);
        Check.Equal(1, left.Result, "first token");
        Check.Equal(2, right.Result, "peer token ready before append");
        Check.Equal(16, first.Synced, "only the original caller can commit KV");
        first.Commit();
        peer.Commit();
        Check.Equal(true, first.Submit(left) && peer.Submit(right), "queue another decoder group");
        count = first.Claim().Length;
        peer.Dispose();
        right.Dispose();
        first.Publish(count, results.AsSpan(0, count * width));
        Check.Equal(false, first.Submitted, "lone survivor can fall back to its own hidden state");
        Check.Equal(12f, first.Hidden[0], "fallback input after cancellation");
        Console.WriteLine("PASS decoder cancellation, isolation, retry and KV block bounds");
    }
}
