using System.Diagnostics;
using Maomi.LLM.Runtime.Models.Vision.Video;

internal static class VideoQueueTests
{
    internal static async Task RunAsync(ManagedVideoFixture fixture)
    {
        await RunOfflineOrderAsync(fixture);
        await RunQueuedFrameCapAsync();
        await RunDecodedSizeChangeAsync(holdActive: false);
        await RunDecodedSizeChangeAsync(holdActive: true);
        await RunTransitionBackpressureAsync();
        await RunLiveDropOldestAsync(fixture);
        await RunSimultaneousCapsAsync(fixture);
        await RunReconnectOwnershipAsync(fixture);
        await RunSourceContractFailuresAsync(fixture);
        await RunSourceProtocolFailuresAsync(fixture);
        await RunSamplingAsync(fixture);
        await RunPassThroughClocksAndAgeAsync(fixture);
        Console.WriteLine("PASS YOLO video queue and sampling.");
    }

    private static async Task RunOfflineOrderAsync(ManagedVideoFixture fixture)
    {
        SyntheticVideoSource source = SyntheticVideoSource.Frames(
            1_000,
            maximumFrameBytes: SyntheticVideoSource.DefaultGeometry.PixelExtentBytes);
        await using var session = YoloVideoSession.Create(fixture.Model);
        List<YoloVideoEvent> events = await CollectAsync(session.ProcessAsync(
            source,
            new YoloVideoOptions { MaximumQueuedFrames = 3 }));

        long[] sequences = events
            .Where(item => item.Kind == YoloVideoEventKind.Frame)
            .Select(item => item.Frame!.Frame.SequenceNumber)
            .ToArray();
        Check(sequences.SequenceEqual(Enumerable.Range(1, 1_000).Select(value => (long)value)),
            "Offline processing preserves all 1,000 source frames in order.");
        Check(session.Statistics.FramesRead == 1_000 &&
            session.Statistics.FramesSelected == 1_000 &&
            session.Statistics.FramesProcessed == 1_000 &&
            session.Statistics.FramesDroppedByQueue == 0,
            "Offline Block has exact no-drop counters.");
        YoloVideoLatencyStatistics timing = session.GetLatencyStatistics();
        Check(session.Statistics.FramesInferred == 1_000 &&
            session.Statistics.DetectionCoverage == 1 &&
            timing.Queue.Samples == 512 && timing.OutputAge.Samples == 512 &&
            timing.Processing.P50 <= timing.Processing.P95 &&
            timing.Processing.P95 <= timing.Processing.P99,
            "Statistics retain only the latest 512 results and order their percentiles.");
        AssertZeroOwners(source, session, "offline EOF");
        Check(session.Statistics.PeakOwnedFrames <= 4 &&
            session.Statistics.PeakOwnedBytes <= 4L * 3,
            "Offline peak remains within count and byte ownership caps.");
        Check(source.DisposeCount == 0, "The session never disposes its borrowed source.");
    }

    private static async Task RunTransitionBackpressureAsync()
    {
        var queue = new VideoFrameQueue(new YoloVideoOptions(), 3, new YoloVideoStatisticsAccumulator());
        for (int i = 0; i < 32; ++i)
            queue.EnqueueTransition(new YoloVideoSourceTransition(
                YoloVideoReadKind.Reconnecting, 0, i + 1, YoloVideoReconnectReason.NetworkIo, TimeSpan.Zero));
        Task wait = queue.WaitForTransitionCapacityAsync(CancellationToken.None).AsTask();
        Check(!wait.IsCompleted, "Unconsumed control messages are bounded.");
        var item = await queue.DequeueAsync(CancellationToken.None);
        Check(item?.Transition?.Attempt == 1, "Backpressure preserves transition order.");
        await wait.WaitAsync(TimeSpan.FromSeconds(2));
        queue.Drain();
        queue.AssertEmpty();
    }

    private static async Task RunQueuedFrameCapAsync()
    {
        SyntheticVideoSource source = SyntheticVideoSource.Script([
            SyntheticVideoSource.Frame(1),
            SyntheticVideoSource.Frame(2),
        ]);
        var statistics = new YoloVideoStatisticsAccumulator();
        var queue = new VideoFrameQueue(
            new YoloVideoOptions { MaximumQueuedFrames = 1 },
            source.Info.MaximumFrameBytes,
            statistics);

        await queue.ReserveReadAsync(CancellationToken.None);
        YoloVideoFrame first = (await source.ReadAsync()).Frame!;
        queue.ExchangeReadReservation(first);
        queue.EnqueueReservedFrame(first);
        Check(queue.QueuedFrameCount == 1,
            "MaximumQueuedFrames=1 admits exactly one queued frame.");

        Task secondReservation = queue.ReserveReadAsync(CancellationToken.None).AsTask();
        await Task.Delay(50);
        Check(!secondReservation.IsCompleted && source.ReadCount == 1,
            "A full one-frame queue blocks the next reservation before ReadAsync.");

        VideoFrameQueueEntry firstEntry = (await queue.DequeueAsync(CancellationToken.None))!.Value;
        Check(queue.QueuedFrameCount == 0,
            "Dequeuing transfers the sole queued frame into active ownership.");
        await secondReservation;
        YoloVideoFrame second = (await source.ReadAsync()).Frame!;
        queue.ExchangeReadReservation(second);
        queue.EnqueueReservedFrame(second);
        Check(queue.QueuedFrameCount == 1 && source.ReadCount == 2,
            "The one-frame queue resumes exactly one next read after dequeue.");

        Task thirdReservation = queue.ReserveReadAsync(CancellationToken.None).AsTask();
        await Task.Delay(50);
        Check(!thirdReservation.IsCompleted,
            "Active plus one queued frame consumes the total owner allowance.");
        queue.ReleaseActiveFrame(firstEntry.Frame!);
        await Task.Delay(50);
        Check(!thirdReservation.IsCompleted &&
            queue.QueuedFrameCount == 1 &&
            source.ReadCount == 2,
            "Released active capacity does not bypass the independent queued-frame cap.");

        VideoFrameQueueEntry secondEntry = (await queue.DequeueAsync(CancellationToken.None))!.Value;
        await thirdReservation;
        queue.RefundReadReservation();
        queue.ReleaseActiveFrame(secondEntry.Frame!);
        queue.Complete();
        queue.Drain();
        queue.AssertEmpty();
        Check(source.OutstandingOwners == 0 &&
            statistics.Snapshot().PeakOwnedFrames == 2,
            "Direct queued-cap cleanup stays at one queued plus one active owner.");
    }

    private static async Task RunDecodedSizeChangeAsync(bool holdActive)
    {
        const int compactBytes = 3;
        const int fullBytes = 9 * compactBytes;
        var source = SyntheticVideoSource.Script([
            SyntheticVideoSource.Frame(1),
            SyntheticVideoSource.Frame(2),
            SyntheticVideoSource.Frame(3),
        ]);
        var stats = new YoloVideoStatisticsAccumulator();
        var queue = new VideoFrameQueue(new YoloVideoOptions
        {
            Mode = YoloVideoMode.Live,
            MaximumQueuedFrames = 4,
            MaximumOwnedBytes = fullBytes,
        }, fullBytes, stats);

        for (int i = 0; i < 3; i++)
        {
            await queue.ReserveReadAsync(CancellationToken.None, decoded: true, decodedBytes: compactBytes);
            var frame = (await source.ReadAsync()).Frame!;
            queue.ExchangeReadReservation(frame);
            queue.EnqueueReservedFrame(frame);
        }

        var active = holdActive ? (await queue.DequeueAsync(CancellationToken.None))!.Value.Frame : null;
        Task next = queue.ReserveReadAsync(CancellationToken.None, decoded: true, decodedBytes: fullBytes)
            .AsTask();
        if (active != null)
        {
            Check(!next.IsCompleted && queue.QueuedFrameCount == 2 && source.OwnerDisposals == 0,
                "An active owner blocks the fallback without discarding queued frames.");
            queue.ReleaseActiveFrame(active);
        }
        await next.WaitAsync(TimeSpan.FromSeconds(5));
        Check(queue.QueuedFrameCount == 0 && stats.Snapshot().CurrentOwnedBytes == fullBytes &&
            stats.Snapshot().FramesDroppedByQueue == (holdActive ? 2 : 3) && source.OwnerDisposals == 3,
            "Live fallback frees all necessary compact owners without another consumer wakeup.");
        queue.RefundReadReservation();
        queue.AssertEmpty();
    }

    private static async Task RunLiveDropOldestAsync(ManagedVideoFixture fixture)
    {
        var probe = new BlockingVideoProbe(blockBeforeSequence: 1);
        var followUpGate = new SyntheticReadGate();
        var replacementGate = new SyntheticReadGate();
        SyntheticVideoSource source = SyntheticVideoSource.Script([
            SyntheticVideoSource.Connected(),
            SyntheticVideoSource.Frame(1, arrivalTicks: Stopwatch.GetTimestamp()),
            SyntheticVideoSource.Gate(
                followUpGate,
                SyntheticVideoSource.Frame(2, arrivalTicks: Stopwatch.GetTimestamp())),
            SyntheticVideoSource.Gate(
                replacementGate,
                SyntheticVideoSource.Frame(3, arrivalTicks: Stopwatch.GetTimestamp())),
            SyntheticVideoSource.EndOfStream(),
        ]);
        await using var session = YoloVideoSession.Create(fixture.Model, probe);
        Task<List<YoloVideoEvent>> processing = Task.Run(() =>
            CollectAsync(session.ProcessAsync(
                source,
                new YoloVideoOptions
                {
                    Mode = YoloVideoMode.Live,
                    MaximumQueuedFrames = 1,
                    MaximumFrameAge = TimeSpan.MaxValue,
                })));

        await Task.WhenAll(
            probe.Entered.WaitAsync(TimeSpan.FromSeconds(10)),
            followUpGate.Entered.WaitAsync(TimeSpan.FromSeconds(10)));
        followUpGate.Release();
        await replacementGate.Entered.WaitAsync(TimeSpan.FromSeconds(10));
        Check(source.ReadCount == 4 &&
            source.OutstandingOwners == 1 &&
            source.OwnerDisposals == 1 &&
            session.Statistics.FramesDroppedByQueue == 1 &&
            session.Statistics.CurrentOwnedFrames == 2 &&
            session.Statistics.CurrentOwnedBytes == 6,
            "DropOldest evicts queued frame 2 while frame 1 remains active.");
        replacementGate.Release();
        probe.Release();
        List<YoloVideoEvent> events = await processing;
        long[] output = FrameSequences(events);
        Check(output.SequenceEqual(new long[] { 1, 3 }),
            "Live DropOldest evicts the oldest queued frame, never the newest. " +
            $"Observed: [{string.Join(", ", output)}].");
        Check(session.Statistics.FramesDroppedByQueue == 1,
            "Live queue eviction is counted once.");
        Check(session.Statistics.PeakOwnedFrames == 2 &&
            session.Statistics.PeakOwnedBytes == 6,
            "Live queue count and bytes peak at one queued plus one active frame.");
        AssertZeroOwners(source, session, "live EOF");
    }

    private static async Task RunSimultaneousCapsAsync(ManagedVideoFixture fixture)
    {
        var probe = new BlockingVideoProbe(blockBeforeSequence: 1);
        var followUpGate = new SyntheticReadGate();
        SyntheticVideoSource source = SyntheticVideoSource.Script([
            SyntheticVideoSource.Connected(),
            SyntheticVideoSource.Frame(1, arrivalTicks: Stopwatch.GetTimestamp()),
            SyntheticVideoSource.Gate(
                followUpGate,
                SyntheticVideoSource.Frame(2, arrivalTicks: Stopwatch.GetTimestamp())),
            SyntheticVideoSource.EndOfStream(),
        ]);
        await using var session = YoloVideoSession.Create(fixture.Model, probe);
        Task<List<YoloVideoEvent>> processing = Task.Run(() =>
            CollectAsync(session.ProcessAsync(
                source,
                new YoloVideoOptions
                {
                    Mode = YoloVideoMode.Live,
                    MaximumQueuedFrames = 8,
                    MaximumOwnedBytes = 3,
                    MaximumFrameAge = TimeSpan.MaxValue,
                })));

        await probe.Entered.WaitAsync(TimeSpan.FromSeconds(10));
        Check(!followUpGate.Entered.IsCompleted &&
            source.ReadCount == 2 &&
            source.OutstandingOwners == 1 &&
            session.Statistics.CurrentOwnedFrames == 1 &&
            session.Statistics.CurrentOwnedBytes == 3,
            "The exact byte cap blocks the next frame read after Connected.");
        followUpGate.Release();
        probe.Release();
        List<YoloVideoEvent> events = await processing;
        Check(FrameSequences(events).SequenceEqual(new long[] { 1, 2 }),
            "Byte-cap wait resumes without dropping a frame.");
        Check(session.Statistics.PeakOwnedBytes == 3 &&
            session.Statistics.PeakOwnedFrames == 1,
            "The byte and count caps are bounded simultaneously.");
        AssertZeroOwners(source, session, "simultaneous caps");
    }

    private static async Task RunReconnectOwnershipAsync(ManagedVideoFixture fixture)
    {
        var probe = new BlockingVideoProbe(blockBeforeSequence: 1);
        var followUpGate = new SyntheticReadGate();
        var reconnectGate = new SyntheticReadGate();
        SyntheticVideoSource source = SyntheticVideoSource.Script([
            SyntheticVideoSource.Connected(),
            SyntheticVideoSource.Frame(1, epoch: 0, arrivalTicks: 100),
            SyntheticVideoSource.Gate(
                followUpGate,
                SyntheticVideoSource.Frame(2, epoch: 0, arrivalTicks: 110)),
            SyntheticVideoSource.Reconnecting(
                0,
                attempt: 1,
                YoloVideoReconnectReason.ReadTimeout,
                delayMilliseconds: 250),
            SyntheticVideoSource.Gate(
                reconnectGate,
                SyntheticVideoSource.Reconnected(1, attempt: 1)),
            SyntheticVideoSource.Frame(3, epoch: 1, arrivalTicks: 1_000),
            SyntheticVideoSource.EndOfStream(),
        ]);
        await using var session = YoloVideoSession.Create(fixture.Model, probe);
        Task<List<YoloVideoEvent>> processing = Task.Run(() =>
            CollectAsync(session.ProcessAsync(
                source,
                new YoloVideoOptions
                {
                    Mode = YoloVideoMode.Live,
                    MaximumQueuedFrames = 2,
                    MaximumFrameAge = TimeSpan.MaxValue,
                })));

        await Task.WhenAll(
            probe.Entered.WaitAsync(TimeSpan.FromSeconds(10)),
            followUpGate.Entered.WaitAsync(TimeSpan.FromSeconds(10)));
        followUpGate.Release();
        await reconnectGate.Entered.WaitAsync(TimeSpan.FromSeconds(10));
        Check(source.ReadCount == 5 &&
            source.OutstandingOwners == 1 &&
            source.OwnerDisposals == 1 &&
            session.Statistics.FramesDroppedByReconnect == 1 &&
            session.Statistics.CurrentOwnedFrames == 2 &&
            session.Statistics.CurrentOwnedBytes == 6,
            "Reconnect invalidates the queued old-epoch frame while the active frame remains.");
        probe.Release();
        await WaitUntilAsync(() =>
            session.Statistics.FramesDroppedByReconnect == 2 &&
            source.OutstandingOwners == 0 &&
            source.OwnerDisposals == 2,
            "Reconnect invalidates the active old-epoch frame.");
        reconnectGate.Release();
        List<YoloVideoEvent> events = await processing;
        Check(FrameSequences(events).SequenceEqual(new long[] { 3 }),
            "Reconnect suppresses one queued and one active old-epoch frame.");
        YoloVideoReadKind[] transitions = events
            .Where(item => item.Kind == YoloVideoEventKind.Transition)
            .Select(item => item.Transition!.Value.Kind)
            .ToArray();
        Check(transitions.SequenceEqual([
            YoloVideoReadKind.Connected,
            YoloVideoReadKind.Reconnecting,
            YoloVideoReadKind.Reconnected,
        ]), "Reconnect transitions are emitted once in source-read order.");
        int reconnectIndex = events.FindIndex(item =>
            item.Transition?.Kind == YoloVideoReadKind.Reconnecting);
        int newFrameIndex = events.FindIndex(item =>
            item.Frame?.Frame.SequenceNumber == 3);
        Check(reconnectIndex >= 0 && reconnectIndex < newFrameIndex,
            "Reconnecting is visible before the new-epoch frame.");
        Check(session.Statistics.FramesDroppedByReconnect == 2 &&
            session.Statistics.ReconnectAttempts == 1 &&
            session.Statistics.Reconnects == 1,
            "Reconnect ownership and attempt counters are exact.");
        AssertZeroOwners(source, session, "reconnect EOF");
    }

    private static async Task RunSourceContractFailuresAsync(ManagedVideoFixture fixture)
    {
        foreach ((YoloVideoSourceInfo sourceInfo, long byteCap) in new[]
        {
            (new YoloVideoSourceInfo(
                SyntheticVideoSource.DefaultGeometry,
                0,
                null,
                null), 3L),
            (new YoloVideoSourceInfo(
                SyntheticVideoSource.DefaultGeometry,
                4,
                null,
                null), 3L),
        })
        {
            SyntheticVideoSource source = SyntheticVideoSource.Script(
                [SyntheticVideoSource.EndOfStream()],
                geometry: sourceInfo.Geometry,
                maximumFrameBytes: sourceInfo.MaximumFrameBytes);
            await using var session = YoloVideoSession.Create(fixture.Model);
            await ExpectExactAsync<ArgumentException>(async () =>
                await ConsumeAsync(session.ProcessAsync(source, new YoloVideoOptions
                {
                    MaximumOwnedBytes = byteCap,
                })), "Invalid advertised source cap fails at process start.");
            Check(source.ReadCount == 0,
                "Invalid source capacity is rejected before the first ReadAsync.");
        }

        SyntheticVideoSource nullSource = SyntheticVideoSource.Script([
            SyntheticVideoSource.Connected(),
            SyntheticVideoSource.NullResult(),
        ]);
        await using (var nullSession = YoloVideoSession.Create(fixture.Model))
        {
            YoloVideoSourceException error = await ExpectExactAsync<YoloVideoSourceException>(
                async () => await ConsumeAsync(nullSession.ProcessAsync(nullSource)),
                "A null custom read result is a contract violation.");
            Check(error.Error == YoloVideoSourceError.ContractViolation && !error.IsRetryable,
                "Null read result has the exact contract error classification.");
        }

        YoloVideoGeometry oversized = new(2, 1, 2, 1, 2, 1, 6, 0, 1, 1);
        SyntheticVideoSource understatedSource = SyntheticVideoSource.Script([
            SyntheticVideoSource.Connected(),
            SyntheticVideoSource.Frame(1, geometry: oversized),
            SyntheticVideoSource.EndOfStream(),
        ], geometry: oversized, maximumFrameBytes: 3);
        await using (var understatedSession = YoloVideoSession.Create(fixture.Model))
        {
            YoloVideoSourceException error = await ExpectExactAsync<YoloVideoSourceException>(
                async () => await ConsumeAsync(understatedSession.ProcessAsync(
                    understatedSource,
                    new YoloVideoOptions { MaximumOwnedBytes = 6 })),
                "A frame over the advertised source maximum is rejected.");
            Check(error.Error == YoloVideoSourceError.ContractViolation && !error.IsRetryable,
                "Understated source maximum is a permanent contract violation.");
            AssertZeroOwners(understatedSource, understatedSession,
                "understated maximum failure");
        }

        SyntheticVideoSource mismatchedSource = SyntheticVideoSource.Script([
            SyntheticVideoSource.Connected(),
            SyntheticVideoSource.Frame(1, exposedLengthAfterCreation: 2),
            SyntheticVideoSource.EndOfStream(),
        ]);
        await using (var mismatchedSession = YoloVideoSession.Create(fixture.Model))
        {
            await ExpectExactAsync<YoloVideoSourceException>(async () =>
                await ConsumeAsync(mismatchedSession.ProcessAsync(mismatchedSource)),
                "A changed exposed owner length is rejected and disposed.");
            AssertZeroOwners(mismatchedSource, mismatchedSession,
                "owner length mismatch failure");
        }
    }

    private static async Task RunSourceProtocolFailuresAsync(
        ManagedVideoFixture fixture)
    {
        foreach (YoloVideoMode mode in new[]
        {
            YoloVideoMode.Offline,
            YoloVideoMode.Live,
        })
        {
            SyntheticVideoSource source = SyntheticVideoSource.Script([
                SyntheticVideoSource.Frame(1),
                SyntheticVideoSource.EndOfStream(),
            ]);
            await using var session = YoloVideoSession.Create(fixture.Model);
            YoloVideoSourceException error =
                await ExpectExactAsync<YoloVideoSourceException>(async () =>
                    await ConsumeAsync(session.ProcessAsync(
                        source,
                        new YoloVideoOptions { Mode = mode })),
                    $"A {mode} frame before Connected is rejected.");
            Check(error.Error == YoloVideoSourceError.ContractViolation &&
                !error.IsRetryable,
                $"A {mode} frame before Connected is permanently invalid.");
            Check(source.ReadCount == 1 && source.OwnerDisposals == 1,
                $"A {mode} invalid first frame is owned and disposed exactly once.");
            AssertZeroOwners(source, session, $"{mode} frame before Connected");
        }

        SyntheticVideoSource offlineReconnect = SyntheticVideoSource.Script([
            SyntheticVideoSource.Connected(),
            SyntheticVideoSource.Reconnecting(
                0,
                attempt: 1,
                YoloVideoReconnectReason.ReadTimeout,
                delayMilliseconds: 250),
        ]);
        await using (var offlineSession = YoloVideoSession.Create(fixture.Model))
        {
            YoloVideoSourceException error =
                await ExpectExactAsync<YoloVideoSourceException>(async () =>
                    await ConsumeAsync(offlineSession.ProcessAsync(offlineReconnect)),
                    "Offline reconnect is rejected as a contract violation.");
            Check(error.Error == YoloVideoSourceError.ContractViolation &&
                !error.IsRetryable,
                "Offline reconnect has the exact permanent contract classification.");
            AssertZeroOwners(offlineReconnect, offlineSession,
                "offline reconnect rejection");
        }

        foreach (SyntheticVideoRead[] reads in new[]
        {
            new[]
            {
                SyntheticVideoSource.Connected(),
                SyntheticVideoSource.Reconnected(1, attempt: 1),
            },
            new[]
            {
                SyntheticVideoSource.Connected(),
                SyntheticVideoSource.Reconnecting(
                    1,
                    attempt: 1,
                    YoloVideoReconnectReason.NetworkIo,
                    delayMilliseconds: 10),
            },
            new[]
            {
                SyntheticVideoSource.Connected(),
                SyntheticVideoSource.Reconnecting(
                    0,
                    attempt: 2,
                    YoloVideoReconnectReason.NetworkIo,
                    delayMilliseconds: 10),
            },
            new[]
            {
                SyntheticVideoSource.Connected(),
                SyntheticVideoSource.Reconnecting(
                    0,
                    attempt: 1,
                    YoloVideoReconnectReason.NetworkIo,
                    delayMilliseconds: 10),
                SyntheticVideoSource.Reconnected(2, attempt: 1),
            },
        })
        {
            SyntheticVideoSource source = SyntheticVideoSource.Script(reads);
            await using var session = YoloVideoSession.Create(fixture.Model);
            YoloVideoSourceException error =
                await ExpectExactAsync<YoloVideoSourceException>(async () =>
                    await ConsumeAsync(session.ProcessAsync(
                        source,
                        new YoloVideoOptions { Mode = YoloVideoMode.Live })),
                    "Invalid live transition sequencing is rejected.");
            Check(error.Error == YoloVideoSourceError.ContractViolation &&
                !error.IsRetryable,
                "Invalid live transition has the permanent contract classification.");
            AssertZeroOwners(source, session, "invalid live transition");
        }
    }

    private static async Task RunSamplingAsync(ManagedVideoFixture fixture)
    {
        var ntsc = VideoFrameSampler.Create(30000d / 1001);
        var arrival = VideoFrameSampler.Create(30000d / 1001);
        int selected = 0;
        for (int i = 0; i <= 1000; i++)
        {
            var frame = new YoloVideoFrameInfo(i + 1, 0,
                new YoloVideoTimestamp(i * 3003, i * 3003, 1, 90000),
                i * Stopwatch.Frequency / 25, SyntheticVideoSource.DefaultGeometry);
            if (!ntsc.TrySkipPresentation(frame) && ntsc.Select(frame))
                selected++;
            Check(arrival.Select(frame with { PresentationTimestamp = null }),
                "An NTSC target admits a slower monotonic source without overflowing.");
        }
        Check(selected >= 1000, "NTSC presentation sampling preserves the decimal target cadence.");

        SyntheticVideoSource sampledSource = SyntheticVideoSource.Frames(
            30,
            sequence => new YoloVideoFrameInfo(
                sequence,
                ConnectionEpoch: 0,
                new YoloVideoTimestamp(sequence - 1, sequence - 1, 1, 30),
                Stopwatch.GetTimestamp(),
                SyntheticVideoSource.DefaultGeometry));
        await using (var sampledSession = YoloVideoSession.Create(fixture.Model))
        {
            List<YoloVideoEvent> sampled = await CollectAsync(sampledSession.ProcessAsync(
                sampledSource,
                new YoloVideoOptions { TargetFramesPerSecond = 5 }));
            Check(FrameSequences(sampled).SequenceEqual(new long[] { 1, 7, 13, 19, 25 }),
                "Five FPS sampling from thirty FPS uses an exact fixed cadence.");
            Check(sampledSession.Statistics.FramesDroppedByRate == 25,
                "Rate sampling counts source frames, not skipped mathematical slots.");
            AssertZeroOwners(sampledSource, sampledSession, "30-to-5 sampling");
        }

        long epochArrivalTicks = Stopwatch.GetTimestamp();
        var reconnectGate = new SyntheticReadGate();
        var blockedReconnect = new SyntheticVideoRead(async (_, cancellationToken) =>
        {
            await reconnectGate.ReadAsync(cancellationToken);
            return YoloVideoReadResult.FromTransition(new YoloVideoSourceTransition(
                YoloVideoReadKind.Reconnecting,
                0,
                1,
                YoloVideoReconnectReason.NetworkIo,
                TimeSpan.FromMilliseconds(10)));
        });
        SyntheticVideoSource epochSource = SyntheticVideoSource.Script([
            SyntheticVideoSource.Connected(),
            SyntheticVideoSource.Frame(1,
                arrivalTicks: epochArrivalTicks,
                timestamp: new YoloVideoTimestamp(10, 0, 1, 30)),
            blockedReconnect,
            SyntheticVideoSource.Reconnected(1, 1),
            SyntheticVideoSource.Frame(
                2, epoch: 1, arrivalTicks: epochArrivalTicks + Stopwatch.Frequency),
            SyntheticVideoSource.Frame(
                3, epoch: 1, arrivalTicks: epochArrivalTicks + Stopwatch.Frequency * 2),
            SyntheticVideoSource.EndOfStream(),
        ]);
        await using (var epochSession = YoloVideoSession.Create(fixture.Model))
        {
            await using IAsyncEnumerator<YoloVideoEvent> iterator = epochSession.ProcessAsync(
                epochSource,
                new YoloVideoOptions
                {
                    Mode = YoloVideoMode.Live,
                    TargetFramesPerSecond = 1,
                    MaximumFrameAge = TimeSpan.MaxValue,
                    MaximumQueuedFrames = 2,
                }).GetAsyncEnumerator();
            var epochs = new List<YoloVideoEvent>();
            while (await iterator.MoveNextAsync())
            {
                epochs.Add(iterator.Current);
                if (iterator.Current.Frame?.Frame.SequenceNumber != 1)
                    continue;
                await reconnectGate.Entered.WaitAsync(TimeSpan.FromSeconds(10));
                reconnectGate.Release();
                break;
            }
            while (await iterator.MoveNextAsync())
                epochs.Add(iterator.Current);
            long[] epochFrames = FrameSequences(epochs);
            Check(epochFrames.SequenceEqual(new long[] { 1, 2, 3 }),
                "Reconnect resets the sampler clock and permits a new PTS/monotonic epoch choice. " +
                $"Observed: [{string.Join(", ", epochFrames)}]; " +
                $"queue={epochSession.Statistics.FramesDroppedByQueue}, " +
                $"age={epochSession.Statistics.FramesDroppedByAge}, " +
                $"rate={epochSession.Statistics.FramesDroppedByRate}.");
        }

        await RunTargetClockFailuresAsync(fixture);
    }

    private static async Task RunTargetClockFailuresAsync(ManagedVideoFixture fixture)
    {
        YoloVideoTimestamp pts(long epoch, int numerator = 1, int denominator = 30) =>
            new(epoch, epoch, numerator, denominator);

        SyntheticVideoRead[][] failures =
        [
            [
                SyntheticVideoSource.Frame(1, timestamp: pts(0)),
                SyntheticVideoSource.Frame(2),
                SyntheticVideoSource.EndOfStream(),
            ],
            [
                SyntheticVideoSource.Frame(1),
                SyntheticVideoSource.Frame(2, timestamp: pts(1)),
                SyntheticVideoSource.EndOfStream(),
            ],
            [
                SyntheticVideoSource.Frame(1, timestamp: pts(0)),
                SyntheticVideoSource.Frame(2, timestamp: pts(0)),
                SyntheticVideoSource.EndOfStream(),
            ],
            [
                SyntheticVideoSource.Frame(1, timestamp: pts(2)),
                SyntheticVideoSource.EndOfStream(),
            ],
            [
                SyntheticVideoSource.Frame(1, timestamp: pts(0)),
                SyntheticVideoSource.Frame(2, timestamp: pts(1, 1, 60)),
                SyntheticVideoSource.EndOfStream(),
            ],
            [
                SyntheticVideoSource.Frame(1, arrivalTicks: 200),
                SyntheticVideoSource.Frame(2, arrivalTicks: 100),
                SyntheticVideoSource.EndOfStream(),
            ],
            [
                SyntheticVideoSource.Frame(1, timestamp: pts(0, 2, 1)),
                SyntheticVideoSource.Frame(2, timestamp: new(long.MaxValue, long.MaxValue, 2, 1)),
                SyntheticVideoSource.EndOfStream(),
            ],
        ];

        foreach (SyntheticVideoRead[] reads in failures)
        {
            SyntheticVideoSource source = SyntheticVideoSource.Script(
                reads.Prepend(SyntheticVideoSource.Connected()));
            await using var session = YoloVideoSession.Create(fixture.Model);
            YoloVideoSourceException error = await ExpectExactAsync<YoloVideoSourceException>(
                async () => await ConsumeAsync(session.ProcessAsync(
                    source,
                    new YoloVideoOptions { TargetFramesPerSecond = 5 })),
                "Malformed target-FPS clocks permanently fail the session.");
            Check(error.Error == YoloVideoSourceError.FormatError && !error.IsRetryable,
                "Malformed clock has the exact permanent format classification.");
            AssertZeroOwners(source, session, "target clock failure");
        }
    }

    private static async Task RunPassThroughClocksAndAgeAsync(ManagedVideoFixture fixture)
    {
        SyntheticVideoSource malformedClocks = SyntheticVideoSource.Script([
            SyntheticVideoSource.Connected(),
            SyntheticVideoSource.Frame(
                1,
                timestamp: new YoloVideoTimestamp(1, 1, 1, 30)),
            SyntheticVideoSource.Frame(2, arrivalTicks: 200),
            SyntheticVideoSource.Frame(
                3,
                arrivalTicks: 100,
                timestamp: new YoloVideoTimestamp(0, 0, 1, 60)),
            SyntheticVideoSource.Frame(4, arrivalTicks: 50),
            SyntheticVideoSource.EndOfStream(),
        ]);
        await using (var passThroughSession = YoloVideoSession.Create(fixture.Model))
        {
            List<YoloVideoEvent> events = await CollectAsync(
                passThroughSession.ProcessAsync(malformedClocks));
            Check(FrameSequences(events).SequenceEqual(new long[] { 1, 2, 3, 4 }),
                "No target FPS leaves mixed and nonmonotonic clocks diagnostic-only.");
            AssertZeroOwners(malformedClocks, passThroughSession,
                "diagnostic-only clocks");
        }

        long now = Stopwatch.GetTimestamp();
        SyntheticVideoSource oldSource = SyntheticVideoSource.Script([
            SyntheticVideoSource.Connected(),
            SyntheticVideoSource.Frame(
                1,
                arrivalTicks: now - Stopwatch.Frequency),
            SyntheticVideoSource.EndOfStream(),
        ]);
        await using (var ageSession = YoloVideoSession.Create(fixture.Model))
        {
            List<YoloVideoEvent> events = await CollectAsync(ageSession.ProcessAsync(
                oldSource,
                new YoloVideoOptions
                {
                    Mode = YoloVideoMode.Live,
                    MaximumFrameAge = TimeSpan.FromMilliseconds(10),
                }));
            Check(FrameSequences(events).Length == 0 &&
                ageSession.Statistics.FramesDroppedByAge == 1,
                "Frame age uses monotonic arrival and drops old live frames.");
            AssertZeroOwners(oldSource, ageSession, "old-age drop");
        }
    }

    private static async Task<List<YoloVideoEvent>> CollectAsync(
        IAsyncEnumerable<YoloVideoEvent> events)
    {
        var items = new List<YoloVideoEvent>();
        await foreach (YoloVideoEvent item in events)
            items.Add(item);
        return items;
    }

    private static async Task ConsumeAsync(IAsyncEnumerable<YoloVideoEvent> events)
    {
        await foreach (YoloVideoEvent _ in events)
        {
        }
    }

    private static long[] FrameSequences(IEnumerable<YoloVideoEvent> events) => events
        .Where(item => item.Kind == YoloVideoEventKind.Frame)
        .Select(item => item.Frame!.Frame.SequenceNumber)
        .ToArray();

    private static void AssertZeroOwners(
        SyntheticVideoSource source,
        YoloVideoSession session,
        string scenario)
    {
        Check(source.OutstandingOwners == 0,
            $"Synthetic owners are zero after {scenario}.");
        Check(session.Statistics.CurrentOwnedFrames == 0 &&
            session.Statistics.CurrentOwnedBytes == 0,
            $"Session owners and bytes are zero after {scenario}.");
    }

    private static async Task WaitUntilAsync(Func<bool> condition, string message)
    {
        Stopwatch started = Stopwatch.StartNew();
        while (!condition())
        {
            if (started.Elapsed > TimeSpan.FromSeconds(10))
                throw new InvalidOperationException("Timed out: " + message);
            await Task.Delay(10);
        }
    }

    private static async Task<TException> ExpectExactAsync<TException>(
        Func<Task> action,
        string message)
        where TException : Exception
    {
        try
        {
            await action();
        }
        catch (Exception error)
        {
            if (error.GetType() != typeof(TException))
                throw new InvalidOperationException(
                    $"{message}: expected {typeof(TException).Name}, got {error.GetType().Name}.",
                    error);
            return (TException)error;
        }

        throw new InvalidOperationException($"{message}: no exception was thrown.");
    }

    private static void Check(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException("Test assertion failed: " + message);
    }
}
