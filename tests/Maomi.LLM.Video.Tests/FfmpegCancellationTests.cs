using System.Diagnostics.CodeAnalysis;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;
using Maomi.LLM.Runtime.Models.Vision.Yolo;
using Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

internal static class FfmpegCancellationTests
{
    internal static async Task RunAsync(
        FfmpegFixtureSet fixtures,
        string modelDirectory,
        CancellationToken cancellationToken)
    {
        var entered = new TaskCompletionSource(
            TaskCreationOptions.RunContinuationsAsynchronously);
        using var release = new ManualResetEventSlim();
        int blocked = 0;
        YoloModel? model = null;
        YoloVideoSession? session = null;
        FfmpegVideoSource? source = null;
        IAsyncEnumerator<YoloVideoEvent>? iterator = null;
        Task? sourceDisposal = null;
        Task? sessionDisposal = null;
        FfmpegVideoSource.SetBeforeReadFrameTestHook(() =>
        {
            if (Interlocked.Exchange(ref blocked, 1) != 0)
                return;
            entered.TrySetResult();
            release.Wait();
        });

        try
        {
            await using ScriptedRtspServer server = ScriptedRtspServer.Start(
                FfmpegRtspTests.LoadFixture(fixtures));
            model = YoloRuntime.Load(modelDirectory);
            session = model.CreateVideoSession();
            source = await FfmpegVideoSource.ConnectRtspAsync(
                server.Uri,
                new FfmpegRtspOptions
                {
                    Decoder = FfmpegFileDecodeTests.ToOptions(
                        FfmpegRtspTests.LoadFixture(fixtures).Manifest.Options),
                    InitialReconnectDelay = TimeSpan.Zero,
                    MaximumReconnectDelay = TimeSpan.Zero,
                    ApplyJitter = false,
                },
                cancellationToken);
            iterator = session.ProcessAsync(source).GetAsyncEnumerator(cancellationToken);

            Check(await iterator.MoveNextAsync() &&
                iterator.Current.Kind == YoloVideoEventKind.Transition &&
                iterator.Current.Transition?.Kind == YoloVideoReadKind.Connected,
                "Cancellation setup emits Connected before the blocked native read.");
            await entered.Task.WaitAsync(TimeSpan.FromSeconds(10), cancellationToken);

            FfmpegAttemptHandles handles = CaptureHandles(source);
            model.Dispose();
            Check(model.HasInferenceForTest && model.ActiveSessions == 1,
                "Disposing the model retains its inference capacity for the live session.");
            Check(session.HasDetectionSessionForTest,
                "The YOLO video session remains live while ReadFrame is blocked.");

            sessionDisposal = session.DisposeAsync().AsTask();
            Task secondSessionDisposal = session.DisposeAsync().AsTask();
            Check(ReferenceEquals(sessionDisposal, secondSessionDisposal) &&
                !sessionDisposal.IsCompleted,
                "Concurrent video-session disposal shares one pending task.");

            sourceDisposal = source.DisposeAsync().AsTask();
            Task secondSourceDisposal = source.DisposeAsync().AsTask();
            Check(ReferenceEquals(sourceDisposal, secondSourceDisposal) &&
                !sourceDisposal.IsCompleted,
                "Concurrent FFmpeg disposal shares one pending task.");
            await WaitUntilAsync(
                () => handles.Interrupt.Value == 1,
                "Cancellation publishes the AVIO interrupt flag.",
                cancellationToken);

            Check(!handles.Format.IsClosed && !handles.Codec.IsClosed &&
                !handles.Packet.IsClosed && !handles.Frame.IsClosed &&
                !handles.Interrupt.IsClosed,
                "No native handle is released before the blocked ReadFrame returns.");
            Check(model.HasInferenceForTest && model.ActiveSessions == 1,
                "No model capacity is released before the blocked ReadFrame returns.");
            Check(session.HasDetectionSessionForTest,
                "No YOLO session is released before the blocked ReadFrame returns.");

            release.Set();
            await sourceDisposal.WaitAsync(TimeSpan.FromSeconds(10), cancellationToken);
            await sessionDisposal.WaitAsync(TimeSpan.FromSeconds(10), cancellationToken);

            Check(handles.Format.IsClosed && handles.Codec.IsClosed &&
                handles.Packet.IsClosed && handles.Frame.IsClosed &&
                handles.Interrupt.IsClosed,
                "All native handles are released only after the blocked ReadFrame returns.");
            Check(!source.HasAttemptForTest && model.ActiveSessions == 0 &&
                !model.HasInferenceForTest && !session.HasDetectionSessionForTest,
                "Native, model, and video-session capacity are released after ReadFrame returns.");

            await iterator.DisposeAsync();
            iterator = null;
            Console.WriteLine("PASS FFmpeg cooperative cancellation ownership.");
        }
        finally
        {
            FfmpegVideoSource.SetBeforeReadFrameTestHook(null);
            release.Set();
            if (iterator is not null)
                await iterator.DisposeAsync();
            if (sourceDisposal is not null)
                await sourceDisposal;
            else if (source is not null)
                await source.DisposeAsync();
            if (sessionDisposal is not null)
                await sessionDisposal;
            else if (session is not null)
                await session.DisposeAsync();
            model?.Dispose();
        }
    }

    private static FfmpegAttemptHandles CaptureHandles(FfmpegVideoSource source)
    {
        FfmpegVideoSource.FfmpegAttemptHandles handles =
            source.CaptureAttemptHandlesForTest();
        return new FfmpegAttemptHandles(
            handles.Format, handles.Codec, handles.Packet, handles.Frame, handles.Interrupt);
    }

    private static async Task WaitUntilAsync(
        Func<bool> condition,
        string message,
        CancellationToken cancellationToken)
    {
        System.Diagnostics.Stopwatch started = System.Diagnostics.Stopwatch.StartNew();
        while (!condition())
        {
            if (started.Elapsed > TimeSpan.FromSeconds(10))
                throw new InvalidOperationException("Timed out: " + message);
            await Task.Delay(10, cancellationToken);
        }
    }

    private static void Check(bool condition, string message) =>
        FfmpegFixtureManifestTests.Check(condition, message);

    private readonly record struct FfmpegAttemptHandles(
        AvFormatContextHandle Format,
        AvCodecContextHandle Codec,
        AvPacketHandle Packet,
        AvFrameHandle Frame,
        AvInterruptHandle Interrupt);
}
