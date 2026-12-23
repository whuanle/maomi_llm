using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

namespace Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;

public sealed class FfmpegVideoSource : IYoloVideoSource, IDecodedVideoSource
{
    private const int Eagain = -11;
    private const int ErrorExit = -1414092869;
    private const int AvErrorEof = FfmpegErrors.EndOfFile;
    private readonly object _gate = new();
    private readonly CancellationTokenSource _disposeCancellation = new();
    private CancellationTokenSource _readTimeout = new();
    private readonly FfmpegVideoOptions _options;
    private readonly FfmpegRtspOptions? _rtspOptions;
    private readonly FfmpegRtspReconnectPolicy? _reconnectPolicy;
    private readonly string? _rtspUrl;
    private readonly byte[]? _rtspUrlBytes;
    private readonly AvCodecId _codecId;
    private readonly IFfmpegVideoPhaseObserver? _phaseObserver;
    private FfmpegAttempt? _attempt;
    private Task? _disposeTask;
    private TaskCompletionSource? _activeReadCompletion;
    private AvInterruptHandle? _activeInterrupt;
    private PendingReconnect? _pendingReconnect;
    private bool _connectedEmitted;
    private bool _readActive;
    private bool _disposeRequested;
    private long _sequenceNumber;
    private long _connectionEpoch = 0;
    private int _reconnectAttempt;
    private static Action? beforeReadFrameTestHook;

    private FfmpegVideoSource(
        FfmpegVideoOptions options,
        YoloVideoSourceInfo info,
        FfmpegAttempt attempt,
        AvCodecId codecId,
        FfmpegRtspOptions? rtspOptions = null,
        string? rtspUrl = null,
        byte[]? rtspUrlBytes = null,
        IFfmpegVideoPhaseObserver? phaseObserver = null)
    {
        _options = options;
        Info = info;
        _attempt = attempt;
        _codecId = codecId;
        _rtspOptions = rtspOptions;
        _rtspUrl = rtspUrl;
        _rtspUrlBytes = rtspUrlBytes;
        _phaseObserver = phaseObserver;
        _reconnectPolicy = rtspOptions is null
            ? null
            : new FfmpegRtspReconnectPolicy(rtspOptions);
    }

    public YoloVideoSourceInfo Info { get; }

    public static ValueTask<FfmpegVideoSource> OpenFileAsync(
        string path,
        FfmpegVideoOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        try
        {
            return ValueTask.FromResult(OpenFile(path, options, cancellationToken));
        }
        catch (OperationCanceledException)
        {
            return ValueTask.FromException<FfmpegVideoSource>(
                new OperationCanceledException(cancellationToken));
        }
        catch (Exception error)
        {
            return ValueTask.FromException<FfmpegVideoSource>(error);
        }
    }

    internal static ValueTask<FfmpegVideoSource> OpenFileAsync(
        string path,
        FfmpegVideoOptions options,
        IFfmpegVideoPhaseObserver phaseObserver,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(phaseObserver);
        try
        {
            return ValueTask.FromResult(
                OpenFile(path, options, phaseObserver, cancellationToken));
        }
        catch (OperationCanceledException)
        {
            return ValueTask.FromException<FfmpegVideoSource>(
                new OperationCanceledException(cancellationToken));
        }
        catch (Exception error)
        {
            return ValueTask.FromException<FfmpegVideoSource>(error);
        }
    }

    public static ValueTask<FfmpegVideoSource> ConnectRtspAsync(
        Uri uri,
        FfmpegRtspOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        try
        {
            return ValueTask.FromResult(ConnectRtsp(uri, options, cancellationToken));
        }
        catch (OperationCanceledException)
        {
            return ValueTask.FromException<FfmpegVideoSource>(
                new OperationCanceledException(cancellationToken));
        }
        catch (Exception error)
        {
            return ValueTask.FromException<FfmpegVideoSource>(error);
        }
    }

    internal static ValueTask<FfmpegVideoSource> ConnectRtspAsync(
        Uri uri,
        FfmpegRtspOptions options,
        IFfmpegVideoPhaseObserver phaseObserver,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(phaseObserver);
        try
        {
            return ValueTask.FromResult(
                ConnectRtsp(uri, options, phaseObserver, cancellationToken));
        }
        catch (OperationCanceledException)
        {
            return ValueTask.FromException<FfmpegVideoSource>(
                new OperationCanceledException(cancellationToken));
        }
        catch (Exception error)
        {
            return ValueTask.FromException<FfmpegVideoSource>(error);
        }
    }

    public ValueTask<YoloVideoReadResult> ReadAsync(
        CancellationToken cancellationToken = default)
    {
        BeginRead(cancellationToken);
        return ReadStartedAsync(null, cancellationToken);
    }

    ValueTask<YoloVideoReadResult> IDecodedVideoSource.ReadAsync(
        IVideoFrameAdmission admission, CancellationToken cancellationToken)
    {
        BeginRead(cancellationToken);
        return ReadStartedAsync(admission, cancellationToken);
    }

    private async ValueTask<YoloVideoReadResult> ReadStartedAsync(
        IVideoFrameAdmission? admission, CancellationToken cancellationToken)
    {
        try
        {
            if (!_connectedEmitted)
            {
                _connectedEmitted = true;
                return YoloVideoReadResult.FromTransition(new YoloVideoSourceTransition(
                    YoloVideoReadKind.Connected, 0, 0, YoloVideoReconnectReason.None, TimeSpan.Zero));
            }

            if (_pendingReconnect is PendingReconnect reconnect)
                return await ReconnectAsync(reconnect, cancellationToken).ConfigureAwait(false);

            FfmpegAttempt attempt = _attempt ?? throw InvalidState();
            while (true)
            {
                long started = Stopwatch.GetTimestamp();
                if (!ReadAttempt(attempt, cancellationToken))
                    return YoloVideoReadResult.EndOfStream;
                YoloVideoFrame? converted = null;
                try
                {
                    // A skipped frame still updates the clocks and EOF checks. The decoder
                    // has already retained any references required by future pictures.
                    var info = DescribeFrame(attempt);
                    if (admission is not null)
                    {
                        if (admission.SkipPresentationFrame(info))
                        {
                            _sequenceNumber = info.SequenceNumber;
                            _reconnectAttempt = 0;
                            continue;
                        }

                        // Never charge offline backpressure against the network read timeout.
                        long waiting = Stopwatch.GetTimestamp();
                        var geometry = attempt.Converter.SelectGeometry(
                            attempt.Frame, admission.RequestedGeometry);
                        await admission.ReserveAsync(geometry, _disposeCancellation.Token).ConfigureAwait(false);
                        info = info with { Geometry = geometry };
                        started += Stopwatch.GetTimestamp() - waiting;
                        cancellationToken.ThrowIfCancellationRequested();
                        ThrowIfDisposed();
                    }

                    converted = attempt.Converter.Convert(attempt.Frame, info);
                    cancellationToken.ThrowIfCancellationRequested();
                    ThrowIfDisposed();
                    if (Stopwatch.GetElapsedTime(started) >= _options.ReadTimeout)
                        throw Timeout(ErrorExit);
                    _sequenceNumber = info.SequenceNumber;
                    _reconnectAttempt = 0;
                    return YoloVideoReadResult.FromFrame(converted);
                }
                catch
                {
                    converted?.Dispose();
                    throw;
                }
                finally
                {
                    AvUtilNative.UnrefFrame(attempt.Frame);
                }
            }
        }
        catch (RtspEndOfStream error)
        {
            return ScheduleReconnect(error.NativeStatus, YoloVideoReconnectReason.EndOfStream);
        }
        catch (FfmpegVideoException error) when (
            _pendingReconnect is null && _rtspOptions is not null &&
            FfmpegErrors.TryGetRtspReconnectReason(
                error, opening: false, out YoloVideoReconnectReason reason))
        {
            return ScheduleReconnect(error.NativeStatus, reason);
        }
        finally
        {
            CompleteRead();
        }
    }

    public ValueTask DisposeAsync()
    {
        Task disposeTask;
        lock (_gate)
        {
            if (_disposeTask is not null)
                return new ValueTask(_disposeTask);
            _disposeRequested = true;
            _activeInterrupt?.Interrupt();
            _disposeCancellation.Cancel();
            Task activeRead = _readActive
                ? (_activeReadCompletion = new TaskCompletionSource(
                    TaskCreationOptions.RunContinuationsAsynchronously)).Task
                : Task.CompletedTask;
            disposeTask = CompleteDisposeAsync(activeRead);
            _disposeTask = disposeTask;
        }
        return new ValueTask(disposeTask);
    }

    internal static void SetBeforeReadFrameTestHook(Action? hook) =>
        Interlocked.Exchange(ref beforeReadFrameTestHook, hook);

    internal bool HasAttemptForTest
    {
        get
        {
            lock (_gate) return _attempt is not null;
        }
    }

    internal FfmpegAttemptHandles CaptureAttemptHandlesForTest()
    {
        lock (_gate)
        {
            FfmpegAttempt attempt = _attempt ?? throw InvalidState();
            return new FfmpegAttemptHandles(
                attempt.FormatContext,
                attempt.CodecContext,
                attempt.Packet,
                attempt.Frame,
                attempt.Interrupt);
        }
    }

    private static FfmpegVideoSource OpenFile(
        string path,
        FfmpegVideoOptions? options,
        CancellationToken cancellationToken) =>
        OpenFile(path, options, null, cancellationToken);

    private static FfmpegVideoSource OpenFile(
        string path,
        FfmpegVideoOptions? options,
        IFfmpegVideoPhaseObserver? phaseObserver,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        options ??= new FfmpegVideoOptions();
        try
        {
            options.Validate();
        }
        catch (ArgumentException)
        {
            throw InvalidArgument();
        }
        if (path is null || path.Length == 0 || path.Contains('\0'))
            throw InvalidArgument();
        if (FfmpegNativeLibrary.ActiveLifetimeCount <= 0)
            throw AbiMismatch();

        string fullPath;
        try
        {
            fullPath = Path.GetFullPath(path);
            if (!File.Exists(fullPath) || Directory.Exists(fullPath))
                throw new IOException();
        }
        catch (Exception error) when (error is ArgumentException or IOException or
            NotSupportedException or UnauthorizedAccessException)
        {
            throw IoError(0);
        }

        FfmpegAttempt attempt = OpenAttempt(
            fullPath, options, cancellationToken, rtspUrl: null,
            publishInterrupt: null, clearInterrupt: null, phaseObserver);
        return new FfmpegVideoSource(
            options, attempt.Info, attempt, attempt.CodecId,
            phaseObserver: phaseObserver);
    }

    private static FfmpegVideoSource ConnectRtsp(
        Uri uri,
        FfmpegRtspOptions? options,
        CancellationToken cancellationToken) =>
        ConnectRtsp(uri, options, null, cancellationToken);

    private static FfmpegVideoSource ConnectRtsp(
        Uri uri,
        FfmpegRtspOptions? options,
        IFfmpegVideoPhaseObserver? phaseObserver,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        options ??= new FfmpegRtspOptions();
        try
        {
            options.Validate();
        }
        catch (ArgumentException)
        {
            throw InvalidArgument();
        }
        if (uri is null || !uri.IsAbsoluteUri)
            throw InvalidArgument();
        string url = uri.OriginalString;
        if (!url.StartsWith("rtsp://", StringComparison.Ordinal) ||
            !string.Equals(uri.Scheme, "rtsp", StringComparison.Ordinal) ||
            uri.Fragment.Length != 0 || string.IsNullOrEmpty(uri.Host) ||
            url.Contains('\0'))
        {
            throw InvalidArgument();
        }
        if (FfmpegNativeLibrary.ActiveLifetimeCount <= 0)
            throw AbiMismatch();

        byte[] urlBytes = Encoding.UTF8.GetBytes(url);
        if (urlBytes.Length == 0 || urlBytes.Length > 4096)
            throw InvalidArgument();
        FfmpegAttempt attempt = OpenAttempt(
            url, options.Decoder, cancellationToken, urlBytes,
            publishInterrupt: null, clearInterrupt: null, phaseObserver);
        return new FfmpegVideoSource(
            options.Decoder, attempt.Info, attempt, attempt.CodecId,
            options, url, urlBytes, phaseObserver);
    }

    private static FfmpegAttempt OpenAttempt(
        string input,
        FfmpegVideoOptions options,
        CancellationToken cancellationToken,
        byte[]? rtspUrl,
        Action<AvInterruptHandle>? publishInterrupt,
        Action<AvInterruptHandle>? clearInterrupt,
        IFfmpegVideoPhaseObserver? phaseObserver = null)
    {
        AvFormatContextHandle? formatContext = null;
        AvCodecContextHandle? codecContext = null;
        AvPacketHandle? packet = null;
        AvFrameHandle? frame = null;
        AvInterruptHandle? interrupt = null;
        FfmpegFrameConverter? converter = null;
        bool transferred = false;
        try
        {
            interrupt = new AvInterruptHandle();
            publishInterrupt?.Invoke(interrupt);
            formatContext = OpenFormat(
                input, options, cancellationToken, interrupt, rtspUrl);
            SelectedStream selected = SelectVideoStream(formatContext);
            FfmpegGeometryPlan geometry = FfmpegGeometry.Create(
                new FfmpegEncodedGeometry(
                    selected.Parameters.Width,
                    selected.Parameters.Height,
                    SelectSampleAspectRatio(selected.Stream, selected.Parameters).Num,
                    SelectSampleAspectRatio(selected.Stream, selected.Parameters).Den,
                    selected.RotationDegrees),
                options);
            codecContext = OpenCodec(selected.Parameters, options.DecoderThreads);
            packet = AvPacketHandle.Allocate();
            frame = AvFrameHandle.Allocate();
            if (packet.IsInvalid || frame.IsInvalid)
                throw LimitExceeded(0);
            converter = new FfmpegFrameConverter(
                geometry, options.MaximumFrameBytes, phaseObserver);
            AvRational frameRate = GetFrameRateRational(
                selected.Stream, selected.Parameters);
            var info = new YoloVideoSourceInfo(
                geometry.Geometry,
                options.MaximumFrameBytes,
                GetFrameRate(frameRate),
                GetDuration(formatContext, selected.Stream));
            var attempt = new FfmpegAttempt(
                formatContext,
                codecContext,
                packet,
                frame,
                interrupt,
                converter,
                selected.Index,
                selected.Parameters.CodecId,
                selected.Stream.TimeBase,
                frameRate,
                GetExpectedEnd(selected.Stream),
                info,
                rtspUrl is not null);
            transferred = true;
            return attempt;
        }
        finally
        {
            if (interrupt is not null)
                clearInterrupt?.Invoke(interrupt);
            if (!transferred)
            {
                converter?.Dispose();
                frame?.Dispose();
                packet?.Dispose();
                codecContext?.Dispose();
                formatContext?.Dispose();
                interrupt?.Dispose();
            }
        }
    }

    private static unsafe AvFormatContextHandle OpenFormat(
        string path,
        FfmpegVideoOptions options,
        CancellationToken cancellationToken,
        AvInterruptHandle interrupt,
        byte[]? rtspUrl)
    {
        byte[] pathBytes = Encoding.UTF8.GetBytes(path + '\0');
        nint dictionary = 0;
        AvFormatContextHandle? context = null;
        bool transferred = false;
        try
        {
            SetOpenOption(&dictionary, "probesize", options.MaximumProbeBytes);
            SetOpenOption(
                &dictionary,
                "analyzeduration",
                options.MaximumAnalyzeDurationMilliseconds * 1000L);
            if (rtspUrl is not null)
            {
                SetOpenOptionText(&dictionary, "rtsp_transport", "tcp");
                SetOpenOptionText(&dictionary, "protocol_whitelist", "rtsp,tcp");
                SetOpenOptionText(&dictionary, "format_whitelist", "rtsp");
            }

            cancellationToken.ThrowIfCancellationRequested();
            context = AvFormatContextHandle.Allocate();
            if (context.IsInvalid)
                throw LimitExceeded(0);
            InstallInterrupt(context, interrupt);
            using var timeoutCancellation = CancellationTokenSource
                .CreateLinkedTokenSource(cancellationToken);
            timeoutCancellation.CancelAfter(options.OpenTimeout);
            using var registration = timeoutCancellation.Token.Register(interrupt.Interrupt);
            int status;
            fixed (byte* nativePath = pathBytes)
            {
                status = context.OpenInput(
                    nativePath,
                    0,
                    (nint)(&dictionary));
            }
            if (status < 0)
                ThrowCancellationOrError(
                    status,
                    cancellationToken,
                    timeoutCancellation.IsCancellationRequested,
                    static code => FfmpegErrors.Demux(code));
            if (context.IsInvalid)
                throw FormatError(0);
            cancellationToken.ThrowIfCancellationRequested();
            if (timeoutCancellation.IsCancellationRequested)
                throw Timeout(0);
            if (rtspUrl is not null)
                VerifyFormatUrl(context, rtspUrl);
            status = AvFormatNative.FindStreamInfo(context, 0);
            if (status < 0)
                ThrowCancellationOrError(
                    status,
                    cancellationToken,
                    timeoutCancellation.IsCancellationRequested,
                    static code => FormatError(code));
            cancellationToken.ThrowIfCancellationRequested();
            if (timeoutCancellation.IsCancellationRequested)
                throw Timeout(0);
            if (rtspUrl is not null)
                VerifyFormatUrl(context, rtspUrl);
            transferred = true;
            return context;
        }
        finally
        {
            interrupt.Reset();
            if (dictionary != 0)
                AvUtilNative.FreeDictionary(&dictionary);
            if (!transferred)
                context?.Dispose();
        }
    }

    private static unsafe void SetOpenOption(nint* dictionary, string name, long value)
    {
        byte[] nameBytes = Encoding.UTF8.GetBytes(name + '\0');
        byte[] valueBytes = Encoding.UTF8.GetBytes(
            value.ToString(System.Globalization.CultureInfo.InvariantCulture) + '\0');
        fixed (byte* nativeName = nameBytes)
        fixed (byte* nativeValue = valueBytes)
        {
            if (AvUtilNative.SetDictionaryValue(
                    dictionary, nativeName, nativeValue, 0) < 0)
            {
                throw LimitExceeded(0);
            }
        }
    }

    private static unsafe void SetOpenOptionText(
        nint* dictionary,
        string name,
        string value)
    {
        byte[] nameBytes = Encoding.UTF8.GetBytes(name + '\0');
        byte[] valueBytes = Encoding.UTF8.GetBytes(value + '\0');
        fixed (byte* nativeName = nameBytes)
        fixed (byte* nativeValue = valueBytes)
        {
            if (AvUtilNative.SetDictionaryValue(
                    dictionary, nativeName, nativeValue, 0) < 0)
            {
                throw LimitExceeded(0);
            }
        }
    }

    private static unsafe SelectedStream SelectVideoStream(
        AvFormatContextHandle formatContext)
    {
        AvFormatContext* format = GetContext(formatContext);
        if (format->NbStreams == 0 || format->NbStreams > int.MaxValue ||
            format->Streams == 0)
        {
            throw FormatError(0);
        }

        SelectedStream? selected = null;
        nint* streams = (nint*)format->Streams;
        bool hasVideo = false;
        for (uint index = 0; index < format->NbStreams; index++)
        {
            if (streams[index] == 0)
                throw FormatError(0);
            AvStream stream = *(AvStream*)streams[index];
            if (stream.CodecParameters == 0)
                throw FormatError(0);
            AvCodecParameters parameters = *(AvCodecParameters*)stream.CodecParameters;
            if (parameters.CodecType != AvMediaType.Video)
                continue;
            hasVideo = true;
            if (parameters.CodecId is not (AvCodecId.H264 or AvCodecId.Hevc))
                continue;
            if (selected is not null)
                throw Unsupported(0);
            if (stream.TimeBase.Num <= 0 || stream.TimeBase.Den <= 0 ||
                stream.Index < 0 || (uint)stream.Index >= format->NbStreams)
            {
                throw FormatError(0);
            }
            selected = new SelectedStream(
                stream.Index,
                stream,
                parameters,
                GetRotation(stream, parameters));
        }

        if (selected is SelectedStream result)
            return result;
        throw hasVideo ? Unsupported(0) : FormatError(0);
    }

    private static unsafe int GetRotation(
        in AvStream stream,
        in AvCodecParameters parameters)
    {
        int rotation = ReadRotation(stream.SideData, stream.NbSideData);
        int codedRotation = ReadRotation(
            parameters.CodedSideData, parameters.NbCodedSideData);
        if (rotation != 0 && codedRotation != 0 && rotation != codedRotation)
            throw FormatError(0);
        return rotation != 0 ? rotation : codedRotation;
    }

    private static unsafe int ReadRotation(nint data, int count)
    {
        if (count == 0)
            return 0;
        if (count is < 0 or > 64 || data == 0)
            throw FormatError(0);
        var entries = (AvPacketSideData*)data;
        double? matrixRotation = null;
        for (int index = 0; index < count; index++)
        {
            AvPacketSideData entry = entries[index];
            if (entry.Type != FfmpegAbiConstants.AvPacketSideDataType.AvPacketDataDisplayMatrix)
                continue;
            if (entry.Size < 9U * sizeof(int) || entry.Data == 0)
                throw FormatError(0);
            double value = AvUtilNative.GetDisplayRotation((int*)entry.Data);
            if (double.IsNaN(value) || double.IsInfinity(value))
                throw FormatError(0);
            if (matrixRotation is not null &&
                Math.Abs(matrixRotation.Value - value) > 0.0001)
            {
                throw FormatError(0);
            }
            matrixRotation = value;
        }

        if (matrixRotation is not double angle)
            return 0;
        double normalized = angle - Math.Round(angle / 360D) * 360D;
        double quarterTurns = normalized / 90D;
        if (Math.Abs(quarterTurns - Math.Round(quarterTurns)) > 0.0001)
            throw Unsupported(0);
        int degrees = checked((int)Math.Round(quarterTurns)) * 90;
        if (degrees < 0)
            degrees += 360;
        return degrees;
    }

    private static AvRational SelectSampleAspectRatio(
        in AvStream stream,
        in AvCodecParameters parameters)
    {
        if (parameters.SampleAspectRatio.Num > 0 &&
            parameters.SampleAspectRatio.Den > 0)
        {
            return parameters.SampleAspectRatio;
        }
        if (stream.SampleAspectRatio.Num > 0 && stream.SampleAspectRatio.Den > 0)
            return stream.SampleAspectRatio;
        return new AvRational { Num = 1, Den = 1 };
    }

    private static unsafe AvCodecContextHandle OpenCodec(
        AvCodecParameters parameters,
        int decoderThreads)
    {
        nint decoder = AvCodecNative.FindDecoder(parameters.CodecId);
        if (decoder == 0)
            throw Unsupported(0);
        nint pointer = AvCodecNative.AllocContext(decoder);
        AvCodecContextHandle context = AvCodecContextHandle.FromOwned(pointer);
        if (pointer == 0 || context.IsInvalid)
        {
            context.Dispose();
            throw LimitExceeded(0);
        }
        try
        {
            int status = AvCodecNative.ParametersToContext(context, (nint)Unsafe.AsPointer(
                ref parameters));
            if (status < 0)
                throw DecodeError(status);
            bool acquired = false;
            try
            {
                context.DangerousAddRef(ref acquired);
                ((AvCodecContext*)context.DangerousGetHandle())->ThreadCount = decoderThreads;
            }
            finally
            {
                if (acquired)
                    context.DangerousRelease();
            }
            status = AvCodecNative.Open(context, decoder, 0);
            if (status < 0)
                throw DecodeError(status);
            return context;
        }
        catch
        {
            context.Dispose();
            throw;
        }
    }

    private static double? GetFrameRate(
        in AvStream stream,
        in AvCodecParameters parameters)
        => GetFrameRate(GetFrameRateRational(stream, parameters));

    private static AvRational GetFrameRateRational(
        in AvStream stream,
        in AvCodecParameters parameters)
    {
        AvRational rate = stream.AverageFrameRate;
        if (rate.Num <= 0 || rate.Den <= 0)
            rate = parameters.FrameRate;
        return rate;
    }

    private static double? GetFrameRate(AvRational rate) =>
        rate.Num > 0 && rate.Den > 0
            ? (double)rate.Num / rate.Den
            : null;

    private static TimeSpan? GetDuration(
        AvFormatContextHandle formatContext,
        in AvStream stream)
    {
        if (stream.Duration > 0 && stream.TimeBase.Num > 0 &&
            stream.TimeBase.Den > 0)
        {
            long ticks = AvUtilNative.RescaleQ(
                stream.Duration,
                stream.TimeBase,
                new AvRational { Num = 1, Den = checked((int)TimeSpan.TicksPerSecond) });
            if (ticks > 0)
                return TimeSpan.FromTicks(ticks);
        }
        unsafe
        {
            long duration = GetContext(formatContext)->Duration;
            if (duration <= 0)
                return null;
            long ticks = AvUtilNative.RescaleQ(
                duration,
                new AvRational { Num = 1, Den = 1_000_000 },
                new AvRational { Num = 1, Den = checked((int)TimeSpan.TicksPerSecond) });
            return ticks > 0 ? TimeSpan.FromTicks(ticks) : null;
        }
    }

    private static long? GetExpectedEnd(in AvStream stream)
    {
        if (stream.Duration <= 0 || stream.StartTime == -1 ||
            FfmpegPts.IsNoTimestamp(stream.StartTime))
        {
            return null;
        }
        try
        {
            return checked(stream.StartTime + stream.Duration);
        }
        catch (OverflowException)
        {
            throw FormatError(0);
        }
    }

    private static unsafe void InstallInterrupt(
        AvFormatContextHandle formatContext,
        AvInterruptHandle interrupt)
    {
        AvFormatContext* context = GetContext(formatContext);
        delegate* unmanaged[Cdecl]<void*, int> callback =
            &FfmpegInterruptCallback.Interrupt;
        context->InterruptCallback.Callback = (nint)callback;
        context->InterruptCallback.Opaque = interrupt.DangerousGetHandle();
    }

    private static unsafe void VerifyFormatUrl(
        AvFormatContextHandle formatContext,
        ReadOnlySpan<byte> expected)
    {
        AvFormatContext* context = GetContext(formatContext);
        byte* actual = (byte*)context->Url;
        if (actual is null || expected.Length == 0 || expected.Length > 4096)
            throw UnsupportedFormatChange();
        for (int index = 0; index <= expected.Length; index++)
        {
            byte value = actual[index];
            if (value == 0)
            {
                if (index == expected.Length)
                    return;
                throw UnsupportedFormatChange();
            }
            if (index == expected.Length || value != expected[index])
                throw UnsupportedFormatChange();
        }
    }

    private async ValueTask<YoloVideoReadResult> ReconnectAsync(
        PendingReconnect reconnect,
        CancellationToken callerToken)
    {
        try
        {
            using var linkedCancellation = CancellationTokenSource.CreateLinkedTokenSource(
                callerToken, _disposeCancellation.Token);
            await Task.Delay(reconnect.Delay, linkedCancellation.Token).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (callerToken.IsCancellationRequested)
        {
            callerToken.ThrowIfCancellationRequested();
            throw;
        }
        catch (OperationCanceledException)
        {
            ThrowIfDisposed();
            throw;
        }

        ThrowIfDisposed();
        FfmpegAttempt? previous = _attempt;
        _attempt = null;
        previous?.Dispose();

        FfmpegAttempt replacement;
        try
        {
            replacement = OpenAttempt(
                _rtspUrl!,
                _options,
                callerToken,
                _rtspUrlBytes,
                PublishActiveInterrupt,
                ClearActiveInterrupt,
                _phaseObserver);
        }
        catch (FfmpegVideoException error)
        {
            ThrowIfDisposed();
            if (FfmpegErrors.TryGetRtspReconnectReason(
                    error, opening: true, out YoloVideoReconnectReason reason))
            {
                return ScheduleReconnect(error.NativeStatus, reason);
            }
            throw;
        }

        try
        {
            ThrowIfDisposed();
            if (replacement.CodecId != _codecId ||
                replacement.Info.Geometry != Info.Geometry)
            {
                throw UnsupportedFormatChange();
            }
            if (_connectionEpoch == long.MaxValue)
                throw FormatError(0);
        }
        catch
        {
            replacement.Dispose();
            throw;
        }

        _attempt = replacement;
        _pendingReconnect = null;
        _connectionEpoch++;
        return YoloVideoReadResult.FromTransition(new YoloVideoSourceTransition(
            YoloVideoReadKind.Reconnected,
            _connectionEpoch,
            reconnect.Attempt,
            YoloVideoReconnectReason.None,
            TimeSpan.Zero));
    }

    private bool ReadAttempt(
        FfmpegAttempt attempt,
        CancellationToken callerToken)
    {
        AvInterruptHandle interrupt = attempt.Interrupt;
        PublishActiveInterrupt(interrupt);
        try
        {
            // Disposal signals _activeInterrupt directly. The caller and the
            // per-read timer can independently interrupt a blocking native read.
            _readTimeout.CancelAfter(_options.ReadTimeout);
            using var callerRegistration = callerToken.UnsafeRegister(
                static state => ((AvInterruptHandle)state!).Interrupt(), interrupt);
            using var timeoutRegistration = _readTimeout.Token.UnsafeRegister(
                static state => ((AvInterruptHandle)state!).Interrupt(), interrupt);
            return ReadCore(attempt, callerToken, _readTimeout.Token);
        }
        finally
        {
            // Registrations have been drained. Reuse only an unexpired timer,
            // so a late callback cannot cancel the next read after reconnect.
            if (!_readTimeout.TryReset())
            {
                _readTimeout.Dispose();
                _readTimeout = new CancellationTokenSource();
            }
            interrupt.Reset();
            ClearActiveInterrupt(interrupt);
        }
    }

    private bool ReadCore(
        FfmpegAttempt attempt,
        CancellationToken callerToken,
        CancellationToken interruptToken)
    {
        callerToken.ThrowIfCancellationRequested();
        ThrowReadInterruption(0, callerToken, interruptToken);
        if (attempt.EndOfStreamEmitted)
            return false;
        long decodeStarted = _phaseObserver is null
            ? 0
            : Stopwatch.GetTimestamp();

        while (true)
        {
            ThrowReadInterruption(0, callerToken, interruptToken);
            int receiveStatus = AvCodecNative.ReceiveFrame(
                attempt.CodecContext, attempt.Frame);
            if (receiveStatus == 0)
            {
                try
                {
                    ThrowReadInterruption(ErrorExit, callerToken, interruptToken);
                    if (_phaseObserver is IFfmpegVideoPhaseObserver observer)
                        observer.DecodeCompleted(
                            checked(_sequenceNumber + 1),
                            Stopwatch.GetElapsedTime(decodeStarted).Ticks);
                    return true;
                }
                catch
                {
                    AvUtilNative.UnrefFrame(attempt.Frame);
                    throw;
                }
            }
            if (receiveStatus == AvErrorEof)
            {
                EnsureCompleteEof(attempt);
                if (_rtspOptions is not null)
                    throw new RtspEndOfStream(AvErrorEof);
                attempt.EndOfStreamEmitted = true;
                return false;
            }
            if (receiveStatus != Eagain)
                throw ReceiveCancellationOrError(
                    receiveStatus, callerToken, interruptToken);

            if (attempt.PacketNeedsSend)
            {
                int sendStatus = AvCodecNative.SendPacket(
                    attempt.CodecContext, attempt.Packet.DangerousGetHandle());
                if (sendStatus == 0)
                {
                    attempt.PacketNeedsSend = false;
                    AvCodecNative.UnrefPacket(attempt.Packet);
                    continue;
                }
                if (sendStatus == Eagain)
                    continue;
                if (sendStatus == AvErrorEof)
                {
                    attempt.PacketNeedsSend = false;
                    AvCodecNative.UnrefPacket(attempt.Packet);
                    continue;
                }
                throw ReceiveCancellationOrError(
                    sendStatus, callerToken, interruptToken);
            }

            if (attempt.FlushPending)
            {
                int flushStatus = AvCodecNative.SendPacket(attempt.CodecContext, 0);
                if (flushStatus == 0 || flushStatus == AvErrorEof)
                {
                    attempt.FlushPending = false;
                    attempt.DecoderFlushed = true;
                    continue;
                }
                if (flushStatus == Eagain)
                    continue;
                throw ReceiveCancellationOrError(
                    flushStatus, callerToken, interruptToken);
            }

            if (!attempt.DemuxEnded)
            {
                if (_rtspUrlBytes is not null)
                    VerifyFormatUrl(attempt.FormatContext, _rtspUrlBytes);
                Volatile.Read(ref beforeReadFrameTestHook)?.Invoke();
                int readStatus = AvFormatNative.ReadFrame(
                    attempt.FormatContext, attempt.Packet);
                if (_rtspUrlBytes is not null)
                    VerifyFormatUrl(attempt.FormatContext, _rtspUrlBytes);
                if (readStatus == 0)
                {
                    unsafe
                    {
                        AvPacket packet = *(AvPacket*)attempt.Packet.DangerousGetHandle();
                        if ((packet.Flags & FfmpegAbiConstants.AvPacketFlagCorrupt) != 0)
                            throw DecodeError(0);
                        if (packet.StreamIndex != attempt.StreamIndex)
                        {
                            AvCodecNative.UnrefPacket(attempt.Packet);
                            continue;
                        }
                    }
                    attempt.PacketNeedsSend = true;
                    continue;
                }
                if (readStatus == AvErrorEof)
                {
                    attempt.DemuxEnded = true;
                    attempt.FlushPending = true;
                    continue;
                }
                throw ReceiveCancellationOrError(
                    readStatus, callerToken, interruptToken, demux: true);
            }

            throw DecodeError(0);
        }
    }

    private unsafe YoloVideoFrameInfo DescribeFrame(FfmpegAttempt attempt)
    {
        // BeginRead keeps the entire attempt alive until CompleteRead, including
        // any asynchronous wait for RGB capacity.
        AvFrame* frame = (AvFrame*)attempt.Frame.DangerousGetHandle();
        attempt.Converter.ValidateFrame(frame);
        long raw = !FfmpegPts.IsNoTimestamp(frame->BestEffortTimestamp)
            ? frame->BestEffortTimestamp
            : frame->Pts;
        FfmpegPtsResult? pts = attempt.ConvertTimestamp(raw);
        if (!FfmpegPts.IsNoTimestamp(raw))
            attempt.LastDecodedEndTimestamp = checked(raw + Math.Max(1, frame->Duration));
        YoloVideoTimestamp? timestamp = pts is null ? null : new YoloVideoTimestamp(
            pts.RawValue, pts.EpochValue, pts.TimeBaseNumerator, pts.TimeBaseDenominator);
        return new YoloVideoFrameInfo(
            checked(_sequenceNumber + 1), _connectionEpoch, timestamp, 0, Info.Geometry);
    }

    private static void EnsureCompleteEof(FfmpegAttempt attempt)
    {
        if (!attempt.DecoderFlushed || !attempt.DemuxEnded)
            throw DecodeError(0);
        if (attempt.ExpectedEndTimestamp is long expectedEnd &&
            (attempt.LastDecodedEndTimestamp is not long decodedEnd || decodedEnd < expectedEnd))
        {
            throw FormatError(AvErrorEof);
        }
    }

    internal void BeginRead(CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        lock (_gate)
        {
            if (_disposeRequested)
                throw new ObjectDisposedException(nameof(FfmpegVideoSource));
            if (_readActive)
                throw new InvalidOperationException(
                    "Only one FFmpeg video read may be active at a time.");
            _readActive = true;
        }
    }

    internal void CompleteRead()
    {
        TaskCompletionSource? completion;
        lock (_gate)
        {
            _readActive = false;
            completion = _activeReadCompletion;
            _activeReadCompletion = null;
        }
        completion?.TrySetResult();
    }

    private void PublishActiveInterrupt(AvInterruptHandle interrupt)
    {
        lock (_gate)
        {
            if (!_readActive || _activeInterrupt is not null)
                throw InvalidState();
            _activeInterrupt = interrupt;
            if (_disposeRequested)
                interrupt.Interrupt();
        }
    }

    private void ClearActiveInterrupt(AvInterruptHandle interrupt)
    {
        lock (_gate)
        {
            if (_activeInterrupt is not null &&
                ReferenceEquals(_activeInterrupt, interrupt))
            {
                _activeInterrupt = null;
            }
        }
    }

    private YoloVideoReadResult ScheduleReconnect(
        int nativeStatus,
        YoloVideoReconnectReason reason)
    {
        if (_rtspOptions is null || _reconnectPolicy is null)
            throw FfmpegErrors.Demux(nativeStatus);
        if (_reconnectAttempt == int.MaxValue)
            throw FfmpegErrors.ReconnectAttemptsExceeded(nativeStatus);
        int attempt = _reconnectAttempt + 1;
        if (attempt > _rtspOptions.MaximumReconnectAttempts)
            throw FfmpegErrors.ReconnectAttemptsExceeded(nativeStatus);
        _reconnectAttempt = attempt;
        TimeSpan delay = _reconnectPolicy.GetDelay(attempt);
        _pendingReconnect = new PendingReconnect(
            attempt, reason, delay, nativeStatus);
        return YoloVideoReadResult.FromTransition(new YoloVideoSourceTransition(
            YoloVideoReadKind.Reconnecting,
            _connectionEpoch,
            attempt,
            reason,
            delay));
    }

    private async Task CompleteDisposeAsync(Task activeRead)
    {
        await activeRead.ConfigureAwait(false);
        FfmpegAttempt? attempt = _attempt;
        _attempt = null;
        _pendingReconnect = null;
        try
        {
            attempt?.Dispose();
        }
        finally
        {
            _readTimeout.Dispose();
            _disposeCancellation.Dispose();
        }
    }

    private FfmpegVideoException ReceiveCancellationOrError(
        int status,
        CancellationToken cancellationToken,
        CancellationToken interruptToken,
        bool demux = false)
    {
        cancellationToken.ThrowIfCancellationRequested();
        ThrowIfDisposed();
        if (interruptToken.IsCancellationRequested)
            return Timeout(status);
        return demux ? FfmpegErrors.Demux(status) : DecodeError(status);
    }

    private void ThrowReadInterruption(
        int status,
        CancellationToken callerToken,
        CancellationToken interruptToken)
    {
        callerToken.ThrowIfCancellationRequested();
        ThrowIfDisposed();
        if (interruptToken.IsCancellationRequested)
            throw Timeout(status);
    }

    private void ThrowIfDisposed()
    {
        lock (_gate)
        {
            if (_disposeRequested)
                throw new ObjectDisposedException(nameof(FfmpegVideoSource));
        }
    }

    private static unsafe void ThrowCancellationOrError(
        int status,
        CancellationToken cancellationToken,
        bool timedOut,
        Func<int, FfmpegVideoException> failure)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (timedOut)
            throw Timeout(status);
        throw failure(status);
    }

    private static unsafe AvFormatContext* GetContext(
        AvFormatContextHandle handle)
    {
        if (handle.IsInvalid)
            throw AbiMismatch();
        return (AvFormatContext*)handle.DangerousGetHandle();
    }

    private static FfmpegVideoException InvalidArgument() =>
        new(0, YoloVideoSourceError.InvalidArgument, false);

    private static FfmpegVideoException AbiMismatch() =>
        new(0, YoloVideoSourceError.AbiMismatch, false);

    private static FfmpegVideoException InvalidState() =>
        new(0, YoloVideoSourceError.InvalidState, false);

    private static FfmpegVideoException IoError(int status) =>
        new(status, YoloVideoSourceError.IoError, false);

    private static FfmpegVideoException Timeout(int status) =>
        new(status, YoloVideoSourceError.Timeout, true);

    private static FfmpegVideoException Unsupported(int status) =>
        new(status, YoloVideoSourceError.Unsupported, false);

    private static FfmpegVideoException UnsupportedFormatChange() =>
        new(0, YoloVideoSourceError.UnsupportedFormatChange, false);

    private static FfmpegVideoException FormatError(int status) =>
        new(status, YoloVideoSourceError.FormatError, false);

    private static FfmpegVideoException DecodeError(int status) =>
        new(status, YoloVideoSourceError.DecodeError, false);

    private static FfmpegVideoException LimitExceeded(int status) =>
        new(status, YoloVideoSourceError.LimitExceeded, false);

    private sealed class FfmpegAttempt : IDisposable
    {
        private readonly FfmpegPts? _fileClock;
        private readonly FfmpegRtspClock? _rtspClock;
        private bool _disposed;

        internal FfmpegAttempt(
            AvFormatContextHandle formatContext,
            AvCodecContextHandle codecContext,
            AvPacketHandle packet,
            AvFrameHandle frame,
            AvInterruptHandle interrupt,
            FfmpegFrameConverter converter,
            int streamIndex,
            AvCodecId codecId,
            AvRational timeBase,
            AvRational frameRate,
            long? expectedEndTimestamp,
            YoloVideoSourceInfo info,
            bool isRtsp)
        {
            FormatContext = formatContext;
            CodecContext = codecContext;
            Packet = packet;
            Frame = frame;
            Interrupt = interrupt;
            Converter = converter;
            StreamIndex = streamIndex;
            CodecId = codecId;
            TimeBaseNumerator = timeBase.Num;
            TimeBaseDenominator = timeBase.Den;
            FrameRate = frameRate;
            ExpectedEndTimestamp = expectedEndTimestamp;
            Info = info;
            _fileClock = isRtsp ? null : new FfmpegPts();
            _rtspClock = isRtsp ? new FfmpegRtspClock() : null;
        }

        internal AvFormatContextHandle FormatContext { get; }
        internal AvCodecContextHandle CodecContext { get; }
        internal AvPacketHandle Packet { get; }
        internal AvFrameHandle Frame { get; }
        internal AvInterruptHandle Interrupt { get; }
        internal FfmpegFrameConverter Converter { get; }
        internal int StreamIndex { get; }
        internal AvCodecId CodecId { get; }
        internal int TimeBaseNumerator { get; }
        internal int TimeBaseDenominator { get; }
        internal AvRational FrameRate { get; }
        internal long? ExpectedEndTimestamp { get; }
        internal YoloVideoSourceInfo Info { get; }
        internal bool PacketNeedsSend { get; set; }
        internal bool DemuxEnded { get; set; }
        internal bool FlushPending { get; set; }
        internal bool DecoderFlushed { get; set; }
        internal bool EndOfStreamEmitted { get; set; }
        internal long? LastDecodedEndTimestamp { get; set; }

        internal FfmpegPtsResult? ConvertTimestamp(long rawValue)
        {
            if (_rtspClock is not null)
                return _rtspClock.ConvertOrSynthesize(
                    rawValue,
                    TimeBaseNumerator,
                    TimeBaseDenominator,
                    FrameRate.Num,
                    FrameRate.Den);
            return _fileClock!.Convert(rawValue, TimeBaseNumerator, TimeBaseDenominator);
        }

        public void Dispose()
        {
            if (_disposed)
                return;
            _disposed = true;
            Converter.Dispose();
            Frame.Dispose();
            Packet.Dispose();
            CodecContext.Dispose();
            FormatContext.Dispose();
            Interrupt.Dispose();
        }
    }

    private readonly record struct SelectedStream(
        int Index,
        AvStream Stream,
        AvCodecParameters Parameters,
        int RotationDegrees);

    private sealed record PendingReconnect(
        int Attempt,
        YoloVideoReconnectReason Reason,
        TimeSpan Delay,
        int NativeStatus);

    private sealed class RtspEndOfStream(int nativeStatus) : Exception
    {
        internal int NativeStatus { get; } = nativeStatus;
    }

    internal readonly record struct FfmpegAttemptHandles(
        AvFormatContextHandle Format,
        AvCodecContextHandle Codec,
        AvPacketHandle Packet,
        AvFrameHandle Frame,
        AvInterruptHandle Interrupt);
}

internal interface IFfmpegVideoPhaseObserver
{
    void DecodeCompleted(long sequenceNumber, long elapsedTicks);

    void ConvertCompleted(long sequenceNumber, long elapsedTicks);
}
