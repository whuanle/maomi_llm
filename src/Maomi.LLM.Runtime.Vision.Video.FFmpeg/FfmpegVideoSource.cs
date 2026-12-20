using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

namespace Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;

public sealed class FfmpegVideoSource : IYoloVideoSource
{
    private const int Eagain = -11;
    private const int ErrorExit = -1414092869;
    private const int AvErrorEof = -541478725;
    private readonly object _gate = new();
    private readonly FfmpegVideoOptions _options;
    private readonly AvFormatContextHandle _formatContext;
    private readonly AvCodecContextHandle _codecContext;
    private readonly AvPacketHandle _packet;
    private readonly AvFrameHandle _frame;
    private readonly AvInterruptHandle _interrupt;
    private readonly FfmpegFrameConverter _converter;
    private readonly FfmpegPts _pts = new();
    private readonly int _streamIndex;
    private readonly int _timeBaseNumerator;
    private readonly int _timeBaseDenominator;
    private readonly long? _expectedEndTimestamp;
    private Task? _disposeTask;
    private TaskCompletionSource? _activeReadCompletion;
    private bool _connectedEmitted;
    private bool _readActive;
    private bool _packetNeedsSend;
    private bool _demuxEnded;
    private bool _flushPending;
    private bool _decoderFlushed;
    private bool _endOfStreamEmitted;
    private bool _disposeRequested;
    private long _sequenceNumber;
    private long? _lastDecodedEndTimestamp;

    private FfmpegVideoSource(
        FfmpegVideoOptions options,
        YoloVideoSourceInfo info,
        AvFormatContextHandle formatContext,
        AvCodecContextHandle codecContext,
        AvPacketHandle packet,
        AvFrameHandle frame,
        AvInterruptHandle interrupt,
        FfmpegFrameConverter converter,
        int streamIndex,
        AvRational timeBase,
        long? expectedEndTimestamp)
    {
        _options = options;
        Info = info;
        _formatContext = formatContext;
        _codecContext = codecContext;
        _packet = packet;
        _frame = frame;
        _interrupt = interrupt;
        _converter = converter;
        _streamIndex = streamIndex;
        _timeBaseNumerator = timeBase.Num;
        _timeBaseDenominator = timeBase.Den;
        _expectedEndTimestamp = expectedEndTimestamp;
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

    public ValueTask<YoloVideoReadResult> ReadAsync(
        CancellationToken cancellationToken = default)
    {
        BeginRead(cancellationToken);
        try
        {
            using var timeoutCancellation = CancellationTokenSource
                .CreateLinkedTokenSource(cancellationToken);
            timeoutCancellation.CancelAfter(_options.ReadTimeout);
            using CancellationTokenRegistration registration =
                timeoutCancellation.Token.Register(Interrupt);
            YoloVideoReadResult result = ReadCore(
                cancellationToken, timeoutCancellation.IsCancellationRequested,
                timeoutCancellation.Token);
            return ValueTask.FromResult(result);
        }
        catch (Exception error)
        {
            return ValueTask.FromException<YoloVideoReadResult>(error);
        }
        finally
        {
            _interrupt.Reset();
            CompleteRead();
        }
    }

    public ValueTask DisposeAsync()
    {
        lock (_gate)
        {
            if (_disposeTask is not null)
                return new ValueTask(_disposeTask);
            _disposeRequested = true;
            _interrupt.Interrupt();
            Task activeRead = _activeReadCompletion?.Task ?? Task.CompletedTask;
            _disposeTask = CompleteDisposeAsync(activeRead);
            return new ValueTask(_disposeTask);
        }
    }

    private static FfmpegVideoSource OpenFile(
        string path,
        FfmpegVideoOptions? options,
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
            formatContext = OpenFormat(fullPath, options, cancellationToken, interrupt);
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
            converter = new FfmpegFrameConverter(geometry, options.MaximumFrameBytes);

            var info = new YoloVideoSourceInfo(
                geometry.Geometry,
                geometry.Geometry.PixelExtentBytes,
                GetFrameRate(selected.Stream, selected.Parameters),
                GetDuration(formatContext, selected.Stream));
            long? expectedEnd = GetExpectedEnd(selected.Stream);
            var source = new FfmpegVideoSource(
                options,
                info,
                formatContext,
                codecContext,
                packet,
                frame,
                interrupt,
                converter,
                selected.Index,
                selected.Stream.TimeBase,
                expectedEnd);
            transferred = true;
            return source;
        }
        finally
        {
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
        AvInterruptHandle interrupt)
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
                    static code => DemuxError(code));
            if (context.IsInvalid)
                throw FormatError(0);
            cancellationToken.ThrowIfCancellationRequested();
            if (timeoutCancellation.IsCancellationRequested)
                throw Timeout(0);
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
    {
        AvRational rate = stream.AverageFrameRate;
        if (rate.Num <= 0 || rate.Den <= 0)
            rate = parameters.FrameRate;
        if (rate.Num <= 0 || rate.Den <= 0)
            return null;
        return (double)rate.Num / rate.Den;
    }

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

    private YoloVideoReadResult ReadCore(
        CancellationToken callerToken,
        bool timedOut,
        CancellationToken interruptToken)
    {
        callerToken.ThrowIfCancellationRequested();
        if (timedOut)
            throw Timeout(0);
        if (!_connectedEmitted)
        {
            _connectedEmitted = true;
            return YoloVideoReadResult.FromTransition(new YoloVideoSourceTransition(
                YoloVideoReadKind.Connected,
                0,
                0,
                YoloVideoReconnectReason.None,
                TimeSpan.Zero));
        }
        if (_endOfStreamEmitted)
            return YoloVideoReadResult.EndOfStream;

        while (true)
        {
            callerToken.ThrowIfCancellationRequested();
            if (interruptToken.IsCancellationRequested)
                throw Timeout(ErrorExit);

            int receiveStatus = AvCodecNative.ReceiveFrame(_codecContext, _frame);
            if (receiveStatus == 0)
            {
                YoloVideoFrame? converted = null;
                try
                {
                    converted = ConvertFrame(_frame);
                    callerToken.ThrowIfCancellationRequested();
                    if (interruptToken.IsCancellationRequested)
                        throw Timeout(ErrorExit);
                    return YoloVideoReadResult.FromFrame(converted);
                }
                catch
                {
                    converted?.Dispose();
                    throw;
                }
                finally
                {
                    AvUtilNative.UnrefFrame(_frame);
                }
            }
            if (receiveStatus == AvErrorEof)
            {
                EnsureCompleteEof();
                _endOfStreamEmitted = true;
                return YoloVideoReadResult.EndOfStream;
            }
            if (receiveStatus != Eagain)
                throw ReceiveCancellationOrError(
                    receiveStatus, callerToken, interruptToken);

            if (_packetNeedsSend)
            {
                int sendStatus = AvCodecNative.SendPacket(
                    _codecContext, _packet.DangerousGetHandle());
                if (sendStatus == 0)
                {
                    _packetNeedsSend = false;
                    AvCodecNative.UnrefPacket(_packet);
                    continue;
                }
                if (sendStatus == Eagain)
                    continue;
                if (sendStatus == AvErrorEof)
                {
                    _packetNeedsSend = false;
                    AvCodecNative.UnrefPacket(_packet);
                    continue;
                }
                throw ReceiveCancellationOrError(
                    sendStatus, callerToken, interruptToken);
            }

            if (_flushPending)
            {
                int flushStatus = AvCodecNative.SendPacket(_codecContext, 0);
                if (flushStatus == 0 || flushStatus == AvErrorEof)
                {
                    _flushPending = false;
                    _decoderFlushed = true;
                    continue;
                }
                if (flushStatus == Eagain)
                    continue;
                throw ReceiveCancellationOrError(
                    flushStatus, callerToken, interruptToken);
            }

            if (!_demuxEnded)
            {
                int readStatus = AvFormatNative.ReadFrame(_formatContext, _packet);
                if (readStatus == 0)
                {
                    unsafe
                    {
                        AvPacket packet = *(AvPacket*)_packet.DangerousGetHandle();
                        if ((packet.Flags & FfmpegAbiConstants.AvPacketFlagCorrupt) != 0)
                            throw DecodeError(0);
                        if (packet.StreamIndex != _streamIndex)
                        {
                            AvCodecNative.UnrefPacket(_packet);
                            continue;
                        }
                    }
                    _packetNeedsSend = true;
                    continue;
                }
                if (readStatus == AvErrorEof)
                {
                    _demuxEnded = true;
                    _flushPending = true;
                    continue;
                }
                throw ReceiveCancellationOrError(
                    readStatus, callerToken, interruptToken, demux: true);
            }

            throw DecodeError(0);
        }
    }

    private unsafe YoloVideoFrame ConvertFrame(AvFrameHandle frameHandle)
    {
        AvFrame frame = *(AvFrame*)frameHandle.DangerousGetHandle();
        long rawTimestamp = !FfmpegPts.IsNoTimestamp(frame.BestEffortTimestamp)
            ? frame.BestEffortTimestamp
            : frame.Pts;
        FfmpegPtsResult? timestamp = _pts.Convert(
            rawTimestamp,
            _timeBaseNumerator,
            _timeBaseDenominator);
        _sequenceNumber = checked(_sequenceNumber + 1);
        try
        {
            YoloVideoFrame converted = _converter.Convert(
                frameHandle, timestamp, _sequenceNumber);
            if (!FfmpegPts.IsNoTimestamp(rawTimestamp))
            {
                long duration = frame.Duration > 0 ? frame.Duration : 1;
                _lastDecodedEndTimestamp = checked(rawTimestamp + duration);
            }
            return converted;
        }
        catch
        {
            _sequenceNumber--;
            throw;
        }
    }

    private void EnsureCompleteEof()
    {
        if (!_decoderFlushed || !_demuxEnded)
            throw DecodeError(0);
        if (_expectedEndTimestamp is long expectedEnd &&
            (_lastDecodedEndTimestamp is not long decodedEnd || decodedEnd < expectedEnd))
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
            _activeReadCompletion = new TaskCompletionSource(
                TaskCreationOptions.RunContinuationsAsynchronously);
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

    private void Interrupt()
    {
        lock (_gate)
        {
            if (_disposeRequested || _readActive)
                _interrupt.Interrupt();
        }
    }

    private async Task CompleteDisposeAsync(Task activeRead)
    {
        await activeRead.ConfigureAwait(false);
        _converter.Dispose();
        _frame.Dispose();
        _packet.Dispose();
        _codecContext.Dispose();
        _formatContext.Dispose();
        _interrupt.Dispose();
    }

    private static FfmpegVideoException ReceiveCancellationOrError(
        int status,
        CancellationToken cancellationToken,
        CancellationToken interruptToken,
        bool demux = false)
    {
        if (cancellationToken.IsCancellationRequested)
            cancellationToken.ThrowIfCancellationRequested();
        if (interruptToken.IsCancellationRequested)
            return Timeout(status);
        return demux ? DemuxError(status) : DecodeError(status);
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

    private static FfmpegVideoException DemuxError(int status)
    {
        if (status is -2 or -5 or -13 or -16 or -28 or -30)
            return IoError(status);
        if (status == -12)
            return LimitExceeded(status);
        return FormatError(status);
    }

    private static FfmpegVideoException InvalidArgument() =>
        new(0, YoloVideoSourceError.InvalidArgument, false);

    private static FfmpegVideoException AbiMismatch() =>
        new(0, YoloVideoSourceError.AbiMismatch, false);

    private static FfmpegVideoException IoError(int status) =>
        new(status, YoloVideoSourceError.IoError, false);

    private static FfmpegVideoException Timeout(int status) =>
        new(status, YoloVideoSourceError.Timeout, true);

    private static FfmpegVideoException Unsupported(int status) =>
        new(status, YoloVideoSourceError.Unsupported, false);

    private static FfmpegVideoException FormatError(int status) =>
        new(status, YoloVideoSourceError.FormatError, false);

    private static FfmpegVideoException DecodeError(int status) =>
        new(status, YoloVideoSourceError.DecodeError, false);

    private static FfmpegVideoException LimitExceeded(int status) =>
        new(status, YoloVideoSourceError.LimitExceeded, false);

    private readonly record struct SelectedStream(
        int Index,
        AvStream Stream,
        AvCodecParameters Parameters,
        int RotationDegrees);
}
