using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

[assembly: DisableRuntimeMarshalling]

internal static unsafe class FfmpegAbiTests
{
    private const uint TestOpenSynthetic = 0x1;
    private const uint TestOpenFailure = 0x2;
    private const uint TestCloseFailure = 0x4;

    public static void Run()
    {
        CheckManagedLayouts();
        CheckStatusAndFlagValues();
        CheckProductionNativeContract();
        CheckOpenInputContract();
        CheckProbeRoundTrips();
        CheckPendingFrameContract();
        CheckPendingReleaseContract();
        CheckLifetimeContract();
        Console.WriteLine("PASS FFmpeg ABI v1 layouts, exports, and lifetime.");
    }

    private static void CheckManagedLayouts()
    {
        CheckLayout<MffDecoderOptions>(64, new("abi_version", 0),
            new("struct_size", 4), new("maximum_width", 8),
            new("maximum_height", 12), new("maximum_frame_bytes", 16),
            new("decoder_threads", 24), new("flags", 28),
            new("open_timeout_ms", 32), new("read_timeout_ms", 40),
            new("maximum_probe_bytes", 48), new("maximum_analyze_duration_ms", 56));
        CheckLayout<MffSourceInfo>(88, new("abi_version", 0),
            new("struct_size", 4), new("codec", 8), new("flags", 12),
            new("encoded_width", 16), new("encoded_height", 20),
            new("display_width", 24), new("display_height", 28),
            new("decoded_width", 32), new("decoded_height", 36),
            new("stride_bytes", 40), new("rotation_degrees", 44),
            new("sar_numerator", 48), new("sar_denominator", 52),
            new("time_base_numerator", 56), new("time_base_denominator", 60),
            new("duration_ticks", 64), new("nominal_fps_numerator", 72),
            new("nominal_fps_denominator", 76), new("frame_bytes", 80));
        CheckLayout<MffFrameInfo>(48, new("abi_version", 0),
            new("struct_size", 4), new("pts_raw", 8), new("pts_epoch", 16),
            new("flags", 24), new("decoded_width", 28),
            new("decoded_height", 32), new("stride_bytes", 36),
            new("pixel_bytes", 40));
        CheckLayout<MffBuildInfo>(288, new("abi_version", 0),
            new("struct_size", 4), new("shim_major", 8),
            new("shim_minor", 12), new("shim_patch", 16),
            new("reserved", 20), new("ffmpeg_version", 24),
            new("source_revision", 88), new("compiler_id", 152),
            new("build_profile_sha256", 216), new("flags", 284));
    }

    private static void CheckStatusAndFlagValues()
    {
        Check((int)MffStatus.Ok == 0, "MFF_OK value.");
        Check((int)MffStatus.EndOfStream == 1, "MFF_END_OF_STREAM value.");
        Check((int)MffStatus.BufferTooSmall == 2, "MFF_BUFFER_TOO_SMALL value.");
        Check((int)MffStatus.Cancelled == -1, "MFF_CANCELLED value.");
        Check((int)MffStatus.InvalidArgument == -2, "MFF_INVALID_ARGUMENT value.");
        Check((int)MffStatus.AbiMismatch == -3, "MFF_ABI_MISMATCH value.");
        Check((int)MffStatus.InvalidState == -4, "MFF_INVALID_STATE value.");
        Check((int)MffStatus.IoError == -5, "MFF_IO_ERROR value.");
        Check((int)MffStatus.AuthenticationError == -6,
            "MFF_AUTHENTICATION_ERROR value.");
        Check((int)MffStatus.Unsupported == -7, "MFF_UNSUPPORTED value.");
        Check((int)MffStatus.FormatError == -8, "MFF_FORMAT_ERROR value.");
        Check((int)MffStatus.DecodeError == -9, "MFF_DECODE_ERROR value.");
        Check((int)MffStatus.Timeout == -10, "MFF_TIMEOUT value.");
        Check((int)MffStatus.LimitExceeded == -11, "MFF_LIMIT_EXCEEDED value.");
        Check((int)MffStatus.InternalError == -12, "MFF_INTERNAL_ERROR value.");
        Check(FfmpegAbi.Version == 1, "ABI version.");
        Check((uint)MffOutputFlags.Upright == 0x1, "upright output flag.");
        Check((uint)MffOutputFlags.Rgb24 == 0x2, "RGB24 output flag.");
        Check((uint)MffOutputFlags.UprightDisplayRgb24 == 0x3,
            "combined output flag.");
        Check(MffCodecs.H264 == 1 && MffCodecs.Hevc == 2, "codec values.");
        Check((uint)MffSourceFlags.HasDuration == 0x1 &&
            (uint)MffSourceFlags.HasNominalFps == 0x2, "source flags.");
        Check((uint)MffFrameFlags.HasPts == 0x1 &&
            (uint)MffFrameFlags.IsKeyFrame == 0x2, "frame flags.");
        Check((uint)MffBuildFlags.LgplShared == 0x1 &&
            (uint)MffBuildFlags.NoPrograms == 0x2 &&
            (uint)MffBuildFlags.Reproducible == 0x4, "build flags.");
    }

    private static void CheckProductionNativeContract()
    {
        MffBuildInfo build;
        Check((MffStatus)FfmpegNativeMethods.GetBuildInfo(out build) == MffStatus.Ok,
            "mff_get_build_info succeeds.");
        Check(build.abi_version == 1 && build.struct_size == 288,
            "build ABI identity.");
        Check(build.shim_major == 1 && build.shim_minor == 0 && build.shim_patch == 0,
            "shim version.");
        Check(build.reserved == 0, "build reserved field.");
        Check(build.flags == 0x7, "all build profile flags.");
        Check(ReadFixedText(build.ffmpeg_version, 64) == "task4-no-ffmpeg",
            "FFmpeg build text.");
        Check(ReadFixedText(build.source_revision, 64) == "task4-working-tree",
            "source revision text.");
        Check(ReadFixedText(build.compiler_id, 64).Length > 0,
            "compiler identity text.");
        string hash = ReadFixedText(build.build_profile_sha256, 65);
        Check(hash.Length == 64 && hash.All(character => character == '0'),
            "bounded lowercase build profile hash.");
        byte* buildBytes = (byte*)&build;
        Check(buildBytes[281] == 0 && buildBytes[282] == 0 && buildBytes[283] == 0,
            "production BuildInfo padding.");

        MffDecoderOptions options = ValidOptions();
        MffDecoderOptions mismatch = options;
        mismatch.abi_version = 2;
        Check((MffStatus)FfmpegNativeMethods.Create(in mismatch, out IntPtr rawMismatch) ==
            MffStatus.AbiMismatch && rawMismatch == IntPtr.Zero,
            "ABI version mismatch rejects create.");
        mismatch = options;
        mismatch.struct_size = 63;
        Check((MffStatus)FfmpegNativeMethods.Create(in mismatch, out rawMismatch) ==
            MffStatus.AbiMismatch && rawMismatch == IntPtr.Zero,
            "struct size mismatch rejects create.");
        mismatch = options;
        mismatch.flags = 0x7;
        Check((MffStatus)FfmpegNativeMethods.Create(in mismatch, out rawMismatch) ==
            MffStatus.InvalidArgument && rawMismatch == IntPtr.Zero,
            "unknown output flags reject create.");

        Check((MffStatus)FfmpegNativeMethods.Create(in options, out IntPtr raw) ==
            MffStatus.Ok && raw != IntPtr.Zero, "valid create.");
        using FfmpegSafeHandle handle = new(raw);

        byte[] badUtf8 = [0x41, 0, 0x42];
        fixed (byte* bad = badUtf8)
        {
            Check((MffStatus)FfmpegNativeMethods.OpenFile(
                    handle, bad, (uint)badUtf8.Length, out _) ==
                MffStatus.InvalidArgument,
                "embedded NUL path rejects open.");
        }

        Check((MffStatus)FfmpegNativeMethods.LastError(
                handle, null, 0, out uint required, out uint written) ==
            MffStatus.BufferTooSmall,
            "last_error capacity query.");
        Check(required > 1 && written == 0, "last_error query accounting.");
        byte[] errorBuffer = Enumerable.Repeat((byte)0xa5, (int)required).ToArray();
        fixed (byte* shortDestination = errorBuffer)
        {
            Check((MffStatus)FfmpegNativeMethods.LastError(
                    handle, shortDestination, required - 1,
                    out uint shortRequired, out uint shortWritten) ==
                MffStatus.BufferTooSmall &&
                shortRequired == required && shortWritten == 0,
                "last_error short buffer status.");
            Check(errorBuffer.All(value => value == 0xa5),
                "last_error short buffer remains untouched.");
            Check((MffStatus)FfmpegNativeMethods.LastError(
                    handle, shortDestination, required,
                    out _, out uint completeWritten) == MffStatus.Ok &&
                completeWritten == required,
                "last_error complete write.");
            Check(ReadFixedText(shortDestination, (int)required) == "invalid UTF-8 input",
                "redacted native error text.");
        }

        byte[] path = Encoding.UTF8.GetBytes("abi-probe.mp4");
        fixed (byte* pathPointer = path)
        {
            Check((MffStatus)FfmpegNativeMethods.OpenFile(
                    handle, pathPointer, (uint)path.Length, out MffSourceInfo source) ==
                MffStatus.InvalidState && source.abi_version == 0,
                "failed first open makes the decoder one-shot.");
        }
    }

    private static void CheckOpenInputContract()
    {
        CheckRejectedProductionOpen(
            [0x80], "standalone UTF-8 continuation");
        CheckRejectedProductionOpen(
            [0xc2], "truncated UTF-8 sequence");
        CheckRejectedProductionOpen(
            [0xc0, 0x80], "overlong UTF-8 sequence");
        CheckRejectedProductionOpen(
            [0xed, 0xa0, 0x80], "UTF-8 surrogate");
        CheckRejectedProductionOpen(
            [0xf4, 0x90, 0x80, 0x80], "UTF-8 scalar above U+10FFFF");
        CheckRejectedProductionOpen(
            Enumerable.Repeat((byte)'a', 8193).ToArray(), "oversized UTF-8 input");

        using FfmpegSafeHandle handle = CreateProductionHandle();
        byte[] validPath = Encoding.UTF8.GetBytes("有效/clip-€.mp4");
        fixed (byte* validPathPointer = validPath)
        {
            Check((MffStatus)FfmpegNativeMethods.OpenFile(
                    handle, validPathPointer, (uint)validPath.Length,
                    out MffSourceInfo source) == MffStatus.Unsupported &&
                source.abi_version == 0,
                "valid UTF-8 reaches Task 4 production open and Partial.");
        }
    }

    private static void CheckProbeRoundTrips()
    {
        Check(FfmpegProbeNativeMethods.FillDecoderOptions(out MffDecoderOptions cOptions) == 1,
            "C fills DecoderOptions.");
        Check(cOptions.abi_version == 1 && cOptions.struct_size == 64 &&
            cOptions.maximum_width == -8192 && cOptions.maximum_height == 2160 &&
            cOptions.maximum_frame_bytes == ulong.MaxValue &&
            cOptions.decoder_threads == -64 && cOptions.flags == 0x3 &&
            cOptions.open_timeout_ms == 0x0102030405060708 &&
            cOptions.read_timeout_ms == 0x1112131415161718 &&
            cOptions.maximum_probe_bytes == 0x2122232425262728 &&
            cOptions.maximum_analyze_duration_ms == ulong.MaxValue - 5,
            "C to C# DecoderOptions sentinels.");
        MffDecoderOptions managedOptions = SentinelOptions();
        Check(FfmpegProbeNativeMethods.CheckDecoderOptions(in managedOptions) == 1,
            "C verifies managed DecoderOptions bytes.");

        Check(FfmpegProbeNativeMethods.FillSourceInfo(out MffSourceInfo cSource) == 1,
            "C fills SourceInfo.");
        Check(cSource.abi_version == 1 && cSource.struct_size == 88 &&
            cSource.codec == 2 && cSource.flags == 0x3 &&
            cSource.encoded_width == -4096 && cSource.encoded_height == 2160 &&
            cSource.display_width == 1920 && cSource.display_height == 1080 &&
            cSource.decoded_width == 960 && cSource.decoded_height == 540 &&
            cSource.stride_bytes == 2880 && cSource.rotation_degrees == -270 &&
            cSource.sar_numerator == -16 && cSource.sar_denominator == 9 &&
            cSource.time_base_numerator == 1001 &&
            cSource.time_base_denominator == 30000 &&
            cSource.duration_ticks == long.MinValue &&
            cSource.nominal_fps_numerator == -30000 &&
            cSource.nominal_fps_denominator == 1001 &&
            cSource.frame_bytes == ulong.MaxValue,
            "C to C# SourceInfo sentinels.");
        MffSourceInfo managedSource = SentinelSource();
        Check(FfmpegProbeNativeMethods.CheckSourceInfo(in managedSource) == 1,
            "C verifies managed SourceInfo bytes.");

        Check(FfmpegProbeNativeMethods.FillFrameInfo(out MffFrameInfo cFrame) == 1,
            "C fills FrameInfo.");
        Check(cFrame.abi_version == 1 && cFrame.struct_size == 48 &&
            cFrame.pts_raw == long.MinValue && cFrame.pts_epoch == -9876543210 &&
            cFrame.flags == 0x3 && cFrame.decoded_width == -320 &&
            cFrame.decoded_height == 180 && cFrame.stride_bytes == 1080 &&
            cFrame.pixel_bytes == ulong.MaxValue,
            "C to C# FrameInfo sentinels including negative PTS.");
        MffFrameInfo managedFrame = SentinelFrame();
        Check(FfmpegProbeNativeMethods.CheckFrameInfo(in managedFrame) == 1,
            "C verifies managed FrameInfo bytes.");

        Check(FfmpegProbeNativeMethods.FillBuildInfo(out MffBuildInfo cBuild) == 1,
            "C fills BuildInfo.");
        Check(cBuild.abi_version == 1 && cBuild.struct_size == 288 &&
            cBuild.shim_major == 0x01020304 &&
            cBuild.shim_minor == 0x05060708 &&
            cBuild.shim_patch == 0x090a0b0c && cBuild.reserved == 0 &&
            cBuild.flags == 0x7,
            "C to C# BuildInfo scalar sentinels.");
        CheckFixedText(cBuild.ffmpeg_version, 64, "probe-ffmpeg-€",
            "C to C# UTF-8 FFmpeg text.");
        CheckFixedText(cBuild.source_revision, 64, "probe-source-µ",
            "C to C# UTF-8 source text.");
        CheckFixedText(cBuild.compiler_id, 64, "probe-compiler",
            "C to C# compiler text.");
        CheckFixedText(cBuild.build_profile_sha256, 65,
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            "C to C# profile hash.");
        byte* cBuildBytes = (byte*)&cBuild;
        Check(cBuildBytes[281] == 0xa5 && cBuildBytes[282] == 0xb6 &&
            cBuildBytes[283] == 0xc7, "C to C# padding bytes.");

        MffBuildInfo managedBuild = SentinelBuild();
        Check(FfmpegProbeNativeMethods.CheckBuildInfo(in managedBuild) == 1,
            "C verifies managed BuildInfo bytes and padding.");
    }

    private static void CheckPendingFrameContract()
    {
        FfmpegProbeNativeMethods.ResetCounters();
        using FfmpegSafeHandle handle = CreateProbeHandle(TestOpenSynthetic);
        Check(OpenProbe(handle) == MffStatus.Ok, "synthetic native open.");

        byte[] destination = Enumerable.Repeat((byte)0xcc, 6).ToArray();
        fixed (byte* pixels = destination)
        {
            Check((MffStatus)FfmpegProbeNativeMethods.ReadRgb24(
                    handle, pixels, 2, out MffFrameInfo firstShort) ==
                MffStatus.BufferTooSmall && firstShort.pixel_bytes == 6 &&
                firstShort.pts_raw == -17 && firstShort.pts_epoch == -9,
                "first short read writes size and preserves pending frame.");
            Check(destination.All(value => value == 0xcc),
                "short read writes no partial pixels.");
            Check(FfmpegProbeNativeMethods.GetPending(handle.DangerousGetHandle()) == 1,
                "frame remains pending after a short read.");

            Check((MffStatus)FfmpegProbeNativeMethods.ReadRgb24(
                    handle, pixels, 6, out MffFrameInfo firstFull) == MffStatus.Ok &&
                firstFull.pts_raw == -17 && firstFull.pts_epoch == -9,
                "same-destination sufficient read completes first frame.");
            Check(destination.SequenceEqual(
                    new byte[] { 0x11, 0x12, 0x13, 0x21, 0x22, 0x23 }),
                "pending copy is exact.");
            Check(FfmpegProbeNativeMethods.GetPending(handle.DangerousGetHandle()) == 0,
                "sufficient read advances exactly once.");

            destination.AsSpan().Fill(0xcc);
            Check((MffStatus)FfmpegProbeNativeMethods.ReadRgb24(
                    handle, pixels, 5, out MffFrameInfo secondShort) ==
                MffStatus.BufferTooSmall && secondShort.pts_raw == 23 &&
                secondShort.pts_epoch == 31 && secondShort.pixel_bytes == 6,
                "next short read targets the second frame.");
            Check(destination.All(value => value == 0xcc),
                "second short read writes no pixels.");
            Check((MffStatus)FfmpegProbeNativeMethods.ReadRgb24(
                    handle, pixels, 6, out MffFrameInfo secondFull) == MffStatus.Ok &&
                secondFull.pts_raw == 23 && secondFull.flags == 0x1,
                "second pending frame completes.");
            Check(destination.SequenceEqual(
                    new byte[] { 0x31, 0x32, 0x33, 0x41, 0x42, 0x43 }),
                "second exact frame bytes.");
            Check((MffStatus)FfmpegProbeNativeMethods.ReadRgb24(
                    handle, pixels, 2, out _) == MffStatus.EndOfStream,
                "synthetic source ends after exactly two frames.");
        }
    }

    private static void CheckPendingReleaseContract()
    {
        FfmpegProbeNativeMethods.ResetCounters();
        {
            using FfmpegSafeHandle handle = CreateProbeHandle(TestOpenSynthetic);
            Check(OpenProbe(handle) == MffStatus.Ok, "cancel probe opens.");
            byte[] shortDestination = new byte[2];
            fixed (byte* pixels = shortDestination)
            {
                Check((MffStatus)FfmpegProbeNativeMethods.ReadRgb24(
                        handle, pixels, 2, out _) == MffStatus.BufferTooSmall,
                    "cancel probe creates pending frame.");
            }
            Check(FfmpegProbeNativeMethods.GetPending(handle.DangerousGetHandle()) == 1,
                "pending before cancel.");
            Check((MffStatus)FfmpegProbeNativeMethods.Cancel(handle) == MffStatus.Ok,
                "cancel succeeds.");
            Check(FfmpegProbeNativeMethods.GetPending(handle.DangerousGetHandle()) == 0,
                "cancel releases pending frame.");
            fixed (byte* pixels = shortDestination)
            {
                Check((MffStatus)FfmpegProbeNativeMethods.ReadRgb24(
                        handle, pixels, 2, out _) == MffStatus.Cancelled,
                    "cancelled handle never reads another frame.");
            }
        }
        ProbeCounters cancelled = GetCounters();
        Check(cancelled.PendingReleases == 1 && cancelled.DestroySuccesses == 1,
            "cancel release and destroy accounting.");

        FfmpegProbeNativeMethods.ResetCounters();
        {
            using FfmpegSafeHandle handle = CreateProbeHandle(TestOpenSynthetic);
            Check(OpenProbe(handle) == MffStatus.Ok, "active cancel probe opens.");
            byte[] shortDestination = new byte[2];
            fixed (byte* pixels = shortDestination)
            {
                Check((MffStatus)FfmpegProbeNativeMethods.ReadRgb24(
                        handle, pixels, 2, out _) == MffStatus.BufferTooSmall,
                    "active cancel probe creates pending frame.");
            }

            IntPtr raw = handle.DangerousGetHandle();
            Check(FfmpegProbeNativeMethods.EnterActive(raw) == (int)MffStatus.Ok,
                "active cancel test enters native operation.");
            Check((MffStatus)FfmpegProbeNativeMethods.Cancel(handle) == MffStatus.Ok,
                "cancel succeeds during an active operation.");
            Check(FfmpegProbeNativeMethods.GetPending(raw) == 1,
                "active cancel does not race pending-frame state.");
            Check((MffStatus)FfmpegProbeNativeMethods.LastError(
                    handle, null, 0, out uint activeRequired,
                    out uint activeWritten) == MffStatus.InvalidState &&
                activeRequired == 0 && activeWritten == 0,
                "diagnostic access rejects a concurrent active operation.");
            Check(FfmpegProbeNativeMethods.LeaveActive(raw) == (int)MffStatus.Ok,
                "active cancel test leaves native operation.");
            Check(ReadProbeLastError(handle) == "buffer too small",
                "active cancel leaves operation-owned diagnostics untouched.");

            fixed (byte* pixels = shortDestination)
            {
                Check((MffStatus)FfmpegProbeNativeMethods.ReadRgb24(
                        handle, pixels, 2, out _) == MffStatus.Cancelled,
                    "cancelled handle observes terminal cancellation.");
            }
            Check(FfmpegProbeNativeMethods.GetPending(raw) == 0,
                "terminal read releases active-cancel pending state.");
        }
        ProbeCounters activeCancelled = GetCounters();
        Check(activeCancelled.PendingReleases == 1 &&
            activeCancelled.DestroySuccesses == 1,
            "active cancel waits for gated operation cleanup.");

        FfmpegProbeNativeMethods.ResetCounters();
        {
            using FfmpegSafeHandle handle = CreateProbeHandle(TestOpenSynthetic);
            Check(OpenProbe(handle) == MffStatus.Ok, "close probe opens.");
            byte[] shortDestination = new byte[2];
            fixed (byte* pixels = shortDestination)
            {
                Check((MffStatus)FfmpegProbeNativeMethods.ReadRgb24(
                        handle, pixels, 2, out _) == MffStatus.BufferTooSmall,
                    "close probe creates pending frame.");
            }
            Check(handle.CloseAndLatchClosed() == (int)MffStatus.Ok &&
                handle.NativeClosed, "explicit close latches Closed.");
            Check(FfmpegProbeNativeMethods.GetPending(handle.DangerousGetHandle()) == 0 &&
                FfmpegProbeNativeMethods.GetState(handle.DangerousGetHandle()) == 3,
                "close releases pending frame and latches Closed.");
        }
        ProbeCounters closed = GetCounters();
        Check(closed.PendingReleases == 1 && closed.CloseAttempts == 1 &&
            closed.CloseSuccesses == 1 && closed.DestroySuccesses == 1,
            "explicit close is not repeated by ReleaseHandle.");
    }

    private static void CheckLifetimeContract()
    {
        CheckFinalizerPath(FinalizerPath.Created, 0, "Created");
        CheckFinalizerPath(FinalizerPath.Opened, TestOpenSynthetic, "Opened");
        CheckFinalizerPath(FinalizerPath.Partial, TestOpenFailure, "Partial");
        CheckFinalizerPath(FinalizerPath.Created, TestCloseFailure, "close failure");
        CheckExplicitCloseFailure();
        CheckClosedIsIdempotent();
        CheckDestroyRejectsNonClosed(FinalizerPath.Created, 0);
        CheckDestroyRejectsNonClosed(FinalizerPath.Opened, TestOpenSynthetic);
        CheckDestroyRejectsNonClosed(FinalizerPath.Partial, TestOpenFailure);
        CheckActiveControlRejectsWithoutDestroy();
    }

    private static void CheckFinalizerPath(
        FinalizerPath path, uint scenario, string description)
    {
        FfmpegProbeNativeMethods.ResetCounters();
        Stopwatch stopwatch = Stopwatch.StartNew();
        WeakReference weak = CreateFinalizerTarget(path, scenario);
        GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, blocking: true, compacting: true);
        GC.WaitForPendingFinalizers();
        GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, blocking: true, compacting: true);
        stopwatch.Stop();
        Check(!weak.IsAlive, description + " SafeHandle finalizer ran.");
        Check(stopwatch.Elapsed < TimeSpan.FromMilliseconds(500),
            description + " finalizer is non-blocking under 500 ms.");

        ProbeCounters counters = GetCounters();
        Check(counters.CloseAttempts == 1 && counters.CloseSuccesses == 1 &&
            counters.CloseRejections == 0 && counters.DestroyAttempts == 1 &&
            counters.DestroySuccesses == 1 && counters.DestroyRejections == 0 &&
            counters.CloseSequence < counters.DestroySequence,
            description + " closes once before one destroy.");
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static WeakReference CreateFinalizerTarget(FinalizerPath path, uint scenario)
    {
        FfmpegSafeHandle handle = CreateProbeHandle(scenario);
        if (path == FinalizerPath.Opened)
            Check(OpenProbe(handle) == MffStatus.Ok, "finalizer Opened setup.");
        else if (path == FinalizerPath.Partial)
            Check(OpenProbe(handle) == MffStatus.Unsupported, "finalizer Partial setup.");
        return new WeakReference(handle);
    }

    private static void CheckExplicitCloseFailure()
    {
        FfmpegProbeNativeMethods.ResetCounters();
        {
            using FfmpegSafeHandle handle = CreateProbeHandle(TestCloseFailure);
            Check(handle.CloseAndLatchClosed() == (int)MffStatus.InternalError &&
                handle.NativeClosed && handle.LastCloseStatus == MffStatus.InternalError,
                "internal close failure still latches Closed.");
        }
        ProbeCounters counters = GetCounters();
        Check(counters.CloseAttempts == 1 && counters.DestroySuccesses == 1 &&
            counters.CloseSequence < counters.DestroySequence,
            "closed close-failure handle is destroyed.");
    }

    private static void CheckClosedIsIdempotent()
    {
        FfmpegProbeNativeMethods.ResetCounters();
        {
            using FfmpegSafeHandle handle = CreateProbeHandle(TestOpenSynthetic);
            Check(OpenProbe(handle) == MffStatus.Ok, "idempotent close setup.");
            Check(handle.CloseAndLatchClosed() == (int)MffStatus.Ok,
                "first close succeeds.");
            Check(handle.CloseAndLatchClosed() == (int)MffStatus.Ok,
                "second close succeeds idempotently.");
        }
        ProbeCounters counters = GetCounters();
        Check(counters.CloseAttempts == 2 && counters.CloseRejections == 0 &&
            counters.DestroySuccesses == 1,
            "Closed close remains idempotent and destroys once.");
    }

    private static void CheckDestroyRejectsNonClosed(FinalizerPath path, uint scenario)
    {
        FfmpegProbeNativeMethods.ResetCounters();
        using FfmpegSafeHandle handle = CreateProbeHandle(scenario);
        if (path == FinalizerPath.Opened)
            Check(OpenProbe(handle) == MffStatus.Ok, "Opened reject setup.");
        else if (path == FinalizerPath.Partial)
            Check(OpenProbe(handle) == MffStatus.Unsupported, "Partial reject setup.");

        IntPtr raw = handle.DangerousGetHandle();
        uint state = FfmpegProbeNativeMethods.GetState(raw);
        FfmpegProbeNativeMethods.Destroy(raw);
        Check(FfmpegProbeNativeMethods.GetState(raw) == state,
            path + " destroy misuse preserves state.");
        ProbeCounters rejected = GetCounters();
        Check(rejected.DestroyAttempts == 1 && rejected.DestroyRejections == 1 &&
            rejected.DestroySuccesses == 0,
            path + " is not destroyed.");
    }

    private static void CheckActiveControlRejectsWithoutDestroy()
    {
        FfmpegProbeNativeMethods.ResetCounters();
        FfmpegSafeHandle handle = CreateProbeHandle(TestOpenSynthetic);
        Check(OpenProbe(handle) == MffStatus.Ok, "active state setup.");
        IntPtr raw = handle.DangerousGetHandle();
        Check(FfmpegProbeNativeMethods.EnterActive(raw) == (int)MffStatus.Ok,
            "test enters active operation.");
        uint state = FfmpegProbeNativeMethods.GetState(raw);
        Check(FfmpegProbeNativeMethods.Close(raw) == (int)MffStatus.InvalidState,
            "close rejects an active operation.");
        FfmpegProbeNativeMethods.Destroy(raw);
        Check(FfmpegProbeNativeMethods.GetState(raw) == state,
            "invalid close/destroy preserve active state.");
        ProbeCounters active = GetCounters();
        Check(active.CloseAttempts == 1 && active.CloseRejections == 1 &&
            active.DestroyAttempts == 1 && active.DestroyRejections == 1 &&
            active.DestroySuccesses == 0,
            "active call is neither closed nor destroyed.");

        handle.Dispose();
        Check(handle.LastCloseStatus == MffStatus.InvalidState,
            "invalid ReleaseHandle close remains observable.");
        ProbeCounters released = GetCounters();
        Check(released.CloseAttempts == 2 && released.CloseRejections == 2 &&
            released.DestroySuccesses == 0,
            "ReleaseHandle skips destroy after invalid close.");
        Check(FfmpegProbeNativeMethods.LeaveActive(raw) == (int)MffStatus.Ok,
            "test leaves active operation.");
        Check(FfmpegProbeNativeMethods.Close(raw) == (int)MffStatus.Ok,
            "cleanup closes invalid ReleaseHandle native state.");
        FfmpegProbeNativeMethods.Destroy(raw);
        ProbeCounters cleanup = GetCounters();
        Check(cleanup.DestroySuccesses == 1, "manual recovery destroys Closed state once.");
    }

    private static MffDecoderOptions ValidOptions() => new()
    {
        abi_version = FfmpegAbi.Version,
        struct_size = (uint)Marshal.SizeOf<MffDecoderOptions>(),
        maximum_width = 4096,
        maximum_height = 2160,
        maximum_frame_bytes = 16u * 1024u * 1024u,
        decoder_threads = 4,
        flags = (uint)MffOutputFlags.UprightDisplayRgb24,
        open_timeout_ms = 30_000,
        read_timeout_ms = 30_000,
        maximum_probe_bytes = 8u * 1024u * 1024u,
        maximum_analyze_duration_ms = 10_000,
    };

    private static MffDecoderOptions SentinelOptions() => new()
    {
        abi_version = 1,
        struct_size = 64,
        maximum_width = -8192,
        maximum_height = 2160,
        maximum_frame_bytes = ulong.MaxValue,
        decoder_threads = -64,
        flags = 0x3,
        open_timeout_ms = 0x0102030405060708,
        read_timeout_ms = 0x1112131415161718,
        maximum_probe_bytes = 0x2122232425262728,
        maximum_analyze_duration_ms = ulong.MaxValue - 5,
    };

    private static MffSourceInfo SentinelSource() => new()
    {
        abi_version = 1,
        struct_size = 88,
        codec = 2,
        flags = 0x3,
        encoded_width = -4096,
        encoded_height = 2160,
        display_width = 1920,
        display_height = 1080,
        decoded_width = 960,
        decoded_height = 540,
        stride_bytes = 2880,
        rotation_degrees = -270,
        sar_numerator = -16,
        sar_denominator = 9,
        time_base_numerator = 1001,
        time_base_denominator = 30000,
        duration_ticks = long.MinValue,
        nominal_fps_numerator = -30000,
        nominal_fps_denominator = 1001,
        frame_bytes = ulong.MaxValue,
    };

    private static MffFrameInfo SentinelFrame() => new()
    {
        abi_version = 1,
        struct_size = 48,
        pts_raw = long.MinValue,
        pts_epoch = -9876543210,
        flags = 0x3,
        decoded_width = -320,
        decoded_height = 180,
        stride_bytes = 1080,
        pixel_bytes = ulong.MaxValue,
    };

    private static MffBuildInfo SentinelBuild()
    {
        MffBuildInfo value = new()
        {
            abi_version = 1,
            struct_size = 288,
            shim_major = 0x01020304,
            shim_minor = 0x05060708,
            shim_patch = 0x090a0b0c,
            reserved = 0,
            flags = 0x7,
        };
        WriteFixedText(value.ffmpeg_version, 64, "probe-ffmpeg-€");
        WriteFixedText(value.source_revision, 64, "probe-source-µ");
        WriteFixedText(value.compiler_id, 64, "probe-compiler");
        WriteFixedText(value.build_profile_sha256, 65,
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef");
        byte* bytes = (byte*)&value;
        bytes[281] = 0xa5;
        bytes[282] = 0xb6;
        bytes[283] = 0xc7;
        return value;
    }

    private static FfmpegSafeHandle CreateProbeHandle(uint scenario)
    {
        MffDecoderOptions options = ValidOptions();
        int status = FfmpegProbeNativeMethods.Create(in options, out IntPtr raw);
        Check((MffStatus)status == MffStatus.Ok && raw != IntPtr.Zero,
            "probe decoder create.");
        FfmpegSafeHandle handle = new(
            raw, FfmpegProbeNativeMethods.Close, FfmpegProbeNativeMethods.Destroy);
        if (scenario != 0)
        {
            Check(FfmpegProbeNativeMethods.Configure(raw, scenario) == (int)MffStatus.Ok,
                "probe scenario configuration.");
        }
        return handle;
    }

    private static FfmpegSafeHandle CreateProductionHandle()
    {
        MffDecoderOptions options = ValidOptions();
        Check((MffStatus)FfmpegNativeMethods.Create(in options, out IntPtr raw) ==
                MffStatus.Ok && raw != IntPtr.Zero,
            "production decoder create.");
        return new FfmpegSafeHandle(raw);
    }

    private static void CheckRejectedProductionOpen(byte[] value, string description)
    {
        using FfmpegSafeHandle handle = CreateProductionHandle();
        fixed (byte* valuePointer = value)
        {
            Check((MffStatus)FfmpegNativeMethods.OpenFile(
                    handle, valuePointer, (uint)value.Length,
                    out MffSourceInfo rejected) == MffStatus.InvalidArgument &&
                rejected.abi_version == 0 && rejected.struct_size == 0,
                description + " rejects open and zeroes output.");

            Check((MffStatus)FfmpegNativeMethods.OpenFile(
                    handle, valuePointer, (uint)value.Length,
                    out MffSourceInfo repeated) == MffStatus.InvalidState &&
                repeated.abi_version == 0 && repeated.struct_size == 0,
                description + " cannot retry the first open.");
        }
    }

    private static MffStatus OpenProbe(FfmpegSafeHandle handle)
    {
        byte[] path = Encoding.UTF8.GetBytes("abi-probe.mp4");
        fixed (byte* pathPointer = path)
        {
            return (MffStatus)FfmpegProbeNativeMethods.OpenFile(
                handle, pathPointer, (uint)path.Length, out _);
        }
    }

    private static ProbeCounters GetCounters()
    {
        FfmpegProbeNativeMethods.GetCounters(
            out uint closeAttempts, out uint closeSuccesses, out uint closeRejections,
            out uint destroyAttempts, out uint destroySuccesses,
            out uint destroyRejections, out uint pendingReleases,
            out uint closeSequence, out uint destroySequence);
        return new(
            closeAttempts, closeSuccesses, closeRejections,
            destroyAttempts, destroySuccesses, destroyRejections,
            pendingReleases, closeSequence, destroySequence);
    }

    private static string ReadProbeLastError(FfmpegSafeHandle handle)
    {
        Check((MffStatus)FfmpegProbeNativeMethods.LastError(
                handle, null, 0, out uint required, out uint written) ==
            MffStatus.BufferTooSmall && required > 1 && written == 0,
            "probe last_error capacity query.");
        byte[] destination = new byte[(int)required];
        fixed (byte* destinationPointer = destination)
        {
            Check((MffStatus)FfmpegProbeNativeMethods.LastError(
                    handle, destinationPointer, required,
                    out uint completeRequired, out uint completeWritten) ==
                MffStatus.Ok && completeRequired == required &&
                completeWritten == required,
                "probe last_error complete read.");
            return Encoding.UTF8.GetString(
                new ReadOnlySpan<byte>(destinationPointer, (int)required - 1));
        }
    }

    private static string ReadFixedText(byte* value, int capacity)
    {
        int length = 0;
        while (length < capacity && value[length] != 0)
            length++;
        Check(length < capacity, "fixed UTF-8 text has a terminator.");
        return Encoding.UTF8.GetString(new ReadOnlySpan<byte>(value, length));
    }

    private static void CheckFixedText(
        byte* value, int capacity, string expected, string message)
    {
        byte[] expectedBytes = Encoding.UTF8.GetBytes(expected);
        Check(expectedBytes.Length < capacity, message + " capacity.");
        Check(ReadFixedText(value, capacity) == expected, message);
        for (int index = expectedBytes.Length; index < capacity; index++)
            Check(value[index] == 0, message + " trailing bytes.");
    }

    private static void WriteFixedText(byte* destination, int capacity, string text)
    {
        Span<byte> target = new(destination, capacity);
        target.Clear();
        int written = Encoding.UTF8.GetBytes(text, target[..^1]);
        target[written] = 0;
    }

    private static void CheckLayout<T>(
        int expectedSize,
        params (string Field, int Offset)[] fields)
    {
        int size = Marshal.SizeOf<T>();
        Check(size == expectedSize,
            $"{typeof(T).Name} size: expected {expectedSize}, actual {size}.");
        foreach ((string field, int expectedOffset) in fields)
        {
            int actualOffset = checked((int)Marshal.OffsetOf<T>(field).ToInt64());
            Check(actualOffset == expectedOffset,
                $"{typeof(T).Name}.{field} offset: expected {expectedOffset}, " +
                $"actual {actualOffset}.");
        }
    }

    private static void Check(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException("Test assertion failed: " + message);
    }

    private enum FinalizerPath
    {
        Created,
        Opened,
        Partial,
    }

    private readonly record struct ProbeCounters(
        uint CloseAttempts,
        uint CloseSuccesses,
        uint CloseRejections,
        uint DestroyAttempts,
        uint DestroySuccesses,
        uint DestroyRejections,
        uint PendingReleases,
        uint CloseSequence,
        uint DestroySequence);
}

internal static unsafe partial class FfmpegProbeNativeMethods
{
    private const string LibraryName = "maomi_ffmpeg_layout_probe";

    [LibraryImport(LibraryName, EntryPoint = "maomi_probe_fill_decoder_options")]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial int FillDecoderOptions(out MffDecoderOptions value);

    [LibraryImport(LibraryName, EntryPoint = "maomi_probe_check_decoder_options")]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial int CheckDecoderOptions(in MffDecoderOptions value);

    [LibraryImport(LibraryName, EntryPoint = "maomi_probe_fill_source_info")]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial int FillSourceInfo(out MffSourceInfo value);

    [LibraryImport(LibraryName, EntryPoint = "maomi_probe_check_source_info")]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial int CheckSourceInfo(in MffSourceInfo value);

    [LibraryImport(LibraryName, EntryPoint = "maomi_probe_fill_frame_info")]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial int FillFrameInfo(out MffFrameInfo value);

    [LibraryImport(LibraryName, EntryPoint = "maomi_probe_check_frame_info")]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial int CheckFrameInfo(in MffFrameInfo value);

    [LibraryImport(LibraryName, EntryPoint = "maomi_probe_fill_build_info")]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial int FillBuildInfo(out MffBuildInfo value);

    [LibraryImport(LibraryName, EntryPoint = "maomi_probe_check_build_info")]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial int CheckBuildInfo(in MffBuildInfo value);

    [LibraryImport(LibraryName, EntryPoint = "mff_create")]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial int Create(in MffDecoderOptions options, out IntPtr handle);

    [LibraryImport(LibraryName, EntryPoint = "mff_open_file")]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial int OpenFile(
        FfmpegSafeHandle handle, byte* pathUtf8, uint pathBytes,
        out MffSourceInfo info);

    [LibraryImport(LibraryName, EntryPoint = "mff_read_rgb24")]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial int ReadRgb24(
        FfmpegSafeHandle handle, byte* destination, ulong destinationBytes,
        out MffFrameInfo info);

    [LibraryImport(LibraryName, EntryPoint = "mff_cancel")]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial int Cancel(FfmpegSafeHandle handle);

    [LibraryImport(LibraryName, EntryPoint = "mff_last_error")]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial int LastError(
        FfmpegSafeHandle handle, byte* destination, uint destinationBytes,
        out uint requiredBytes, out uint writtenBytes);

    [LibraryImport(LibraryName, EntryPoint = "mff_close")]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial int Close(IntPtr handle);

    [LibraryImport(LibraryName, EntryPoint = "mff_destroy")]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial void Destroy(IntPtr handle);

    [LibraryImport(LibraryName, EntryPoint = "mff_test_configure")]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial int Configure(IntPtr handle, uint scenario);

    [LibraryImport(LibraryName, EntryPoint = "mff_test_enter_active")]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial int EnterActive(IntPtr handle);

    [LibraryImport(LibraryName, EntryPoint = "mff_test_leave_active")]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial int LeaveActive(IntPtr handle);

    [LibraryImport(LibraryName, EntryPoint = "mff_test_get_state")]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial uint GetState(IntPtr handle);

    [LibraryImport(LibraryName, EntryPoint = "mff_test_get_pending")]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial uint GetPending(IntPtr handle);

    [LibraryImport(LibraryName, EntryPoint = "mff_test_reset_counters")]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial void ResetCounters();

    [LibraryImport(LibraryName, EntryPoint = "mff_test_get_counters")]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial void GetCounters(
        out uint closeAttempts, out uint closeSuccesses, out uint closeRejections,
        out uint destroyAttempts, out uint destroySuccesses,
        out uint destroyRejections, out uint pendingReleases,
        out uint closeSequence, out uint destroySequence);
}
