using System.Diagnostics.CodeAnalysis;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;
using Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

[assembly: DisableRuntimeMarshalling]

internal static class FfmpegAbiContractTests
{
    public static void Run()
    {
        CheckManifestCheckoutContract();
        CheckManagedLayouts();
        CheckValues();
        CheckImports();
        CheckSafeHandles();
    }

    private static void CheckManifestCheckoutContract()
    {
        (string Rid, string Hash)[] manifests =
        [
            ("win-x64", "9B43300C24A9F3A528D5CBD7B083E72BF859920625937EC254499980350A19DE"),
            ("linux-x64", "59E7406112A543F2EA49AD4DCEC09762DC795DD52CF6EEDF464F15C6B7EFFEDB"),
        ];

        string attributesPath = Path.Combine(AppContext.BaseDirectory, ".gitattributes");
        Check(File.Exists(attributesPath), "Task 4 publishes the repository attributes.");
        string[] attributes = File.ReadAllLines(attributesPath);
        foreach ((string rid, string hash) in manifests)
        {
            string repositoryPath =
                "src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/runtimes/" + rid +
                "/native/FFMPEG-VENDOR-MANIFEST.json";
            Check(attributes.Count(line => line == repositoryPath + " text eol=lf") == 1,
                rid + " vendor manifest has one exact LF checkout rule.");

            string manifestPath = Path.Combine(
                AppContext.BaseDirectory,
                "ffmpeg", "runtimes", rid, "native", "FFMPEG-VENDOR-MANIFEST.json");
            byte[] bytes = FfmpegNativeLibrary.CanonicalizeManifestLineEndings(
                File.ReadAllBytes(manifestPath));
            Check(bytes.Contains((byte)'\n'),
                rid + " vendor manifest retains line endings after checkout and copy.");
            Check(Convert.ToHexString(SHA256.HashData(bytes)) == hash,
                rid + " vendor manifest retains its locked canonical SHA-256 bytes.");
        }
    }

    private static void CheckManagedLayouts()
    {
        CheckLayout<AvFormatContext>(FfmpegAbiConstants.AvFormatContextSize,
            FfmpegAbiConstants.AvFormatContextAlignment,
            ("NbStreams", FfmpegAbiConstants.AvFormatContextNbStreamsOffset),
            ("Streams", FfmpegAbiConstants.AvFormatContextStreamsOffset),
            ("Url", FfmpegAbiConstants.AvFormatContextUrlOffset),
            ("Duration", FfmpegAbiConstants.AvFormatContextDurationOffset),
            ("Flags", FfmpegAbiConstants.AvFormatContextFlagsOffset),
            ("InterruptCallback", FfmpegAbiConstants.AvFormatContextInterruptCallbackOffset));
        CheckLayout<AvStream>(FfmpegAbiConstants.AvStreamSize,
            FfmpegAbiConstants.AvStreamAlignment,
            ("Index", FfmpegAbiConstants.AvStreamIndexOffset),
            ("Id", FfmpegAbiConstants.AvStreamIdOffset),
            ("CodecParameters", FfmpegAbiConstants.AvStreamCodecparOffset),
            ("TimeBase", FfmpegAbiConstants.AvStreamTimeBaseOffset),
            ("StartTime", FfmpegAbiConstants.AvStreamStartTimeOffset),
            ("Duration", FfmpegAbiConstants.AvStreamDurationOffset),
            ("SampleAspectRatio", FfmpegAbiConstants.AvStreamSampleAspectRatioOffset),
            ("AverageFrameRate", FfmpegAbiConstants.AvStreamAvgFrameRateOffset),
            ("SideData", FfmpegAbiConstants.AvStreamSideDataOffset),
            ("NbSideData", FfmpegAbiConstants.AvStreamNbSideDataOffset));
        CheckLayout<AvCodecParameters>(FfmpegAbiConstants.AvCodecParametersSize,
            FfmpegAbiConstants.AvCodecParametersAlignment,
            ("CodecType", FfmpegAbiConstants.AvCodecParametersCodecTypeOffset),
            ("CodecId", FfmpegAbiConstants.AvCodecParametersCodecIdOffset),
            ("CodecTag", FfmpegAbiConstants.AvCodecParametersCodecTagOffset),
            ("ExtraData", FfmpegAbiConstants.AvCodecParametersExtradataOffset),
            ("ExtraDataSize", FfmpegAbiConstants.AvCodecParametersExtradataSizeOffset),
            ("CodedSideData", FfmpegAbiConstants.AvCodecParametersCodedSideDataOffset),
            ("NbCodedSideData", FfmpegAbiConstants.AvCodecParametersNbCodedSideDataOffset),
            ("Format", FfmpegAbiConstants.AvCodecParametersFormatOffset),
            ("BitRate", FfmpegAbiConstants.AvCodecParametersBitRateOffset),
            ("Width", FfmpegAbiConstants.AvCodecParametersWidthOffset),
            ("Height", FfmpegAbiConstants.AvCodecParametersHeightOffset),
            ("SampleAspectRatio", FfmpegAbiConstants.AvCodecParametersSampleAspectRatioOffset),
            ("FrameRate", FfmpegAbiConstants.AvCodecParametersFramerateOffset));
        CheckLayout<AvPacket>(FfmpegAbiConstants.AvPacketSize,
            FfmpegAbiConstants.AvPacketAlignment,
            ("Pts", FfmpegAbiConstants.AvPacketPtsOffset),
            ("Dts", FfmpegAbiConstants.AvPacketDtsOffset),
            ("Data", FfmpegAbiConstants.AvPacketDataOffset),
            ("Size", FfmpegAbiConstants.AvPacketSizeOffset),
            ("StreamIndex", FfmpegAbiConstants.AvPacketStreamIndexOffset),
            ("Flags", FfmpegAbiConstants.AvPacketFlagsOffset),
            ("SideData", FfmpegAbiConstants.AvPacketSideDataOffset),
            ("SideDataElements", FfmpegAbiConstants.AvPacketSideDataElemsOffset),
            ("Duration", FfmpegAbiConstants.AvPacketDurationOffset),
            ("TimeBase", FfmpegAbiConstants.AvPacketTimeBaseOffset));
        CheckLayout<AvPacketSideData>(FfmpegAbiConstants.AvPacketSideDataSize,
            FfmpegAbiConstants.AvPacketSideDataAlignment,
            ("Data", FfmpegAbiConstants.AvPacketSideDataDataOffset),
            ("Size", FfmpegAbiConstants.AvPacketSideDataSizeOffset),
            ("Type", FfmpegAbiConstants.AvPacketSideDataTypeOffset));
        CheckLayout<AvFrame>(FfmpegAbiConstants.AvFrameSize,
            FfmpegAbiConstants.AvFrameAlignment,
            ("Data", FfmpegAbiConstants.AvFrameDataOffset),
            ("LineSize", FfmpegAbiConstants.AvFrameLinesizeOffset),
            ("ExtendedData", FfmpegAbiConstants.AvFrameExtendedDataOffset),
            ("Width", FfmpegAbiConstants.AvFrameWidthOffset),
            ("Height", FfmpegAbiConstants.AvFrameHeightOffset),
            ("Format", FfmpegAbiConstants.AvFrameFormatOffset),
            ("SampleAspectRatio", FfmpegAbiConstants.AvFrameSampleAspectRatioOffset),
            ("Pts", FfmpegAbiConstants.AvFramePtsOffset),
            ("Flags", FfmpegAbiConstants.AvFrameFlagsOffset),
            ("BestEffortTimestamp", FfmpegAbiConstants.AvFrameBestEffortTimestampOffset),
            ("Duration", FfmpegAbiConstants.AvFrameDurationOffset));
        CheckLayout<AvCodecContext>(FfmpegAbiConstants.AvCodecContextSize,
            FfmpegAbiConstants.AvCodecContextAlignment,
            ("TimeBase", FfmpegAbiConstants.AvCodecContextTimeBaseOffset),
            ("SampleAspectRatio", FfmpegAbiConstants.AvCodecContextSampleAspectRatioOffset),
            ("ThreadCount", FfmpegAbiConstants.AvCodecContextThreadCountOffset));
        CheckLayout<AvRational>(FfmpegAbiConstants.AvRationalSize,
            FfmpegAbiConstants.AvRationalAlignment,
            ("Num", FfmpegAbiConstants.AvRationalNumOffset),
            ("Den", FfmpegAbiConstants.AvRationalDenOffset));
        CheckLayout<AvioInterruptCallback>(FfmpegAbiConstants.AvioInterruptCallbackSize,
            FfmpegAbiConstants.AvioInterruptCallbackAlignment,
            ("Callback", FfmpegAbiConstants.AvioInterruptCallbackCallbackOffset),
            ("Opaque", FfmpegAbiConstants.AvioInterruptCallbackOpaqueOffset));
        FfmpegNativeLibrary.ValidateManagedAbi();
    }

    private static void CheckValues()
    {
        Check(FfmpegAbiConstants.PointerSize == IntPtr.Size &&
            FfmpegAbiConstants.CallingConvention == "Cdecl" &&
            FfmpegAbiConstants.FfmpegVersion == "7.1.1" &&
            FfmpegAbiConstants.SourceRevision ==
                "276bd388f33b5071799691aee6e0cd99c7133d61",
            "Generated ABI identity is exact.");
        Check((int)FfmpegAbiConstants.AvPacketSideDataType.AvPacketDataDisplayMatrix == 5,
            "Display-matrix enum value is exact.");
        Check(FfmpegAbiConstants.AvPacketFlagKey == 1 &&
            FfmpegAbiConstants.AvPacketFlagCorrupt == 2 &&
            FfmpegAbiConstants.AvFrameFlagCorrupt == 1 &&
            FfmpegAbiConstants.AvFrameFlagKey == 2 &&
            FfmpegAbiConstants.AvFrameFlagDiscard == 4 &&
            FfmpegAbiConstants.AvFrameFlagInterlaced == 8 &&
            FfmpegAbiConstants.AvFrameFlagTopFieldFirst == 16,
            "Generated flags are exact.");
    }

    private static void CheckImports()
    {
        Type[] nativeTypes =
        [
            typeof(AvFormatNative),
            typeof(AvCodecNative),
            typeof(AvUtilNative),
            typeof(SwScaleNative),
            typeof(SwResampleProbeNative),
            typeof(AvFormatContextHandle),
            typeof(FfmpegNativeLibrary),
            typeof(FfmpegLinuxNativeLibrary),
        ];
        CheckNoLegacyImports(typeof(AvFormatNative));
        CheckNoLegacyImports(typeof(AvCodecNative));
        CheckNoLegacyImports(typeof(AvUtilNative));
        CheckNoLegacyImports(typeof(SwScaleNative));
        CheckNoLegacyImports(typeof(SwResampleProbeNative));
        CheckNoLegacyImports(typeof(AvFormatContextHandle));
        CheckNoLegacyImports(typeof(FfmpegNativeLibrary));
        CheckNoLegacyImports(typeof(FfmpegLinuxNativeLibrary));

        CheckLinuxImports();

        CheckImports(typeof(FfmpegNativeLibrary), "kernel32.dll",
            "CreateFileW", "GetFileInformationByHandle",
            "GetFinalPathNameByHandleW", "LoadLibraryExW");
        CheckImports(typeof(AvFormatNative), "avformat-61",
            "av_find_best_stream", "av_read_frame", "av_seek_frame",
            "avformat_close_input",
            "avformat_configuration", "avformat_find_stream_info",
            "avformat_license",
            "avformat_network_deinit", "avformat_network_init",
            "avformat_open_input", "avformat_version");
        CheckImports(typeof(AvFormatContextHandle), "avformat-61",
            "avformat_alloc_context", "avformat_free_context");
        MethodInfo allocate = typeof(AvFormatContextHandle).GetMethod(
            nameof(AvFormatContextHandle.Allocate),
            BindingFlags.Static | BindingFlags.NonPublic)!;
        Check(allocate is not null && allocate.IsAssembly &&
            allocate.ReturnType == typeof(AvFormatContextHandle),
            "Format allocation returns the owned SafeHandle.");
        CheckImports(typeof(AvCodecNative), "avcodec-61",
            "av_packet_alloc", "av_packet_free", "av_packet_unref",
            "avcodec_alloc_context3", "avcodec_configuration",
            "avcodec_find_decoder", "avcodec_flush_buffers",
            "avcodec_free_context", "avcodec_license", "avcodec_open2",
            "avcodec_parameters_to_context", "avcodec_receive_frame",
            "avcodec_send_packet", "avcodec_version");
        CheckImports(typeof(AvUtilNative), "avutil-59",
            "av_dict_free", "av_dict_set", "av_display_rotation_get",
            "av_frame_alloc", "av_frame_free", "av_frame_unref",
            "av_opt_set", "av_rescale_q", "av_strerror",
            "avutil_configuration", "avutil_license", "avutil_version");
        CheckImports(typeof(SwScaleNative), "swscale-8",
            "sws_freeContext", "sws_getCachedContext", "sws_getContext",
            "sws_scale", "swscale_configuration", "swscale_license",
            "swscale_version");

        Check(!nativeTypes.Any(type =>
                type.FullName?.Contains("AutoGen", StringComparison.Ordinal) == true),
            "AutoGen-shaped bindings are forbidden.");
        CheckImports(typeof(SwResampleProbeNative), "swresample-5",
            "swresample_version");
    }

    private static void CheckLinuxImports()
    {
        MethodInfo[] imports = typeof(FfmpegLinuxNativeLibrary).GetMethods(
                BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic)
            .Where(method => method.IsDefined(typeof(LibraryImportAttribute), inherit: false))
            .ToArray();
        (string EntryPoint, string Library)[] expected =
        [
            ("dladdr", "libdl.so.2"),
            ("flock", "libc"),
            ("readlink", "libc"),
        ];
        (string EntryPoint, string Library)[] actual = imports
            .Select(method =>
            {
                LibraryImportAttribute attribute =
                    method.GetCustomAttribute<LibraryImportAttribute>()!;
                return (
                    EntryPoint: attribute.EntryPoint ?? method.Name,
                    Library: attribute.LibraryName);
            })
            .OrderBy(import => import.EntryPoint, StringComparer.Ordinal)
            .ThenBy(import => import.Library, StringComparer.Ordinal)
            .ToArray();
        Check(actual.SequenceEqual(expected),
            "Linux loader imports are exact: " +
            string.Join(",", actual.Select(import => import.Library + ":" + import.EntryPoint)) + ".");
        foreach (MethodInfo method in imports)
        {
            Check(method.IsDefined(typeof(UnmanagedCallConvAttribute), inherit: false),
                method.Name + " pins the unmanaged calling convention.");
            Check(!method.GetParameters().Any(parameter =>
                    typeof(Delegate).IsAssignableFrom(parameter.ParameterType)),
                method.Name + " has no managed callback parameter.");
        }
    }

    private static void CheckNoLegacyImports(
        [DynamicallyAccessedMembers(DynamicallyAccessedMemberTypes.PublicMethods |
            DynamicallyAccessedMemberTypes.NonPublicMethods)] Type nativeType)
    {
        foreach (MethodInfo method in nativeType.GetMethods(
                     BindingFlags.Static | BindingFlags.Instance |
                     BindingFlags.Public | BindingFlags.NonPublic))
            Check(!method.IsDefined(typeof(DllImportAttribute), inherit: false) ||
                method.IsDefined(typeof(LibraryImportAttribute), inherit: false) ||
                method.IsDefined(typeof(CompilerGeneratedAttribute), inherit: false),
                "Authored legacy P/Invoke declarations are forbidden: " + method.Name);
    }

    private static void CheckImports(
        [DynamicallyAccessedMembers(DynamicallyAccessedMemberTypes.PublicMethods |
            DynamicallyAccessedMemberTypes.NonPublicMethods)] Type nativeType,
        string expectedLibrary,
        params string[] entryPoints)
    {
        MethodInfo[] imports = nativeType.GetMethods(
                BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic)
            .Where(method => method.IsDefined(typeof(LibraryImportAttribute), inherit: false))
            .ToArray();
        string[] actual = imports
            .Select(method => method.GetCustomAttribute<LibraryImportAttribute>()!.EntryPoint ??
                              method.Name)
            .ToArray();
        Check(actual.Order().SequenceEqual(entryPoints.Order()),
            $"{nativeType.Name} imports are exact: {string.Join(",", actual)}.");
        foreach (MethodInfo method in imports)
        {
            Check(string.Equals(
                    method.GetCustomAttribute<LibraryImportAttribute>()!.LibraryName,
                    expectedLibrary,
                    StringComparison.Ordinal),
                $"{method.Name} resolves only through {expectedLibrary}.");
            Check(method.IsDefined(typeof(UnmanagedCallConvAttribute), inherit: false),
                $"{method.Name} pins the unmanaged calling convention.");
            Check(!method.GetParameters().Any(parameter =>
                    typeof(Delegate).IsAssignableFrom(parameter.ParameterType)),
                $"{method.Name} has no managed callback parameter.");
        }
    }

    private static void CheckSafeHandles()
    {
        Type[] expected =
        [
            typeof(AvFormatContextHandle),
            typeof(AvCodecContextHandle),
            typeof(AvPacketHandle),
            typeof(AvFrameHandle),
            typeof(SwsContextHandle),
            typeof(AvDictionaryHandle),
            typeof(AvInterruptHandle),
        ];
        foreach (Type handle in expected)
        {
            Check(typeof(SafeHandle).IsAssignableFrom(handle) && handle.IsSealed,
                $"{handle.Name} is a specialized final safe owner.");
        }
    }

    private static void CheckLayout<T>(
        int expectedSize,
        int expectedPack,
        params (string Field, int Offset)[] fields)
    {
        StructLayoutAttribute? layout = typeof(T).StructLayoutAttribute;
        Check(layout is not null && layout.Value == LayoutKind.Explicit &&
            layout.Pack == expectedPack,
            $"{typeof(T).Name} layout: expected explicit pack {expectedPack}, " +
            $"actual {layout?.Pack}.");
        int actualSize = Marshal.SizeOf<T>();
        Check(actualSize == expectedSize,
            $"{typeof(T).Name} size: expected {expectedSize}, actual {actualSize}.");
        foreach ((string field, int expectedOffset) in fields)
        {
            int actualOffset = checked((int)Marshal.OffsetOf<T>(field));
            Check(actualOffset == expectedOffset,
                $"{typeof(T).Name}.{field}: expected {expectedOffset}, actual {actualOffset}.");
        }
    }

    private static void Check(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException("Test assertion failed: " + message);
    }
}
