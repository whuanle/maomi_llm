using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;
using Maomi.LLM.Runtime.Models.Vision.Yolo;

const string ModelHash = "ba40b6afa29b810f6d45308bbd301e22da0528a2b4632fb7f3ffa5936d81d7bf";
const string H264Hash = "8149ba73459342ee6515a14a591ea474e613edb3d9cf10d6afd81583452c8298";
const string H265Hash = "6e4cfcfb14744053d88ba6285948bc7b28ae38f8f7c770e0495a0d266abcfc51";
const string H264ManifestHash = "9effeedf947c0f41d84467ee49d715afb5ac5fedc8603e7f8a846bceb9a7e839";
const string H265ManifestHash = "d067b51d6e05010f3ef21863597bef5395f3020a4135cb1c8838e1b3442fb54a";
const string WindowsNativeManifestHash = "9B43300C24A9F3A528D5CBD7B083E72BF859920625937EC254499980350A19DE";
const string LinuxNativeManifestHash = "59E7406112A543F2EA49AD4DCEC09762DC795DD52CF6EEDF464F15C6B7EFFEDB";

ConsumerArguments arguments = ParseArguments(args);
_ = GetNativePackageProfile();
string modelPath = Path.Combine(arguments.ModelDirectory, "tiny.onnx");
VerifyFile(modelPath, 433, ModelHash, "model");

string h264Path = Path.Combine(arguments.FixtureRoot, "h264-1080p.mp4");
string h265Path = Path.Combine(arguments.FixtureRoot, "h265-1080p.mkv");
string h264ManifestPath = Path.Combine(arguments.FixtureRoot, "h264-1080p.manifest.json");
string h265ManifestPath = Path.Combine(arguments.FixtureRoot, "h265-1080p.manifest.json");
VerifyFile(h264Path, 3_568_966, H264Hash, "H.264 fixture");
VerifyFile(h265Path, 2_672_603, H265Hash, "H.265 fixture");
VerifyFile(h264ManifestPath, null, H264ManifestHash, "H.264 manifest");
VerifyFile(h265ManifestPath, null, H265ManifestHash, "H.265 manifest");

using JsonDocument h264Manifest = JsonDocument.Parse(File.ReadAllBytes(h264ManifestPath));
using JsonDocument h265Manifest = JsonDocument.Parse(File.ReadAllBytes(h265ManifestPath));
VerifyFixtureIdentity(h264Manifest.RootElement, "h264-1080p", "h264-1080p.mp4", H264Hash);
VerifyFixtureIdentity(h265Manifest.RootElement, "h265-1080p", "h265-1080p.mkv", H265Hash);

JsonElement imageEntry = h264Manifest.RootElement.GetProperty("parityPngs")[0];
string imagePath = Path.Combine(
    arguments.FixtureRoot,
    imageEntry.GetProperty("file").GetString()!.Replace('/', Path.DirectorySeparatorChar));
VerifyFile(
    imagePath,
    imageEntry.GetProperty("bytes").GetInt64(),
    imageEntry.GetProperty("sha256").GetString()!,
    "encoded image fixture");

using YoloModel model = YoloRuntime.Load(arguments.ModelDirectory);
using (YoloSession imageSession = model.CreateSession())
{
    IReadOnlyList<YoloBox> boxes = imageSession.Detect(imagePath);
    VerifyBoxes(boxes, h264Manifest.RootElement.GetProperty("frames")[0].GetProperty("boxes"),
        "encoded image");
}

await VerifyVideosAsync(model, h264Path, h264Manifest.RootElement, h265Path,
    h265Manifest.RootElement);
VerifyNativeModules();
Console.WriteLine("PASS isolated Yolo.Media package consumer.");

static ConsumerArguments ParseArguments(string[] values)
{
    string? modelDirectory = null;
    string? fixtureRoot = null;
    for (int index = 0; index < values.Length; index += 2)
    {
        Require(index + 1 < values.Length, "Every consumer option requires a value.");
        switch (values[index])
        {
            case "--model":
                Require(modelDirectory is null, "The model option is duplicated.");
                modelDirectory = values[index + 1];
                break;
            case "--fixture-root":
                Require(fixtureRoot is null, "The fixture-root option is duplicated.");
                fixtureRoot = values[index + 1];
                break;
            default:
                throw new ArgumentException($"Unknown consumer option: {values[index]}", nameof(values));
        }
    }

    Require(!string.IsNullOrWhiteSpace(modelDirectory), "Pass --model <directory>.");
    Require(!string.IsNullOrWhiteSpace(fixtureRoot), "Pass --fixture-root <directory>.");
    return new ConsumerArguments(
        Path.GetFullPath(modelDirectory!),
        Path.GetFullPath(fixtureRoot!));
}

static void VerifyFixtureIdentity(JsonElement root, string name, string fileName, string sha256)
{
    Require(root.GetProperty("name").GetString() == name, "Fixture name changed.");
    JsonElement media = root.GetProperty("media");
    Require(media.GetProperty("file").GetString() == fileName, "Fixture media filename changed.");
    Require(media.GetProperty("sha256").GetString()!.Equals(sha256, StringComparison.OrdinalIgnoreCase),
        "Fixture manifest media hash changed.");
}

static async Task VerifyVideosAsync(
    YoloModel model,
    string h264Path,
    JsonElement h264Manifest,
    string h265Path,
    JsonElement h265Manifest)
{
    var options = new FfmpegVideoOptions
    {
        MaximumWidth = 1920,
        MaximumHeight = 1080,
        MaximumFrameBytes = 16L << 20,
        DecoderThreads = 1,
    };
    await using IAsyncEnumerator<YoloVideoEvent> h264 =
        model.DetectVideoFileAsync(h264Path, options).GetAsyncEnumerator();
    await using IAsyncEnumerator<YoloVideoEvent> h265 =
        model.DetectVideoFileAsync(h265Path, options).GetAsyncEnumerator();

    Require(await h264.MoveNextAsync(), "H.264 did not produce an initial event.");
    Require(await h265.MoveNextAsync(), "H.265 did not produce an initial event.");
    await VerifyFramesAsync(h264, h264Manifest, "H.264");
    await VerifyFramesAsync(h265, h265Manifest, "H.265");
}

static async Task VerifyFramesAsync(
    IAsyncEnumerator<YoloVideoEvent> events,
    JsonElement manifest,
    string description)
{
    JsonElement frames = manifest.GetProperty("frames");
    int expectedFrames = manifest.GetProperty("frameCount").GetInt32();
    Require(frames.GetArrayLength() == expectedFrames && expectedFrames == 60,
        $"{description} must contain 60 frozen frames.");
    JsonElement geometry = manifest.GetProperty("geometry");
    JsonElement timing = manifest.GetProperty("timing");
    int frameIndex = 0;
    int connections = 0;
    do
    {
        YoloVideoEvent item = events.Current;
        if (item.Kind == YoloVideoEventKind.Transition)
        {
            YoloVideoSourceTransition transition = item.Transition ??
                throw new InvalidDataException($"{description} transition shape changed.");
            Require(item.Frame is null && transition is
                {
                    Kind: YoloVideoReadKind.Connected,
                    ConnectionEpoch: 0,
                    Attempt: 0,
                    Reason: YoloVideoReconnectReason.None,
                }, $"{description} must emit one Connected(0,0) transition.");
            connections++;
            continue;
        }

        Require(item.Kind == YoloVideoEventKind.Frame && item.Frame is not null && item.Transition is null,
            $"{description} event union changed at frame {frameIndex}.");
        Require(frameIndex < expectedFrames, $"{description} emitted an extra frame.");
        YoloVideoFrameResult actual = item.Frame!;
        JsonElement expected = frames[frameIndex];
        VerifyFrame(actual, expected, geometry, timing, frameIndex, description);
        frameIndex++;
    }
    while (await events.MoveNextAsync());

    Require(connections == 1, $"{description} connected transition count changed.");
    Require(frameIndex == expectedFrames, $"{description} frame count changed.");
}

static void VerifyFrame(
    YoloVideoFrameResult actual,
    JsonElement expected,
    JsonElement geometry,
    JsonElement timing,
    int index,
    string description)
{
    YoloVideoFrameInfo info = actual.Frame;
    Require(expected.GetProperty("number").GetInt32() == index,
        $"{description} manifest frame numbering changed at {index}.");
    Require(info.SequenceNumber == index + 1 && info.ConnectionEpoch == 0,
        $"{description} frame {index} sequence or connection epoch changed.");
    Require(info.MonotonicArrivalTicks > 0,
        $"{description} frame {index} arrival timestamp is invalid.");
    YoloVideoTimestamp timestamp = info.PresentationTimestamp ??
        throw new InvalidDataException($"{description} frame {index} lacks a timestamp.");
    Require(timestamp.RawValue == expected.GetProperty("pts").GetInt64() &&
        timestamp.EpochValue == expected.GetProperty("epochPts").GetInt64() &&
        timestamp.TimeBaseNumerator == timing.GetProperty("timeBaseNumerator").GetInt32() &&
        timestamp.TimeBaseDenominator == timing.GetProperty("timeBaseDenominator").GetInt32(),
        $"{description} frame {index} timestamp changed.");
    VerifyGeometry(info.Geometry, geometry, $"{description} frame {index}");
    VerifyBoxes(actual.Boxes, expected.GetProperty("boxes"), $"{description} frame {index}");
}

static void VerifyGeometry(YoloVideoGeometry actual, JsonElement expected, string description)
{
    Require(actual.EncodedWidth == expected.GetProperty("encodedWidth").GetInt32() &&
        actual.EncodedHeight == expected.GetProperty("encodedHeight").GetInt32() &&
        actual.DisplayWidth == expected.GetProperty("displayWidth").GetInt32() &&
        actual.DisplayHeight == expected.GetProperty("displayHeight").GetInt32() &&
        actual.DecodedWidth == expected.GetProperty("decodedWidth").GetInt32() &&
        actual.DecodedHeight == expected.GetProperty("decodedHeight").GetInt32() &&
        actual.StrideBytes == expected.GetProperty("strideBytes").GetInt32() &&
        actual.RotationDegrees == expected.GetProperty("rotationDegrees").GetInt32() &&
        actual.SampleAspectRatioNumerator == expected.GetProperty("sampleAspectRatioNumerator").GetInt32() &&
        actual.SampleAspectRatioDenominator == expected.GetProperty("sampleAspectRatioDenominator").GetInt32(),
        $"{description} geometry changed.");
}

static void VerifyBoxes(IReadOnlyList<YoloBox> actual, JsonElement expected, string description)
{
    Require(actual.Count == expected.GetArrayLength(), $"{description} box count changed.");
    for (int index = 0; index < actual.Count; index++)
    {
        YoloBox box = actual[index];
        JsonElement frozen = expected[index];
        Require(Math.Abs(box.X - frozen.GetProperty("x").GetSingle()) <=
                frozen.GetProperty("xTolerance").GetSingle() &&
            Math.Abs(box.Y - frozen.GetProperty("y").GetSingle()) <=
                frozen.GetProperty("yTolerance").GetSingle() &&
            Math.Abs(box.Width - frozen.GetProperty("width").GetSingle()) <=
                frozen.GetProperty("widthTolerance").GetSingle() &&
            Math.Abs(box.Height - frozen.GetProperty("height").GetSingle()) <=
                frozen.GetProperty("heightTolerance").GetSingle() &&
            box.ClassId == frozen.GetProperty("classId").GetInt32() &&
            box.ClassName == frozen.GetProperty("className").GetString() &&
            Math.Abs(box.Confidence - frozen.GetProperty("confidence").GetSingle()) <=
                frozen.GetProperty("confidenceTolerance").GetSingle(),
            $"{description} ordered box {index} changed.");
    }
}

static void VerifyNativeModules()
{
    NativePackageProfile profile = GetNativePackageProfile();
    string ridRoot = Path.Combine(
        AppContext.BaseDirectory, "runtimes", profile.RuntimeIdentifier, "native");
    string manifestPath = Path.Combine(ridRoot, "FFMPEG-VENDOR-MANIFEST.json");
    string[] admittedNames = profile.ModuleNames;
    Require(Directory.Exists(ridRoot), "Published FFmpeg RID root is missing.");
    Require(!Directory.EnumerateDirectories(ridRoot, "*", SearchOption.AllDirectories).Any(),
        "Published FFmpeg RID root contains an unadmitted subdirectory.");
    RequireExactPaths(
        admittedNames.Select(name => Path.Combine(ridRoot, name)).Append(manifestPath),
        Directory.EnumerateFiles(ridRoot, "*", SearchOption.AllDirectories),
        "Published FFmpeg RID files changed.");
    Require(Sha256(manifestPath).Equals(profile.ManifestHash, StringComparison.OrdinalIgnoreCase),
        "Published FFmpeg manifest hash changed.");
    using JsonDocument manifest = JsonDocument.Parse(File.ReadAllBytes(manifestPath));
    JsonElement files = manifest.RootElement.TryGetProperty("files", out JsonElement windowsFiles)
        ? windowsFiles
        : manifest.RootElement.GetProperty("libraries");
    Require(files.GetArrayLength() == 5, "Published FFmpeg manifest must admit exactly five modules.");
    var expectedNames = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
    foreach (JsonElement file in files.EnumerateArray())
    {
        string name = file.TryGetProperty("path", out JsonElement pathElement)
            ? pathElement.GetString()!
            : file.GetProperty("fileName").GetString()!;
        string path = Path.Combine(ridRoot, name);
        Require(expectedNames.Add(name), "Published FFmpeg manifest duplicates a module.");
        VerifyFile(path, file.GetProperty("length").GetInt64(),
            file.GetProperty("sha256").GetString()!, "published " + name);
        int loaded = 0;
        foreach (ProcessModule module in Process.GetCurrentProcess().Modules)
        {
            if (!module.ModuleName.Equals(name, StringComparison.OrdinalIgnoreCase))
                continue;
            loaded++;
            string loadedPath = Path.GetFullPath(module.FileName!);
            Require(IsContainedBy(loadedPath, ridRoot),
                $"Loaded {name} escaped the publish RID root.");
            Require(loadedPath.Equals(Path.GetFullPath(path), StringComparison.OrdinalIgnoreCase),
                $"Loaded {name} did not match the exact package path.");
            VerifyFile(loadedPath, file.GetProperty("length").GetInt64(),
                file.GetProperty("sha256").GetString()!, "loaded " + name);
        }
        Require(loaded == 1, $"Expected exactly one loaded {name}, found {loaded}.");
    }

    Require(expectedNames.SetEquals(admittedNames),
        "Published FFmpeg module names changed.");

    var loadedFromRidRoot = new List<string>();
    foreach (ProcessModule module in Process.GetCurrentProcess().Modules)
    {
        if (string.IsNullOrWhiteSpace(module.FileName))
            continue;
        string loadedPath = Path.GetFullPath(module.FileName);
        if (IsContainedBy(loadedPath, ridRoot))
            loadedFromRidRoot.Add(loadedPath);
    }
    RequireExactPaths(
        admittedNames.Select(name => Path.Combine(ridRoot, name)),
        loadedFromRidRoot,
        "Loaded FFmpeg RID modules changed.");
}

static void RequireExactPaths(
    IEnumerable<string> expectedPaths,
    IEnumerable<string> actualPaths,
    string message)
{
    string[] expected = expectedPaths.Select(path => Path.GetFullPath(path)).ToArray();
    string[] actual = actualPaths.Select(path => Path.GetFullPath(path)).ToArray();
    Require(expected.Length == actual.Length &&
        new HashSet<string>(expected, StringComparer.OrdinalIgnoreCase).SetEquals(actual),
        message);
}

static void VerifyFile(string path, long? expectedLength, string expectedHash, string description)
{
    Require(File.Exists(path), $"Missing {description}: {path}");
    long length = new FileInfo(path).Length;
    Require(expectedLength is null || length == expectedLength,
        $"{description} length changed: {length}.");
    string hash = Sha256(path);
    Require(hash.Equals(expectedHash, StringComparison.OrdinalIgnoreCase),
        $"{description} SHA-256 changed: {hash}.");
}

static string Sha256(string path)
{
    using var stream = File.OpenRead(path);
    return Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(stream));
}

static bool IsContainedBy(string path, string directory)
{
    string fullPath = Path.TrimEndingDirectorySeparator(Path.GetFullPath(path));
    string fullDirectory = Path.TrimEndingDirectorySeparator(Path.GetFullPath(directory));
    return fullPath.StartsWith(fullDirectory + Path.DirectorySeparatorChar,
        OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal);
}

static NativePackageProfile GetNativePackageProfile()
{
    Require(RuntimeInformation.OSArchitecture == Architecture.X64,
        "The package consumer requires an x64 host.");
    if (OperatingSystem.IsWindows())
    {
        return new NativePackageProfile(
            "win-x64",
            WindowsNativeManifestHash,
            [
                "avformat-61.dll", "avcodec-61.dll", "avutil-59.dll",
                "swscale-8.dll", "swresample-5.dll",
            ]);
    }

    if (OperatingSystem.IsLinux())
    {
        return new NativePackageProfile(
            "linux-x64",
            LinuxNativeManifestHash,
            [
                "libavformat.so.61", "libavcodec.so.61", "libavutil.so.59",
                "libswscale.so.8", "libswresample.so.5",
            ]);
    }

    throw new PlatformNotSupportedException(
        "The package consumer requires win-x64 or linux-x64.");
}

static void Require(bool condition, string message)
{
    if (!condition)
        throw new InvalidOperationException(message);
}

internal sealed record ConsumerArguments(string ModelDirectory, string FixtureRoot);
internal sealed record NativePackageProfile(
    string RuntimeIdentifier,
    string ManifestHash,
    string[] ModuleNames);
