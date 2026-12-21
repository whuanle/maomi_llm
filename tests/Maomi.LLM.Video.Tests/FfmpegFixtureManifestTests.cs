using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

internal static class FfmpegFixtureManifestTests
{
    private static readonly string[] RequiredManifestNames =
    [
        "h264-1080p.manifest.json",
        "h264-rtsp-60.manifest.json",
        "h265-1080p.manifest.json",
        "rotation.manifest.json",
        "sar.manifest.json",
        "missing-pts.manifest.json",
        "vfr.manifest.json",
        "truncation.manifest.json",
        "stride.manifest.json",
        "4k-downscale.manifest.json",
        "unsupported.manifest.json",
        "malformed.manifest.json",
    ];

    internal static Task<FfmpegFixtureSet> RunAsync(string modelDirectory)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelDirectory);
        string fixtureRoot = Path.Combine(
            AppContext.BaseDirectory, "fixtures", "video");
        RunCanonicalizationTests();
        FfmpegFixtureSet fixtures = Load(fixtureRoot);
        VerifyModel(fixtures.Manifests, modelDirectory);
        Console.WriteLine("PASS FFmpeg fixture manifests and hashes.");
        return Task.FromResult(fixtures);
    }

    internal static void RunFixtures()
    {
        string fixtureRoot = Path.Combine(
            AppContext.BaseDirectory, "fixtures", "video");
        RunCanonicalizationTests();
        Load(fixtureRoot);
        Console.WriteLine("PASS FFmpeg fixture manifests and hashes.");
    }

    internal static FfmpegFixtureSet Load(string fixtureRoot)
    {
        string[] names = Directory.EnumerateFiles(
            fixtureRoot, "*.manifest.json", SearchOption.TopDirectoryOnly)
            .Select(Path.GetFileName)
            .Cast<string>()
            .Order(StringComparer.Ordinal)
            .ToArray();
        string[] required = RequiredManifestNames.Order(StringComparer.Ordinal).ToArray();
        Check(required.All(names.Contains), "All required fixture manifests exist.");

        string[] sidecars = Directory.EnumerateFiles(
            fixtureRoot, "*.manifest.json.sha256", SearchOption.TopDirectoryOnly)
            .Select(Path.GetFileName)
            .Cast<string>()
            .Order(StringComparer.Ordinal)
            .ToArray();
        string[] expectedSidecars = names.Select(name => name + ".sha256")
            .Order(StringComparer.Ordinal)
            .ToArray();
        Check(sidecars.SequenceEqual(expectedSidecars),
            "Every fixture manifest has one sidecar and no orphan sidecar exists.");

        var manifests = new List<FfmpegFixtureManifest>(names.Length);
        foreach (string name in names)
            manifests.Add(LoadOne(fixtureRoot, name));

        FfmpegFixtureManifest h264 = manifests.Single(item => item.Name == "h264-1080p");
        FfmpegFixtureManifest h265 = manifests.Single(item => item.Name == "h265-1080p");
        Check(h264.FrameCount == 60 && h265.FrameCount == 60,
            "Primary codecs each contain exactly 60 frames.");
        Check(h264.SourceBytes == 373_248_000 && h265.SourceBytes == 373_248_000,
            "Primary codecs record the immutable RGB24 aggregate.");
        foreach (FfmpegFixtureManifest primary in new[] { h264, h265 })
        {
            Check(primary.ParityPngs.Select(item => item.FrameNumber)
                    .SequenceEqual(new[] { 0, 20, 40, 59 }),
                "Primary parity uses exactly frames 0, 20, 40, and 59.");
        }
        Check(manifests.All(item => item.Model == manifests[0].Model),
            "Every fixture binds the same model hash and byte count.");
        return new FfmpegFixtureSet(fixtureRoot, manifests);
    }

    internal static FfmpegFixtureManifest LoadOne(string fixtureRoot, string fileName)
    {
        string path = Path.Combine(fixtureRoot, fileName);
        byte[] manifestBytes = CanonicalizeLineEndings(
            File.ReadAllBytes(path), "Fixture manifest " + fileName);
        VerifySidecar(path, manifestBytes);
        VerifyFileHash(Path.ChangeExtension(path, ".json"), manifestBytes);
        using JsonDocument document = JsonDocument.Parse(manifestBytes);
        return Parse(document.RootElement, fixtureRoot);
    }

    private static FfmpegFixtureManifest Parse(
        JsonElement root,
        string fixtureRoot)
    {
        Check(GetInt32(root, "schemaVersion") == 1, "Fixture schema version.");
        JsonElement source = GetObject(root, "source");
        JsonElement media = GetObject(root, "media");
        JsonElement geometry = GetObject(root, "geometry");
        JsonElement timing = GetObject(root, "timing");
        JsonElement options = GetObject(root, "options");

        string mediaFile = GetString(media, "file");
        string mediaPath = Path.GetFullPath(Path.Combine(fixtureRoot, mediaFile));
        string fullRoot = Path.TrimEndingDirectorySeparator(Path.GetFullPath(fixtureRoot));
        Check(mediaPath.StartsWith(fullRoot + Path.DirectorySeparatorChar,
            StringComparison.OrdinalIgnoreCase), "Fixture media remains under the fixture root.");
        VerifyFile(mediaPath, GetInt64(media, "bytes"), GetString(media, "sha256"));

        var sourceHashes = new List<string>();
        foreach (JsonElement hash in GetArray(source, "frameSha256").EnumerateArray())
        {
            Check(hash.ValueKind == JsonValueKind.String, "Source frame hash kind.");
            sourceHashes.Add(RequireHash(hash.GetString()!, "source frame"));
        }

        var frames = new List<FfmpegExpectedFrame>();
        int sequence = 0;
        foreach (JsonElement frame in GetArray(root, "frames").EnumerateArray())
        {
            Check(GetInt32(frame, "number") == sequence++, "Frame ordinal.");
            long? pts = GetNullableInt64(frame, "pts");
            long? epochPts = GetNullableInt64(frame, "epochPts");
            var boxes = new List<FfmpegExpectedBox>();
            if (frame.TryGetProperty("boxes", out JsonElement boxArray))
            {
                foreach (JsonElement box in boxArray.EnumerateArray())
                {
                    boxes.Add(new FfmpegExpectedBox(
                        GetSingle(box, "x"),
                        GetSingle(box, "y"),
                        GetSingle(box, "width"),
                        GetSingle(box, "height"),
                        GetInt32(box, "classId"),
                        GetString(box, "className"),
                        GetSingle(box, "confidence"),
                        GetSingle(box, "xTolerance"),
                        GetSingle(box, "yTolerance"),
                        GetSingle(box, "widthTolerance"),
                        GetSingle(box, "heightTolerance"),
                        GetSingle(box, "confidenceTolerance")));
                }
            }
            frames.Add(new FfmpegExpectedFrame(
                sequence - 1,
                pts,
                epochPts,
                GetInt32(frame, "rgbLength"),
                RequireHash(GetString(frame, "rgbSha256"), "decoded RGB"),
                GetBoolean(frame, "keyFrame"),
                boxes));
        }

        var parity = new List<FfmpegParityPng>();
        if (root.TryGetProperty("parityPngs", out JsonElement parityArray))
        {
            foreach (JsonElement png in parityArray.EnumerateArray())
            {
                string file = GetString(png, "file");
                string pngPath = Path.GetFullPath(Path.Combine(fixtureRoot, file));
                Check(pngPath.StartsWith(fullRoot + Path.DirectorySeparatorChar,
                    StringComparison.OrdinalIgnoreCase), "Parity PNG remains under fixture root.");
                VerifyFile(pngPath, GetInt64(png, "bytes"), GetString(png, "sha256"));
                parity.Add(new FfmpegParityPng(
                    file,
                    pngPath,
                    GetInt32(png, "frameNumber"),
                    RequireHash(GetString(png, "rgbSha256"), "PNG RGB"),
                    GetInt32(png, "rgbLength")));
            }
        }

        FfmpegExpectedFailure? failure = null;
        if (root.TryGetProperty("failure", out JsonElement failureElement))
        {
            failure = new FfmpegExpectedFailure(
                GetInt32(failureElement, "nativeStatus"),
                GetString(failureElement, "error"),
                GetBoolean(failureElement, "isRetryable"));
        }

        int frameCount = GetInt32(root, "frameCount");
        Check(frames.Count == frameCount, "Manifest frame count matches records.");
        Check(sourceHashes.Count == frameCount, "Manifest source hash count matches frames.");
        Check(sourceHashes.All(hash => hash.Length == 64), "Source hashes are SHA-256 values.");

        return new FfmpegFixtureManifest(
            GetString(root, "name"),
            GetString(root, "container"),
            GetString(root, "codec"),
            GetString(root, "profile"),
            GetString(root, "pixelFormat"),
            frameCount,
            GetInt64(source, "bytes"),
            sourceHashes,
            mediaFile,
            mediaPath,
            new FfmpegExpectedGeometry(
                GetInt32(geometry, "encodedWidth"),
                GetInt32(geometry, "encodedHeight"),
                GetInt32(geometry, "displayWidth"),
                GetInt32(geometry, "displayHeight"),
                GetInt32(geometry, "decodedWidth"),
                GetInt32(geometry, "decodedHeight"),
                GetInt32(geometry, "strideBytes"),
                GetInt32(geometry, "rotationDegrees"),
                GetInt32(geometry, "sampleAspectRatioNumerator"),
                GetInt32(geometry, "sampleAspectRatioDenominator")),
            new FfmpegExpectedTiming(
                GetInt32(timing, "timeBaseNumerator"),
                GetInt32(timing, "timeBaseDenominator"),
                GetNullableDouble(timing, "nominalFramesPerSecond"),
                GetNullableInt64(timing, "durationTicks")),
            new FfmpegDecodeOptions(
                GetInt32(options, "maximumWidth"),
                GetInt32(options, "maximumHeight"),
                GetInt64(options, "maximumFrameBytes"),
                GetInt32(options, "decoderThreads")),
            frames,
            parity,
            failure,
            new FfmpegExpectedModel(
                GetInt32(GetObject(root, "model"), "bytes"),
                RequireHash(GetString(GetObject(root, "model"), "sha256"), "model")));
    }

    private static void VerifyModel(
        IReadOnlyList<FfmpegFixtureManifest> manifests,
        string modelDirectory)
    {
        string modelPath = Path.Combine(modelDirectory, "tiny.onnx");
        VerifyFile(modelPath, manifests[0].Model.Bytes, manifests[0].Model.Sha256);
    }

    private static void VerifySidecar(string manifestPath, byte[] manifestBytes)
    {
        VerifySidecarBytes(
            File.ReadAllBytes(manifestPath + ".sha256"),
            manifestBytes,
            Path.GetFileName(manifestPath + ".sha256"));
    }

    private static void VerifySidecarBytes(
        byte[] sidecarBytes,
        byte[] manifestBytes,
        string description)
    {
        byte[] sidecar = CanonicalizeLineEndings(sidecarBytes, description);
        Check(sidecar.Length == 65 && sidecar[64] == (byte)'\n',
            "Sidecar is exactly 64 lowercase hexadecimal digits and one line ending.");
        var text = new char[64];
        for (int index = 0; index < 64; index++)
        {
            byte value = sidecar[index];
            Check((value >= '0' && value <= '9') ||
                (value >= 'a' && value <= 'f'), "Sidecar uses lowercase hexadecimal.");
            text[index] = (char)value;
        }
        Check(new string(text) == Convert.ToHexStringLower(
            SHA256.HashData(manifestBytes)), "Manifest sidecar SHA-256.");
    }

    private static byte[] CanonicalizeLineEndings(byte[] bytes, string description)
    {
        bool sawLf = false;
        bool sawCrLf = false;
        int crLfCount = 0;
        for (int index = 0; index < bytes.Length; index++)
        {
            if (bytes[index] == (byte)'\r')
            {
                Check(index + 1 < bytes.Length && bytes[index + 1] == (byte)'\n',
                    description + " contains a bare CR line ending.");
                sawCrLf = true;
                crLfCount++;
                index++;
            }
            else if (bytes[index] == (byte)'\n')
            {
                sawLf = true;
            }
        }

        Check(!(sawLf && sawCrLf), description + " mixes LF and CRLF line endings.");
        if (crLfCount == 0)
            return bytes;

        byte[] canonical = new byte[bytes.Length - crLfCount];
        int destination = 0;
        for (int source = 0; source < bytes.Length; source++)
        {
            if (bytes[source] != (byte)'\r')
                canonical[destination++] = bytes[source];
        }
        return canonical;
    }

    private static void RunCanonicalizationTests()
    {
        byte[] lf = Encoding.ASCII.GetBytes("first\nsecond\n");
        byte[] crLf = Encoding.ASCII.GetBytes("first\r\nsecond\r\n");
        Check(CanonicalizeLineEndings(lf, "LF test").SequenceEqual(lf),
            "LF bytes remain canonical.");
        Check(CanonicalizeLineEndings(crLf, "CRLF test").SequenceEqual(lf),
            "CRLF bytes canonicalize to LF bytes.");

        CheckFailure(
            () => CanonicalizeLineEndings(
                Encoding.ASCII.GetBytes("first\r\nsecond\n"),
                "mixed line-ending test"),
            "Test assertion failed: mixed line-ending test mixes LF and CRLF line endings.");
        CheckFailure(
            () => CanonicalizeLineEndings(
                Encoding.ASCII.GetBytes("first\rsecond\n"),
                "bare-CR test"),
            "Test assertion failed: bare-CR test contains a bare CR line ending.");

        byte[] manifest = Encoding.ASCII.GetBytes("locked manifest\n");
        string hash = Convert.ToHexStringLower(SHA256.HashData(manifest));
        VerifySidecarBytes(
            Encoding.ASCII.GetBytes(hash + "\n"), manifest, "LF sidecar test");
        VerifySidecarBytes(
            Encoding.ASCII.GetBytes(hash + "\r\n"), manifest, "CRLF sidecar test");
        CheckFailure(
            () => VerifySidecarBytes(
                Encoding.ASCII.GetBytes(hash + "\n"),
                Encoding.ASCII.GetBytes("changed manifest\n"),
                "changed-manifest test"),
            "Test assertion failed: Manifest sidecar SHA-256.");
    }

    private static void CheckFailure(Action action, string expectedMessage)
    {
        try
        {
            action();
        }
        catch (InvalidOperationException exception)
        {
            Check(exception.Message == expectedMessage,
                "Canonicalization negative test returned " + exception.Message + ".");
            return;
        }
        throw new InvalidOperationException(
            "Test assertion failed: Canonicalization negative test did not fail.");
    }

    private static void VerifyFileHash(string path, byte[] bytes)
    {
        Check(File.Exists(path), "Manifest path exists.");
        Check(bytes.LongLength <= 8L << 20, "Manifest remains bounded.");
    }

    private static void VerifyFile(string path, long expectedLength, string expectedHash)
    {
        byte[] bytes = File.ReadAllBytes(path);
        Check(bytes.LongLength == expectedLength, "Fixture byte count.");
        Check(Convert.ToHexStringLower(SHA256.HashData(bytes)) == expectedHash,
            "Fixture SHA-256.");
    }

    private static string RequireHash(string value, string description)
    {
        Check(value.Length == 64 && value.All(character =>
            character is >= 'a' and <= 'f' or >= '0' and <= '9'),
            description + " is lowercase SHA-256.");
        return value;
    }

    private static JsonElement GetObject(JsonElement parent, string name)
    {
        Check(parent.TryGetProperty(name, out JsonElement value) &&
            value.ValueKind == JsonValueKind.Object, "JSON object " + name + ".");
        return value;
    }

    private static JsonElement GetArray(JsonElement parent, string name)
    {
        Check(parent.TryGetProperty(name, out JsonElement value) &&
            value.ValueKind == JsonValueKind.Array, "JSON array " + name + ".");
        return value;
    }

    private static string GetString(JsonElement parent, string name)
    {
        Check(parent.TryGetProperty(name, out JsonElement value) &&
            value.ValueKind == JsonValueKind.String, "JSON string " + name + ".");
        return value.GetString()!;
    }

    private static int GetInt32(JsonElement parent, string name) =>
        checked((int)GetInt64(parent, name));

    private static long GetInt64(JsonElement parent, string name)
    {
        if (parent.TryGetProperty(name, out JsonElement value) &&
            value.ValueKind == JsonValueKind.Number && value.TryGetInt64(out long result))
            return result;
        throw new InvalidOperationException("JSON integer " + name + ".");
    }

    private static long? GetNullableInt64(JsonElement parent, string name)
    {
        Check(parent.TryGetProperty(name, out JsonElement value), "JSON value " + name + ".");
        if (value.ValueKind == JsonValueKind.Null)
            return null;
        if (value.ValueKind == JsonValueKind.Number && value.TryGetInt64(out long result))
            return result;
        throw new InvalidOperationException("JSON nullable integer " + name + ".");
    }

    private static double? GetNullableDouble(JsonElement parent, string name)
    {
        Check(parent.TryGetProperty(name, out JsonElement value), "JSON value " + name + ".");
        return value.ValueKind switch
        {
            JsonValueKind.Null => null,
            JsonValueKind.Number => value.GetDouble(),
            _ => throw new InvalidOperationException("JSON nullable number " + name + "."),
        };
    }

    private static float GetSingle(JsonElement parent, string name) =>
        (float)GetDouble(parent, name);

    private static double GetDouble(JsonElement parent, string name)
    {
        Check(parent.TryGetProperty(name, out JsonElement value) &&
            value.ValueKind == JsonValueKind.Number, "JSON number " + name + ".");
        return value.GetDouble();
    }

    private static bool GetBoolean(JsonElement parent, string name)
    {
        Check(parent.TryGetProperty(name, out JsonElement value) &&
            value.ValueKind is JsonValueKind.True or JsonValueKind.False,
            "JSON boolean " + name + ".");
        return value.GetBoolean();
    }

    internal static void Check(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException("Test assertion failed: " + message);
    }
}

internal sealed record FfmpegFixtureSet(
    string Root,
    IReadOnlyList<FfmpegFixtureManifest> Manifests)
{
    internal FfmpegFixtureManifest Primary(string name) =>
        Manifests.Single(item => item.Name == name);
}

internal sealed record FfmpegFixtureManifest(
    string Name,
    string Container,
    string Codec,
    string Profile,
    string PixelFormat,
    int FrameCount,
    long SourceBytes,
    IReadOnlyList<string> SourceFrameSha256,
    string MediaFile,
    string MediaPath,
    FfmpegExpectedGeometry Geometry,
    FfmpegExpectedTiming Timing,
    FfmpegDecodeOptions Options,
    IReadOnlyList<FfmpegExpectedFrame> Frames,
    IReadOnlyList<FfmpegParityPng> ParityPngs,
    FfmpegExpectedFailure? Failure,
    FfmpegExpectedModel Model);

internal sealed record FfmpegExpectedGeometry(
    int EncodedWidth,
    int EncodedHeight,
    int DisplayWidth,
    int DisplayHeight,
    int DecodedWidth,
    int DecodedHeight,
    int StrideBytes,
    int RotationDegrees,
    int SampleAspectRatioNumerator,
    int SampleAspectRatioDenominator);

internal sealed record FfmpegExpectedTiming(
    int TimeBaseNumerator,
    int TimeBaseDenominator,
    double? NominalFramesPerSecond,
    long? DurationTicks);

internal sealed record FfmpegDecodeOptions(
    int MaximumWidth,
    int MaximumHeight,
    long MaximumFrameBytes,
    int DecoderThreads);

internal sealed record FfmpegExpectedFrame(
    int Number,
    long? Pts,
    long? EpochPts,
    int RgbLength,
    string RgbSha256,
    bool KeyFrame,
    IReadOnlyList<FfmpegExpectedBox> Boxes);

internal sealed record FfmpegExpectedBox(
    float X,
    float Y,
    float Width,
    float Height,
    int ClassId,
    string ClassName,
    float Confidence,
    float XTolerance,
    float YTolerance,
    float WidthTolerance,
    float HeightTolerance,
    float ConfidenceTolerance);

internal sealed record FfmpegParityPng(
    string File,
    string Path,
    int FrameNumber,
    string RgbSha256,
    int RgbLength);

internal sealed record FfmpegExpectedFailure(
    int NativeStatus,
    string Error,
    bool IsRetryable);

internal sealed record FfmpegExpectedModel(int Bytes, string Sha256);
