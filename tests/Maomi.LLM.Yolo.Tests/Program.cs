using System.Security.Cryptography;
using System.Text.Json.Nodes;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Models.Vision.Yolo;

if (args.FirstOrDefault() is "--benchmark" or "--benchmark-yolo")
{
    YoloBenchmark.Run(args[1..]);
    return;
}

if (args.FirstOrDefault() == "--accept-real-model")
{
    YoloRealModelAcceptance.Run(args[1..]);
    return;
}

if (args is ["--kernel-tests", var package])
{
    YoloKernelTests.Run(package);
    return;
}

if (args is ["--onnx-probe", var graphPath, ..])
{
    YoloOnnxGraphTests.Probe(graphPath, args.Contains("--bench", StringComparer.Ordinal));
    return;
}

var defaults = new YoloOptions();
YoloKernelTests.Activation();
YoloKernelTests.RepeatedRows();
YoloKernelTests.PanelParity();
YoloBenchmark.RunStatisticsTests();
YoloBenchmark.RunOptionParsingTests();
YoloBenchmark.RunReportPathTests();
YoloRealModelAcceptance.RunManifestTests();
Check(defaults.ConfidenceThreshold == 0.25f, "Default confidence threshold.");
Check(defaults.IouThreshold == 0.45f, "Default IoU threshold.");
Check(defaults.MaxDetections == 300, "Default maximum detections.");
defaults.Validate();

var assigned = new YoloOptions
{
    ConfidenceThreshold = 0.6f,
    IouThreshold = 0.3f,
    MaxDetections = 12,
};
Check(assigned.ConfidenceThreshold == 0.6f, "Assigned confidence threshold.");
Check(assigned.IouThreshold == 0.3f, "Assigned IoU threshold.");
Check(assigned.MaxDetections == 12, "Assigned maximum detections.");
assigned.Validate();
new YoloOptions { ConfidenceThreshold = 0, IouThreshold = 1, MaxDetections = YoloOptions.MaximumDetections }.Validate();

foreach (float value in new[] { -0.01f, 1.01f, float.NaN, float.PositiveInfinity, float.NegativeInfinity })
    ExpectArgument<ArgumentOutOfRangeException>(
        () => new YoloOptions { ConfidenceThreshold = value }.Validate(),
        nameof(YoloOptions.ConfidenceThreshold), "Invalid confidence threshold.");
foreach (float value in new[] { -0.01f, 1.01f, float.NaN, float.PositiveInfinity, float.NegativeInfinity })
    ExpectArgument<ArgumentOutOfRangeException>(
        () => new YoloOptions { IouThreshold = value }.Validate(),
        nameof(YoloOptions.IouThreshold), "Invalid IoU threshold.");
foreach (int value in new[] { -1, 0, YoloOptions.MaximumDetections + 1, int.MaxValue })
    ExpectArgument<ArgumentOutOfRangeException>(
        () => new YoloOptions { MaxDetections = value }.Validate(),
        nameof(YoloOptions.MaxDetections), "Invalid maximum detections.");

var box = new YoloBox(1, 2, 3, 4, 5, "cat", 0.9f);
Check(box == new YoloBox(1, 2, 3, 4, 5, "cat", 0.9f), "Box assignments and equality.");
Check((int)YoloPixelFormat.Rgb24 == 3, "RGB24 byte width.");

byte[] pixels = [10, 20, 30];
var image = new YoloImage(pixels, 1, 1, 3);
Check(image.Width == 1 && image.Height == 1 && image.StrideBytes == 3, "One-pixel dimensions and stride.");
Check(image.Pixels.SequenceEqual(pixels), "One-pixel buffer.");
image.Validate();

byte[] small = new byte[12];
ExpectArgument<ArgumentOutOfRangeException>(
    () => new YoloImage(small, 0, 1, 3), "width", "Zero width.");
ExpectArgument<ArgumentOutOfRangeException>(
    () => new YoloImage(small, 4097, 1, 12_291), "width", "Width over 4096.");
ExpectArgument<ArgumentOutOfRangeException>(
    () => new YoloImage(small, 1, 0, 3), "height", "Zero height.");
ExpectArgument<ArgumentOutOfRangeException>(
    () => new YoloImage(small, 1, 4097, 3), "height", "Height over 4096.");
ExpectArgument<ArgumentOutOfRangeException>(
    () => new YoloImage(small, 2, 2, 5), "stride", "Stride below RGB24 row width.");
ExpectArgument<ArgumentOutOfRangeException>(
    () =>
    {
        YoloImage invalid = default;
        invalid.Validate();
    },
    "width", "Default image.");

EngineException limit = Expect<EngineException>(
    () => new YoloImage(small, 1, 4096, int.MaxValue),
    "Oversized effective extent.");
Check(limit.Code == EngineError.InputLimitExceeded, "Oversized extent engine error.");
Check(limit.ObjectName == "image", "Oversized extent object name.");

ExpectArgument<ArgumentException>(
    () => new YoloImage(small.AsSpan(0, 11), 2, 2, 6), "pixels", "Short pixel buffer.");

Console.WriteLine("PASS YOLO contracts.");
Console.WriteLine("PASS YOLO benchmark statistics.");

YoloImageDecodeTests.RunDecoder();

RunMetadataTests();

RunPreprocessorTests();
YoloPreprocessorParity.Run();

Console.WriteLine("PASS YOLO preprocessing.");

RunPostProcessorTests();

Console.WriteLine("PASS YOLO postprocessing.");

YoloOnnxGraphTests.RunFixtures();

RunSessionTests();

YoloOnnxRuntimeTests.Run();

Console.WriteLine("PASS YOLO metadata.");

static void Check(bool condition, string message)
{
    if (!condition) throw new InvalidOperationException($"Test assertion failed: {message}");
}

static T Expect<T>(Action action, string message) where T : Exception
{
    try { action(); }
    catch (Exception error)
    {
        if (error.GetType() != typeof(T))
            throw new InvalidOperationException(
                $"Expected exact {typeof(T).Name}, got {error.GetType().Name}: {message}", error);
        return (T)error;
    }
    throw new InvalidOperationException($"Expected {typeof(T).Name}: {message}");
}

static T ExpectArgument<T>(Action action, string parameterName, string message) where T : ArgumentException
{
    T error = Expect<T>(action, message);
    if (error.ParamName != parameterName)
        throw new InvalidOperationException(
            $"Expected parameter {parameterName}, got {error.ParamName ?? "<null>"}: {message}");
    return error;
}

static void RunPreprocessorTests()
{
    var preprocessor = new YoloPreprocessor();

    byte[] widePixels = new byte[100 * 50 * 3];
    widePixels[0] = 255;
    var wideImage = new YoloImage(widePixels, 100, 50, 100 * 3);
    var wideInput = new float[3 * 640 * 640];
    YoloLetterbox wideLetterbox = preprocessor.Prepare(in wideImage, 640, wideInput, CancellationToken.None);
    Check(wideLetterbox.ModelWidth == 640 && wideLetterbox.ModelHeight == 640, "Letterbox model dimensions.");
    Check(Math.Abs(wideLetterbox.Scale - 6.4d) < 1e-12,
        "Letterbox source-to-model scale.");
    Check(wideLetterbox.PadLeft == 0 && wideLetterbox.PadTop == 160, "Letterbox centered padding.");
    Check(wideLetterbox.SourceWidth == 100 && wideLetterbox.SourceHeight == 50, "Letterbox source dimensions.");
    int widePlane = 640 * 640;
    int widePixel = 160 * 640;
    CheckClose(wideInput[widePixel], 1, 1e-6f, "Origin red pixel after letterbox resize.");
    Check(wideInput[widePlane + widePixel] == 0 && wideInput[2 * widePlane + widePixel] == 0,
        "RGB channel order at resized origin.");
    CheckClose(wideInput[159 * 640], YoloPreprocessor.NormalizedPadding, 1e-6f,
        "Official Ultralytics padding above resized image.");

    var modelBox = new YoloBox(0, 160, 64, 32, 7, "origin", 0.75f);
    YoloBox restored = preprocessor.Restore(modelBox, in wideLetterbox);
    CheckClose(restored.X, 0, 1e-6f, "Reverse mapped x.");
    CheckClose(restored.Y, 0, 1e-6f, "Reverse mapped y.");
    CheckClose(restored.Width, 10, 1e-6f, "Reverse mapped width.");
    CheckClose(restored.Height, 5, 1e-6f, "Reverse mapped height.");
    Check(restored.ClassId == modelBox.ClassId && restored.ClassName == modelBox.ClassName &&
        restored.Confidence == modelBox.Confidence, "Reverse mapping preserves classification fields.");

    var fractionalModelBox = new YoloBox(3.2f, 163.2f, 3.2f, 6.4f, 7, "fractional", 0.75f);
    YoloBox fractionalRestored = preprocessor.Restore(fractionalModelBox, in wideLetterbox);
    CheckClose(fractionalRestored.X, 0.5f, 1e-6f, "Reverse mapping preserves fractional x.");
    CheckClose(fractionalRestored.Y, 0.5f, 1e-6f, "Reverse mapping preserves fractional y.");
    CheckClose(fractionalRestored.Width, 0.5f, 1e-6f, "Reverse mapping preserves fractional width.");
    CheckClose(fractionalRestored.Height, 1, 1e-6f, "Reverse mapping preserves fractional height.");

    byte[] extremePixels = new byte[4096 * 3];
    var extremeImage = new YoloImage(extremePixels, 4096, 1, 4096 * 3);
    var extremeInput = new float[3 * 640 * 640];
    YoloLetterbox extreme = preprocessor.Prepare(in extremeImage, 640, extremeInput, CancellationToken.None);
    Check(extreme.PadLeft == 0 && extreme.PadTop == 319, "One-pixel short side stays nonzero.");
    var extremeModelBox = new YoloBox(19.2578125f, 319f, 10, 0.1f, 0, "extreme", 0.5f);
    YoloBox extremeRestored = preprocessor.Restore(extremeModelBox, in extreme);
    CheckClose(extremeRestored.X, 123.25f, 1e-6f, "Extreme aspect reverse mapped x.");
    CheckClose(extremeRestored.Y, 0, 1e-6f, "Extreme aspect reverse mapped y.");
    CheckClose(extremeRestored.Width, 64, 1e-6f, "Extreme aspect reverse mapped width.");
    CheckClose(extremeRestored.Height, 0.64f, 1e-6f,
        "Extreme aspect uses the theoretical gain.");

    byte[] rgbPixels = [255, 128, 64];
    var rgbImage = new YoloImage(rgbPixels, 1, 1, 3);
    var rgbInput = new float[3 * 2 * 2];
    preprocessor.Prepare(in rgbImage, 2, rgbInput, CancellationToken.None);
    int rgbPlane = 2 * 2;
    for (int index = 0; index < rgbPlane; index++)
    {
        CheckClose(rgbInput[index], 1, 1e-6f, "Normalized red plane.");
        CheckClose(rgbInput[rgbPlane + index], 128f / 255f, 1e-6f, "Normalized green plane.");
        CheckClose(rgbInput[2 * rgbPlane + index], 64f / 255f, 1e-6f, "Normalized blue plane.");
    }

    byte[] checkerPixels = [
        255, 0, 0, 0, 0, 255, 91, 92,
        0, 0, 255, 255, 0, 0, 93, 94,
    ];
    var checkerImage = new YoloImage(checkerPixels, 2, 2, 8);
    var checkerInput = new float[3 * 5 * 5];
    preprocessor.Prepare(in checkerImage, 5, checkerInput, CancellationToken.None);
    float[] expectedRed = [
        255, 229, 127, 25, 0,
        229, 209, 127, 46, 26,
        128, 127, 128, 127, 128,
        26, 46, 127, 209, 229,
        0, 25, 127, 229, 255,
    ];
    float[] expectedBlue = [
        0, 25, 127, 229, 255,
        26, 46, 127, 209, 229,
        128, 127, 128, 127, 128,
        229, 209, 127, 46, 26,
        255, 229, 127, 25, 0,
    ];
    for (int index = 0; index < expectedRed.Length; index++)
    {
        CheckClose(checkerInput[index], expectedRed[index] / 255f, 1e-6f,
            "OpenCV-style non-packed bilinear red plane.");
        Check(checkerInput[25 + index] == 0, "OpenCV-style non-packed bilinear green plane.");
        CheckClose(checkerInput[50 + index], expectedBlue[index] / 255f, 1e-6f,
            "OpenCV-style non-packed bilinear blue plane.");
    }

    byte[] roundedThreeByTwoPixels = [
        16, 240, 7, 48, 192, 31, 80, 144, 55,
        96, 112, 79, 128, 64, 103, 160, 16, 127,
    ];
    var roundedThreeByTwoImage = new YoloImage(roundedThreeByTwoPixels, 3, 2, 3 * 3);
    var roundedThreeByTwoInput = new float[3 * 4 * 4];
    YoloLetterbox roundedThreeByTwo = preprocessor.Prepare(
        in roundedThreeByTwoImage, 4, roundedThreeByTwoInput, CancellationToken.None);
    Check(roundedThreeByTwo.PadLeft == 0 && roundedThreeByTwo.PadTop == 0,
        "Three-by-two rounded vertical letterbox uses official asymmetric padding.");
    float[] roundedThreeByTwoRed = [
        16, 36, 60, 80,
        56, 76, 100, 120,
        96, 116, 140, 160,
        114, 114, 114, 114,
    ];
    float[] roundedThreeByTwoGreen = [
        240, 210, 174, 144,
        176, 146, 110, 80,
        112, 82, 46, 16,
        114, 114, 114, 114,
    ];
    float[] roundedThreeByTwoBlue = [
        7, 22, 40, 55,
        43, 58, 76, 91,
        79, 94, 112, 127,
        114, 114, 114, 114,
    ];
    CheckNormalizedPlane(roundedThreeByTwoInput, 16, 0, roundedThreeByTwoRed,
        "Three-by-two effective-axis red samples.");
    CheckNormalizedPlane(roundedThreeByTwoInput, 16, 1, roundedThreeByTwoGreen,
        "Three-by-two effective-axis green samples.");
    CheckNormalizedPlane(roundedThreeByTwoInput, 16, 2, roundedThreeByTwoBlue,
        "Three-by-two effective-axis blue samples.");

    var theoreticalGainBox = new YoloBox(0, 0, 4, 2, 0, "gain", 0.5f);
    YoloBox theoreticalGainRestored = preprocessor.Restore(
        theoreticalGainBox, in roundedThreeByTwo);
    CheckClose(theoreticalGainRestored.Width, 3, 1e-6f,
        "Restoration uses theoretical width gain.");
    CheckClose(theoreticalGainRestored.Height, 1.5f, 1e-6f,
        "Restoration uses theoretical gain instead of rounded resize extent.");

    byte[] roundedTwoByThreePixels = [
        24, 224, 8, 88, 160, 48,
        72, 176, 40, 136, 112, 80,
        120, 128, 72, 184, 64, 112,
    ];
    var roundedTwoByThreeImage = new YoloImage(roundedTwoByThreePixels, 2, 3, 2 * 3);
    var roundedTwoByThreeInput = new float[3 * 4 * 4];
    YoloLetterbox roundedTwoByThree = preprocessor.Prepare(
        in roundedTwoByThreeImage, 4, roundedTwoByThreeInput, CancellationToken.None);
    Check(roundedTwoByThree.PadLeft == 0 && roundedTwoByThree.PadTop == 0,
        "Two-by-three rounded horizontal letterbox uses official asymmetric padding.");
    float[] roundedTwoByThreeRed = [
        24, 56, 88, 114,
        54, 86, 118, 114,
        90, 122, 154, 114,
        120, 152, 184, 114,
    ];
    float[] roundedTwoByThreeGreen = [
        224, 192, 160, 114,
        194, 162, 130, 114,
        158, 126, 94, 114,
        128, 96, 64, 114,
    ];
    float[] roundedTwoByThreeBlue = [
        8, 28, 48, 114,
        28, 48, 68, 114,
        52, 72, 92, 114,
        72, 92, 112, 114,
    ];
    CheckNormalizedPlane(roundedTwoByThreeInput, 16, 0, roundedTwoByThreeRed,
        "Two-by-three effective-axis red samples.");
    CheckNormalizedPlane(roundedTwoByThreeInput, 16, 1, roundedTwoByThreeGreen,
        "Two-by-three effective-axis green samples.");
    CheckNormalizedPlane(roundedTwoByThreeInput, 16, 2, roundedTwoByThreeBlue,
        "Two-by-three effective-axis blue samples.");

    byte[] downsamplePixels = new byte[5 * 5 * 3];
    for (int y = 0; y < 5; y++)
        for (int x = 0; x < 5; x++)
            downsamplePixels[(y * 5 + x) * 3] = checked((byte)(30 * (x + y)));
    var downsampleImage = new YoloImage(downsamplePixels, 5, 5, 5 * 3);
    var downsampleInput = new float[3 * 2 * 2];
    preprocessor.Prepare(in downsampleImage, 2, downsampleInput, CancellationToken.None);
    float[] expectedDownsampleRed = [45f / 255f, 120f / 255f, 120f / 255f, 195f / 255f];
    for (int index = 0; index < expectedDownsampleRed.Length; index++)
        CheckClose(downsampleInput[index], expectedDownsampleRed[index], 1e-6f,
            "Center-aligned bilinear downsampling red plane.");

    byte[] roundedGeometryPixels = new byte[3 * 2 * 3];
    var roundedGeometryImage = new YoloImage(roundedGeometryPixels, 3, 2, 3 * 3);
    var roundedGeometryInput = new float[3 * 4 * 4];
    YoloLetterbox roundedGeometry = preprocessor.Prepare(in roundedGeometryImage, 4, roundedGeometryInput,
        CancellationToken.None);
    Check(Math.Abs(roundedGeometry.Scale - 4d / 3d) < 1e-12,
        "Letterbox scale remains the theoretical ratio.");
    Check(roundedGeometry.PadLeft == 0 && roundedGeometry.PadTop == 0,
        "Rounded discrete resized extent uses official asymmetric odd padding.");
    var roundedGeometryModelBox = new YoloBox(0, 0, 4, 3, 0, "rounded", 0.5f);
    YoloBox roundedGeometryRestored = preprocessor.Restore(
        roundedGeometryModelBox, in roundedGeometry);
    CheckClose(roundedGeometryRestored.X, 0, 1e-6f, "Rounded geometry reverse mapped x.");
    CheckClose(roundedGeometryRestored.Y, 0, 1e-6f, "Rounded geometry reverse mapped y.");
    CheckClose(roundedGeometryRestored.Width, 3, 1e-6f,
        "Rounded geometry reverse mapped width.");
    CheckClose(roundedGeometryRestored.Height, 2, 1e-6f,
        "Rounded geometry clips XYXY restoration to the source.");

    byte[] tieEvenDownPixels = Enumerable.Repeat((byte)255, 8 * 4 * 3).ToArray();
    var tieEvenDownImage = new YoloImage(tieEvenDownPixels, 8, 4, 8 * 3);
    var tieEvenDownInput = new float[3 * 5 * 5];
    YoloLetterbox tieEvenDown = preprocessor.Prepare(
        in tieEvenDownImage, 5, tieEvenDownInput, CancellationToken.None);
    Check(tieEvenDown.PadLeft == 0 && tieEvenDown.PadTop == 1,
        "Two-point-five resized height uses ties-to-even rounding.");
    CheckPaddingRows(tieEvenDownInput, 5, 0, 0, "ties-to-even top padding");
    CheckPaddingRows(tieEvenDownInput, 5, 3, 4, "ties-to-even bottom padding");
    for (int row = 1; row <= 2; row++)
        for (int x = 0; x < 5; x++)
            CheckClose(tieEvenDownInput[row * 5 + x], 1, 1e-6f,
                "Ties-to-even resized pixels.");

    byte[] tieEvenUpPixels = Enumerable.Repeat((byte)255, 10 * 7 * 3).ToArray();
    var tieEvenUpImage = new YoloImage(tieEvenUpPixels, 10, 7, 10 * 3);
    var tieEvenUpInput = new float[3 * 5 * 5];
    YoloLetterbox tieEvenUp = preprocessor.Prepare(
        in tieEvenUpImage, 5, tieEvenUpInput, CancellationToken.None);
    Check(tieEvenUp.PadLeft == 0 && tieEvenUp.PadTop == 0,
        "Three-point-five resized height uses ties-to-even rounding.");
    CheckPaddingRows(tieEvenUpInput, 5, 4, 4, "ties-to-even lower padding");
    for (int row = 0; row < 4; row++)
        for (int x = 0; x < 5; x++)
            CheckClose(tieEvenUpInput[row * 5 + x], 1, 1e-6f,
                "Ties-to-even upper resized pixels.");

    byte[] allocationPixels = [255, 128, 64, 1, 2, 3];
    var allocationImage = new YoloImage(allocationPixels, 2, 1, 6);
    var allocationInput = new float[3 * 8 * 8];
    preprocessor.Prepare(in allocationImage, 8, allocationInput, CancellationToken.None);
    long allocationsBefore = GC.GetAllocatedBytesForCurrentThread();
    for (int iteration = 0; iteration < 32; iteration++)
        preprocessor.Prepare(in allocationImage, 8, allocationInput, CancellationToken.None);
    long allocated = GC.GetAllocatedBytesForCurrentThread() - allocationsBefore;
    Check(allocated == 0, "Warmed repeated preprocessing allocates zero bytes.");

    var reusedInput = Enumerable.Repeat(float.NaN, 3 * 4 * 4).ToArray();
    byte[] squarePixels = [255, 0, 0];
    var squareImage = new YoloImage(squarePixels, 1, 1, 3);
    preprocessor.Prepare(in squareImage, 4, reusedInput, CancellationToken.None);

    byte[] horizontalPixels = [
        255, 0, 0,
        255, 0, 0,
        255, 0, 0,
    ];
    var horizontalImage = new YoloImage(horizontalPixels, 3, 1, 9);
    YoloLetterbox horizontal = preprocessor.Prepare(in horizontalImage, 4, reusedInput, CancellationToken.None);
    Check(horizontal.PadLeft == 0 && horizontal.PadTop == 1, "Deterministic odd vertical padding.");
    CheckPaddingRows(reusedInput, 4, 0, 0, "official top padding");
    for (int x = 0; x < 4; x++)
        CheckClose(reusedInput[4 + x], 1, 1e-6f, "Covered odd-padded top row image pixels.");
    CheckPaddingRows(reusedInput, 4, 2, 3, "official bottom padding");

    byte[] verticalPixels = [
        0, 255, 0,
        0, 255, 0,
        0, 255, 0,
    ];
    var verticalImage = new YoloImage(verticalPixels, 1, 3, 3);
    YoloLetterbox vertical = preprocessor.Prepare(in verticalImage, 4, reusedInput, CancellationToken.None);
    Check(vertical.PadLeft == 1 && vertical.PadTop == 0, "Deterministic odd horizontal padding.");
    for (int y = 0; y < 4; y++)
    {
        CheckClose(reusedInput[y * 4], YoloPreprocessor.NormalizedPadding, 1e-6f,
            "Official left padding.");
        CheckClose(reusedInput[y * 4 + 2], YoloPreprocessor.NormalizedPadding, 1e-6f,
            "Official right padding.");
        CheckClose(reusedInput[y * 4 + 3], YoloPreprocessor.NormalizedPadding, 1e-6f,
            "Official far-right padding.");
        Check(reusedInput[16 + y * 4 + 1] > 0.999f, "Green image remains in the centered column.");
    }

    var leftPaddedModelBox = new YoloBox(1.25f, 1, 0.5f, 2, 0, "left", 0.5f);
    YoloBox leftPaddedRestored = preprocessor.Restore(leftPaddedModelBox, in vertical);
    CheckClose(leftPaddedRestored.X, 0.1875f, 1e-6f,
        "Left padding uses the theoretical inverse gain for x.");
    CheckClose(leftPaddedRestored.Width, 0.375f, 1e-6f,
        "Left padding uses the theoretical inverse gain for width.");

    var outsideModelBox = new YoloBox(-0.25f, -1, 10, 10, 0, "outside", 0.5f);
    YoloBox outsideRestored = preprocessor.Restore(outsideModelBox, in vertical);
    CheckClose(outsideRestored.X, 0, 1e-6f, "Restored x1 clips to source.");
    CheckClose(outsideRestored.Y, 0, 1e-6f, "Restored y1 clips to source.");
    CheckClose(outsideRestored.Width, 1, 1e-6f, "Restored x2 clips before width reconstruction.");
    CheckClose(outsideRestored.Height, 3, 1e-6f, "Restored y2 clips before height reconstruction.");

    byte[] onePixel = [255, 0, 0];
    foreach (int modelSize in new[] { -1, 0, 641, int.MaxValue, int.MinValue })
    {
        int invalidModelSize = modelSize;
        ExpectArgument<ArgumentOutOfRangeException>(
            () => preprocessor.Prepare(new YoloImage(onePixel, 1, 1, 3), invalidModelSize,
                new float[3], CancellationToken.None),
            "modelSize", "Invalid model size.");
    }
    ExpectArgument<ArgumentException>(
        () => preprocessor.Prepare(new YoloImage(onePixel, 1, 1, 3), 2,
            new float[3 * 2 * 2 - 1], CancellationToken.None),
        "input", "Short model input.");
    ExpectArgument<ArgumentException>(
        () => preprocessor.Prepare(new YoloImage(onePixel, 1, 1, 3), 2,
            new float[3 * 2 * 2 + 1], CancellationToken.None),
        "input", "Long model input.");

    ExpectArgument<ArgumentOutOfRangeException>(
        () =>
        {
            YoloImage invalid = default;
            preprocessor.Prepare(in invalid, 2, new float[3 * 2 * 2], CancellationToken.None);
        },
        "width", "Default preprocessing image.");

    byte[] inLoopPixels = new byte[640 * 640 * 3];
    for (int offset = 0; offset < inLoopPixels.Length; offset += 3)
        inLoopPixels[offset] = 255;
    var inLoopInput = new float[3 * 640 * 640];
    using var inLoopCancellation = new CancellationTokenSource();
    var checkpoint = new CancelYoloPreprocessorAtRow(inLoopCancellation, 1);
    var checkpointPreprocessor = new YoloPreprocessor(checkpoint);
    Check(!inLoopCancellation.IsCancellationRequested, "Scheduled cancellation starts uncanceled.");
    OperationCanceledException inLoopError = Expect<OperationCanceledException>(() =>
    {
        var loopImage = new YoloImage(inLoopPixels, 640, 640, 640 * 3);
        checkpointPreprocessor.Prepare(in loopImage, 640, inLoopInput, inLoopCancellation.Token);
    }, "Preprocessing observes cancellation scheduled in resize loop.");
    Check(checkpoint.RowsSeen == 2, "Cancellation is scheduled after resize-loop entry.");
    Check(inLoopError.CancellationToken == inLoopCancellation.Token,
        "In-loop preprocessing cancellation token.");

    using var cancelled = new CancellationTokenSource();
    cancelled.Cancel();
    OperationCanceledException cancellation = Expect<OperationCanceledException>(
        () => preprocessor.Prepare(new YoloImage(onePixel, 1, 1, 3), 2,
            new float[3 * 2 * 2], cancelled.Token),
        "Preprocessing cancellation.");
    Check(cancellation.CancellationToken == cancelled.Token, "Preprocessing cancellation token.");
}

static void CheckClose(float actual, float expected, float tolerance, string message)
{
    if (!float.IsFinite(actual) || MathF.Abs(actual - expected) > tolerance)
        throw new InvalidOperationException($"Test assertion failed: {message}; expected {expected}, got {actual}.");
}

static void CheckNormalizedPlane(float[] input, int planeSize, int channel, float[] expectedByteValues,
    string message)
{
    for (int index = 0; index < expectedByteValues.Length; index++)
        CheckClose(input[channel * planeSize + index], expectedByteValues[index] / 255f, 1e-6f,
            $"{message}, index {index}.");
}

static void CheckPaddingRows(float[] input, int modelSize, int firstRow, int lastRow, string message)
{
    int plane = modelSize * modelSize;
    for (int channel = 0; channel < 3; channel++)
        for (int row = firstRow; row <= lastRow; row++)
            for (int column = 0; column < modelSize; column++)
                CheckClose(input[channel * plane + row * modelSize + column],
                    YoloPreprocessor.NormalizedPadding, 1e-6f, message);
}

static void RunPostProcessorTests()
{
    var postprocessor = new YoloPostProcessor();
    string[] names = CreateYoloNames(80);
    var options = new YoloOptions
    {
        ConfidenceThreshold = 0.25f,
        IouThreshold = 0.45f,
        MaxDetections = 300,
    };
    options.Validate();

    float[] channelMajor = CreateChannelMajorValues(84, 2);
    SetChannelMajorProposal(channelMajor, 84, 2, 0, 20, 30, 10, 20, 4, 0, 0.9f);
    SetChannelMajorProposal(channelMajor, 84, 2, 1, 100, 120, 40, 20, 4, 1, 0.8f);
    float[] channelMajorSnapshot = (float[])channelMajor.Clone();
    YoloBox[] channelMajorBoxes = postprocessor.Process(
        new YoloOutput(channelMajor, [1, 84, 2]), names, options);
    Check(channelMajorBoxes.Length == 2, "Channel-major candidate count.");
    CheckBox(channelMajorBoxes[0], 15, 20, 10, 20, 0, "person", 0.9f,
        "Channel-major person box.");
    CheckBox(channelMajorBoxes[1], 80, 110, 40, 20, 1, "car", 0.8f,
        "Channel-major car box.");
    Check(channelMajor.AsSpan().SequenceEqual(channelMajorSnapshot),
        "Postprocessing does not mutate channel-major ONNX input.");

    // A partial last tile includes a same-score class tie and a threshold tie.
    const int count = 521;
    var tiled = new float[84 * count];
    for (int i = 0; i < count; i++)
        SetChannelMajorProposal(tiled, 84, count, i, i * 10, 5, 4, 4, 4, 79,
            i is 255 or 256 or 520 ? 0.25f : 0.24f);
    tiled[(4 + 2) * count + 520] = 0.25f;
    var filtered = postprocessor.Process(tiled, [1, 84, count], names, new YoloOptions());
    Check(filtered.Length == 3 && filtered[0].ClassId == 79 && filtered[1].ClassId == 79 &&
        filtered[2].ClassId == 2 && filtered[2].X == 5198, "Tiled maxima preserve ties and tails.");
    foreach (int offset in new[] { 4 * count + 3, 83 * count + 519, 83 * count + 520 })
    {
        float saved = tiled[offset];
        tiled[offset] = float.NaN;
        Expect<InvalidDataException>(() => postprocessor.Process(tiled, [1, 84, count], names),
            "A low-score tile cannot hide a nonfinite class.");
        tiled[offset] = saved;
    }

    float[] proposalMajor = CreateProposalMajorValues(2, 84);
    SetProposalMajorProposal(proposalMajor, 2, 84, 0, 20, 30, 10, 20, 4, 0, 0.9f);
    SetProposalMajorProposal(proposalMajor, 2, 84, 1, 100, 120, 40, 20, 4, 1, 0.8f);
    float[] proposalMajorSnapshot = (float[])proposalMajor.Clone();
    YoloBox[] proposalMajorBoxes = postprocessor.Process(
        new YoloOutput(proposalMajor, [1, 2, 84]), names, options);
    Check(proposalMajorBoxes.Length == 2, "Proposal-major candidate count.");
    CheckBox(proposalMajorBoxes[0], 15, 20, 10, 20, 0, "person", 0.9f,
        "Proposal-major person box.");
    CheckBox(proposalMajorBoxes[1], 80, 110, 40, 20, 1, "car", 0.8f,
        "Proposal-major car box.");
    Check(proposalMajor.AsSpan().SequenceEqual(proposalMajorSnapshot),
        "Postprocessing does not mutate proposal-major ONNX input.");

    float[] objectness = CreateChannelMajorValues(85, 2);
    SetChannelMajorProposal(objectness, 85, 2, 0, 20, 30, 10, 20, 5, 0, 0.8f, 0.5f);
    SetChannelMajorProposal(objectness, 85, 2, 1, 100, 120, 40, 20, 5, 1, 0.75f, 0.8f);
    YoloBox[] objectnessBoxes = postprocessor.Process(
        new YoloOutput(objectness, [1, 85, 2]), names, options);
    Check(objectnessBoxes.Length == 2, "YOLOv5 objectness candidate count.");
    CheckBox(objectnessBoxes[0], 80, 110, 40, 20, 1, "car", 0.6f,
        "YOLOv5 objectness and class score product ordering.");
    CheckBox(objectnessBoxes[1], 15, 20, 10, 20, 0, "person", 0.4f,
        "YOLOv5 person score product.");

    float[] proposalMajorObjectness = CreateProposalMajorValues(2, 85);
    SetProposalMajorProposal(proposalMajorObjectness, 2, 85, 0, 20, 30, 10, 20,
        5, 0, 0.8f, 0.5f);
    SetProposalMajorProposal(proposalMajorObjectness, 2, 85, 1, 100, 120, 40, 20,
        5, 1, 0.75f, 0.8f);
    YoloBox[] proposalMajorObjectnessBoxes = postprocessor.Process(
        new YoloOutput(proposalMajorObjectness, [1, 2, 85]), names, options);
    Check(proposalMajorObjectnessBoxes.Length == 2,
        "Proposal-major YOLOv5 objectness candidate count.");
    CheckBox(proposalMajorObjectnessBoxes[0], 80, 110, 40, 20, 1, "car", 0.6f,
        "Proposal-major YOLOv5 class score ordering.");
    CheckBox(proposalMajorObjectnessBoxes[1], 15, 20, 10, 20, 0, "person", 0.4f,
        "Proposal-major YOLOv5 person score product.");

    float[] channelMajorSix = CreateChannelMajorValues(84, 6);
    for (int proposal = 0; proposal < 6; proposal++)
        SetChannelMajorProposal(channelMajorSix, 84, 6, proposal, proposal * 10 + 5,
            5, 4, 4, 4, proposal == 0 ? 0 : 1, proposal == 0 ? 0.9f : 0);
    var channelMajorSixOutput = new YoloOutput(channelMajorSix, [1, 84, 6]);
    Check(channelMajorSixOutput.SelectLayout(names.Length) == YoloOutputLayout.ChannelMajor,
        "[1,84,6] selects valid channel-major raw layout.");
    YoloBox[] channelMajorSixBoxes = postprocessor.Process(channelMajorSixOutput, names, options);
    Check(channelMajorSixBoxes.Length == 1, "[1,84,6] candidate filtering.");
    CheckBox(channelMajorSixBoxes[0], 3, 3, 4, 4, 0, "person", 0.9f,
        "[1,84,6] channel-major coordinates.");

    string[] twoNames = ["person", "car"];
    float[] twoClassChannelMajor = CreateChannelMajorValues(6, 2);
    twoClassChannelMajor[0] = 20;
    twoClassChannelMajor[2] = 30;
    twoClassChannelMajor[4] = 10;
    twoClassChannelMajor[6] = 20;
    twoClassChannelMajor[8] = 0.9f;
    twoClassChannelMajor[1] = 100;
    twoClassChannelMajor[3] = 120;
    twoClassChannelMajor[5] = 40;
    twoClassChannelMajor[7] = 20;
    twoClassChannelMajor[11] = 0.8f;
    var twoClassChannelMajorOutput = new YoloOutput(twoClassChannelMajor, [1, 6, 2]);
    Check(twoClassChannelMajorOutput.SelectLayout(twoNames.Length) == YoloOutputLayout.ChannelMajor,
        "[1,6,2] remains valid two-class channel-major raw output.");
    YoloBox[] twoClassChannelMajorBoxes = postprocessor.Process(
        twoClassChannelMajorOutput, twoNames, options);
    Check(twoClassChannelMajorBoxes.Length == 2,
        "[1,6,2] two-class channel-major candidate count.");

    NotSupportedException ambiguousRaw = Expect<NotSupportedException>(() => postprocessor.Process(
        new YoloOutput(new float[2 * 6], [1, 2, 6]), twoNames, options),
        "Reject ambiguous proposal-major two-class output.");
    Check(ambiguousRaw.Message.Contains("ambiguous", StringComparison.OrdinalIgnoreCase),
        "Ambiguous two-class raw output error explains the safety decision.");

    float[] thresholdValues = CreateChannelMajorValues(84, 2);
    SetChannelMajorProposal(thresholdValues, 84, 2, 0, 10, 10, 4, 6, 4, 0, 0.25f);
    SetChannelMajorProposal(thresholdValues, 84, 2, 1, 20, 20, 4, 6, 4, 1, 0.249f);
    YoloBox[] thresholdBoxes = postprocessor.Process(
        new YoloOutput(thresholdValues, [1, 84, 2]), names, options);
    Check(thresholdBoxes.Length == 1, "Confidence filtering is inclusive at the threshold.");
    CheckBox(thresholdBoxes[0], 8, 7, 4, 6, 0, "person", 0.25f,
        "Confidence threshold boundary box.");

    float[] nmsValues = CreateChannelMajorValues(84, 3);
    SetChannelMajorProposal(nmsValues, 84, 3, 0, 5, 5, 10, 10, 4, 0, 0.95f);
    SetChannelMajorProposal(nmsValues, 84, 3, 1, 6, 5, 10, 10, 4, 0, 0.9f);
    SetChannelMajorProposal(nmsValues, 84, 3, 2, 5, 5, 10, 10, 4, 1, 0.85f);
    YoloBox[] nmsBoxes = postprocessor.Process(
        new YoloOutput(nmsValues, [1, 84, 3]), names, options);
    Check(nmsBoxes.Length == 2, "Class-aware NMS retains different classes.");
    CheckBox(nmsBoxes[0], 0, 0, 10, 10, 0, "person", 0.95f,
        "Highest-confidence same-class box retained.");
    CheckBox(nmsBoxes[1], 0, 0, 10, 10, 1, "car", 0.85f,
        "Overlapping different-class box retained.");

    var cappedOptions = options with { MaxDetections = 1 };
    YoloBox[] cappedBoxes = postprocessor.Process(
        new YoloOutput(nmsValues, [1, 84, 3]), names, cappedOptions);
    Check(cappedBoxes.Length == 1, "Maximum detection cap.");
    CheckBox(cappedBoxes[0], 0, 0, 10, 10, 0, "person", 0.95f,
        "Maximum detection cap keeps the highest confidence result.");

    float[] equalConfidence = CreateChannelMajorValues(84, 2);
    SetChannelMajorProposal(equalConfidence, 84, 2, 0, 10, 10, 2, 2, 4, 0, 0.7f);
    SetChannelMajorProposal(equalConfidence, 84, 2, 1, 20, 20, 2, 2, 4, 1, 0.7f);
    YoloBox[] equalConfidenceBoxes = postprocessor.Process(
        new YoloOutput(equalConfidence, [1, 84, 2]), names, options);
    Check(equalConfidenceBoxes.Length == 2, "Equal-confidence candidate count.");
    CheckBox(equalConfidenceBoxes[0], 9, 9, 2, 2, 0, "person", 0.7f,
        "Equal confidence preserves proposal order for the first label.");
    CheckBox(equalConfidenceBoxes[1], 19, 19, 2, 2, 1, "car", 0.7f,
        "Equal confidence preserves proposal order for the second label.");

    float[] exactIou = CreateChannelMajorValues(84, 2);
    SetChannelMajorProposal(exactIou, 84, 2, 0, 1, 1, 2, 2, 4, 0, 0.9f);
    SetChannelMajorProposal(exactIou, 84, 2, 1, 1.5f, 1, 1, 2, 4, 0, 0.8f);
    YoloBox[] exactIouBoxes = postprocessor.Process(
        new YoloOutput(exactIou, [1, 84, 2]), names, options with { IouThreshold = 0.5f });
    Check(exactIouBoxes.Length == 2, "Exact IoU threshold equality is not suppressed.");

    float[] extremeIou = CreateChannelMajorValues(84, 2);
    SetChannelMajorProposal(extremeIou, 84, 2, 0, float.MaxValue, float.MaxValue,
        1, 1, 4, 0, 0.9f);
    SetChannelMajorProposal(extremeIou, 84, 2, 1, float.MaxValue, float.MaxValue,
        1, 1, 4, 0, 0.8f);
    YoloBox[] extremeIouBoxes = postprocessor.Process(
        new YoloOutput(extremeIou, [1, 84, 2]), names, options);
    Check(extremeIouBoxes.Length == 1, "Extreme identical boxes have IoU one.");
    CheckBox(extremeIouBoxes[0], float.MaxValue, float.MaxValue, 1, 1, 0, "person", 0.9f,
        "Extreme finite coordinate box.");

    float[] nonFiniteCoordinate = CreateChannelMajorValues(84, 1);
    SetChannelMajorProposal(nonFiniteCoordinate, 84, 1, 0, float.NaN, 10, 4, 4, 4, 0, 0.8f);
    Expect<InvalidDataException>(() => postprocessor.Process(
        new YoloOutput(nonFiniteCoordinate, [1, 84, 1]), names, options),
        "Reject NaN coordinate.");

    float[] nonFiniteScore = CreateChannelMajorValues(84, 1);
    SetChannelMajorProposal(nonFiniteScore, 84, 1, 0, 10, 10, 4, 4, 4, 0, 0.8f);
    nonFiniteScore[10 * 1] = float.NaN;
    Expect<InvalidDataException>(() => postprocessor.Process(
        new YoloOutput(nonFiniteScore, [1, 84, 1]), names, options),
        "Reject NaN class score even when another class wins.");
    SetChannelMajorProposal(nonFiniteScore, 84, 1, 0, 10, 10, 4, 4, 4, 0, float.PositiveInfinity);
    Expect<InvalidDataException>(() => postprocessor.Process(
        new YoloOutput(nonFiniteScore, [1, 84, 1]), names, options),
        "Reject infinite confidence.");

    foreach (float invalidWidth in new[] { 0f, -1f })
    {
        float[] invalidSize = CreateChannelMajorValues(84, 1);
        SetChannelMajorProposal(invalidSize, 84, 1, 0, 10, 10, invalidWidth, 4, 4, 0, 0.8f);
        Expect<InvalidDataException>(() => postprocessor.Process(
            new YoloOutput(invalidSize, [1, 84, 1]), names, options),
            "Reject nonpositive width.");
    }
    float[] invalidHeight = CreateChannelMajorValues(84, 1);
    SetChannelMajorProposal(invalidHeight, 84, 1, 0, 10, 10, 4, -1, 4, 0, 0.8f);
    Expect<InvalidDataException>(() => postprocessor.Process(
        new YoloOutput(invalidHeight, [1, 84, 1]), names, options),
        "Reject negative height.");

    Expect<InvalidDataException>(() =>
    {
        _ = new YoloOutput([], [1, 84]);
    }, "Reject output shape rank other than three.");
    Expect<InvalidDataException>(() =>
    {
        _ = new YoloOutput([], [2, 84, 1]);
    }, "Reject output batch other than one.");
    Expect<InvalidDataException>(() =>
    {
        _ = new YoloOutput([], [1, 84, 0]);
    }, "Reject nonpositive output dimension.");
    InvalidDataException dimensionLimit = Expect<InvalidDataException>(() =>
    {
        _ = new YoloOutput([], [1, int.MaxValue, int.MaxValue]);
    }, "Reject output dimensions over the practical limit.");
    Check(dimensionLimit.Message.Contains("limit", StringComparison.OrdinalIgnoreCase),
        "Dimension limit diagnostic reaches the dimension check.");
    InvalidDataException shapeOverflow = Expect<InvalidDataException>(() =>
    {
        _ = new YoloOutput([], [1, YoloOutput.MaximumProposals, YoloOutput.MaximumProposals]);
    }, "Reject output shape product overflow.");
    Check(shapeOverflow.Message.Contains("overflow", StringComparison.OrdinalIgnoreCase),
        "Shape product diagnostic reaches the overflow check.");
    Expect<InvalidDataException>(() =>
    {
        _ = new YoloOutput(new float[YoloOutput.MaximumProposals + 1],
            [1, 1, YoloOutput.MaximumProposals + 1]);
    }, "Reject output proposal count over the bounded limit.");
    Expect<InvalidDataException>(() =>
    {
        _ = new YoloOutput(new float[83], [1, 84, 1]);
    }, "Reject output value length mismatch.");
    Expect<InvalidDataException>(() => postprocessor.Process(
        new YoloOutput(new float[83 * 2], [1, 83, 2]), names, options),
        "Reject incompatible output layout.");
    Expect<InvalidDataException>(() => postprocessor.Process(
        new YoloOutput(new float[84 * 84], [1, 84, 84]), names, options),
        "Reject ambiguous output layout.");

    NotSupportedException endToEnd = Expect<NotSupportedException>(() => postprocessor.Process(
        new YoloOutput(new float[300 * 6], [1, 300, 6]), names, options),
        "Reject normal YOLOv10-like end-to-end output.");
    Check(endToEnd.Message.Contains("[1,300,6]", StringComparison.Ordinal),
        "YOLOv10 error includes the exact shape.");

    const int standardProposals = 8400;
    float[] standardBudgetValues = CreateChannelMajorValues(84, standardProposals);
    Array.Fill(standardBudgetValues, 1f, 2 * standardProposals, standardProposals);
    Array.Fill(standardBudgetValues, 1f, 3 * standardProposals, standardProposals);
    Array.Fill(standardBudgetValues, 0.9f, 4 * standardProposals, standardProposals);
    YoloBox[] standardBudgetBoxes = postprocessor.Process(
        new YoloOutput(standardBudgetValues, [1, 84, standardProposals]), names, options);
    Check(standardBudgetBoxes.Length == 1, "Default 8400 by 300 NMS budget is admitted.");
    Check(options.MaxDetections * (long)standardProposals -
        options.MaxDetections * ((long)options.MaxDetections + 1) / 2 <=
        YoloPostProcessor.MaximumNmsComparisons,
        "Default NMS budget fits the documented work limit.");

    const int boundaryProposals = 4_000;
    float[] boundaryBudgetValues = CreateChannelMajorValues(84, boundaryProposals);
    Array.Fill(boundaryBudgetValues, 1f, 2 * boundaryProposals, boundaryProposals);
    Array.Fill(boundaryBudgetValues, 1f, 3 * boundaryProposals, boundaryProposals);
    Array.Fill(boundaryBudgetValues, 0.9f, 4 * boundaryProposals, boundaryProposals);
    long boundaryComparisons = (long)boundaryProposals * boundaryProposals -
        boundaryProposals * ((long)boundaryProposals + 1) / 2;
    Check(boundaryComparisons == 7_998_000L, "4000 by 4000 NMS work uses the triangular bound.");
    Check(boundaryComparisons <= YoloPostProcessor.MaximumNmsComparisons,
        "4000 by 4000 NMS work fits the comparison budget.");
    YoloBox[] boundaryBudgetBoxes = postprocessor.Process(
        new YoloOutput(boundaryBudgetValues, [1, 84, boundaryProposals]), names,
        options with { MaxDetections = boundaryProposals });
    Check(boundaryBudgetBoxes.Length == 1, "4000 by 4000 NMS budget is admitted.");

    const int overBudgetProposals = 70_993;
    const int overBudgetDetections = 141;
    float[] overBudgetValues = CreateChannelMajorValues(84, overBudgetProposals);
    Array.Fill(overBudgetValues, 1f, 2 * overBudgetProposals, overBudgetProposals);
    Array.Fill(overBudgetValues, 1f, 3 * overBudgetProposals, overBudgetProposals);
    Array.Fill(overBudgetValues, 0.9f, 4 * overBudgetProposals, overBudgetProposals);
    long overBudgetComparisons = (long)overBudgetProposals * overBudgetDetections -
        overBudgetDetections * ((long)overBudgetDetections + 1) / 2;
    Check(overBudgetComparisons == YoloPostProcessor.MaximumNmsComparisons + 2,
        "Over-budget fixture is immediately above the comparison cap.");
    var overBudgetOptions = options with { MaxDetections = overBudgetDetections };
    InvalidDataException nmsBudget = Expect<InvalidDataException>(() => postprocessor.Process(
        new YoloOutput(overBudgetValues, [1, 84, overBudgetProposals]), names, overBudgetOptions),
        "Reject NMS work over the strict comparison budget.");
    Check(nmsBudget.Message.Contains(YoloPostProcessor.MaximumNmsComparisons.ToString(
        System.Globalization.CultureInfo.InvariantCulture), StringComparison.Ordinal),
        "NMS budget error documents the maximum comparison count.");

    ExpectArgument<ArgumentOutOfRangeException>(() => postprocessor.Process(
        new YoloOutput(channelMajor, [1, 84, 2]), names,
        new YoloOptions { MaxDetections = 0 }), "MaxDetections",
        "Postprocessing validates options.");

    using var cancelled = new CancellationTokenSource();
    cancelled.Cancel();
    OperationCanceledException cancellation = Expect<OperationCanceledException>(() =>
        postprocessor.Process(new YoloOutput(channelMajor, [1, 84, 2]), names,
            options, cancelled.Token), "Postprocessing cancellation.");
    Check(cancellation.CancellationToken == cancelled.Token,
        "Postprocessing cancellation token.");

    OperationCanceledException spanCancellation = Expect<OperationCanceledException>(() =>
        postprocessor.Process(Array.Empty<float>(), [1, 84], names, options, cancelled.Token),
        "Raw-overload cancellation precedes invalid output validation.");
    Check(spanCancellation.CancellationToken == cancelled.Token,
        "Raw-overload cancellation token.");
    OperationCanceledException wrapperCancellation = Expect<OperationCanceledException>(() =>
        postprocessor.Process(new YoloOutput([1], [1, 1, 1]), names,
            options, cancelled.Token),
        "Wrapper-overload cancellation precedes invalid layout validation.");
    Check(wrapperCancellation.CancellationToken == cancelled.Token,
        "Wrapper-overload cancellation token.");

    foreach (YoloPostprocessCancellationPoint point in new[]
    {
        YoloPostprocessCancellationPoint.Decode,
        YoloPostprocessCancellationPoint.Nms,
        YoloPostprocessCancellationPoint.Result,
    })
    {
        using var source = new CancellationTokenSource();
        var checkpoint = new CancelYoloPostProcessor(source, point);
        var cancellablePostprocessor = new YoloPostProcessor(checkpoint);
        OperationCanceledException inFlight = Expect<OperationCanceledException>(() =>
            cancellablePostprocessor.Process(new YoloOutput(nmsValues, [1, 84, 3]), names,
                options, source.Token), $"In-flight {point} cancellation.");
        Check(inFlight.CancellationToken == source.Token, $"In-flight {point} cancellation token.");
        Check(checkpoint.Observations == 1, $"In-flight {point} checkpoint count.");
    }
}

static float[] CreateChannelMajorValues(int featureCount, int proposalCount) =>
    new float[featureCount * proposalCount];

static float[] CreateProposalMajorValues(int proposalCount, int featureCount) =>
    new float[proposalCount * featureCount];

static void SetChannelMajorProposal(float[] values, int featureCount, int proposalCount,
    int proposal, float centerX, float centerY, float width, float height, int classOffset,
    int classId, float classScore, float? objectness = null)
{
    values[0 * proposalCount + proposal] = centerX;
    values[1 * proposalCount + proposal] = centerY;
    values[2 * proposalCount + proposal] = width;
    values[3 * proposalCount + proposal] = height;
    if (objectness is float value)
        values[4 * proposalCount + proposal] = value;
    values[(classOffset + classId) * proposalCount + proposal] = classScore;
    Check(featureCount == classOffset + 80, "Channel-major fixture feature count.");
}

static void SetProposalMajorProposal(float[] values, int proposalCount, int featureCount,
    int proposal, float centerX, float centerY, float width, float height, int classOffset,
    int classId, float classScore, float? objectness = null)
{
    int offset = proposal * featureCount;
    values[offset] = centerX;
    values[offset + 1] = centerY;
    values[offset + 2] = width;
    values[offset + 3] = height;
    if (objectness is float value)
        values[offset + 4] = value;
    values[offset + classOffset + classId] = classScore;
    Check(proposalCount * featureCount == values.Length, "Proposal-major fixture length.");
}

static string[] CreateYoloNames(int count)
{
    var names = new string[count];
    for (int index = 0; index < count; index++)
        names[index] = "class-" + index;
    names[0] = "person";
    names[1] = "car";
    return names;
}

static void CheckBox(YoloBox actual, float x, float y, float width, float height,
    int classId, string className, float confidence, string message)
{
    CheckClose(actual.X, x, 1e-6f, message + " x.");
    CheckClose(actual.Y, y, 1e-6f, message + " y.");
    CheckClose(actual.Width, width, 1e-6f, message + " width.");
    CheckClose(actual.Height, height, 1e-6f, message + " height.");
    Check(actual.ClassId == classId && actual.ClassName == className,
        message + " classification.");
    CheckClose(actual.Confidence, confidence, 1e-6f, message + " confidence.");
}

static void RunMetadataTests()
{
    using var temporary = new TemporaryDirectory();

    YoloFixture valid = CreateFixture(temporary.Path, "valid");
    YoloModel validModel = YoloRuntime.Load(valid.DirectoryPath);
    try
    {
        Check(validModel.ReservedBytes > 0, "Compiled model is resident in the shared budget.");
        using YoloSession session = validModel.CreateSession();
        Check(session is not null, "Compiled model creates an inference session.");
    }
    finally
    {
        validModel.Dispose();
    }
    Expect<ObjectDisposedException>(
        () => validModel.CreateSession(), "Disposed model refuses a new session.");
    Check(!File.Exists(Path.Combine(valid.DirectoryPath, "source.pt")), "Source checkpoint is not required.");
    string validHash = JsonNode.Parse(File.ReadAllText(valid.MetaPath))!["onnx"]!["sha256"]!
        .GetValue<string>();
    using (YoloModel model = YoloRuntime.LoadWithOptions(valid.DirectoryPath, new EngineOptions
    {
        MaxControlledBytes = 64L << 20,
        MaxSessions = 1,
        ExpectedModelSha256 = validHash,
    }))
        Check(model is not null, "Matching expected ONNX SHA-256 is accepted.");
    using (YoloModel model = YoloRuntime.Load(valid.DirectoryPath, default))
        Check(model is not null, "Default literal resolves to the cancellation-token overload.");
    Expect<InvalidDataException>(() => YoloRuntime.LoadWithOptions(valid.DirectoryPath, new EngineOptions
    {
        MaxControlledBytes = 64L << 20,
        MaxSessions = 1,
        ExpectedModelSha256 = new string('0', 64),
    }), "Reject an expected hash that differs from metadata.");
    YoloFixture noSourceMetadata = CreateFixture(temporary.Path, "no-source-metadata", meta =>
        meta.Remove("source"));
    using (YoloModel model = YoloRuntime.Load(noSourceMetadata.DirectoryPath))
        Check(model is not null, "Source metadata is not required.");

    YoloFixture sharedFirstFixture = CreateFixture(temporary.Path, "shared-first");
    YoloFixture sharedSecondFixture = CreateFixture(temporary.Path, "shared-second");
    var customBudget = new MemoryBudget(64L << 20, 1, maxCpuConcurrency: 2, maxQueuedCompute: 0);
    using (customBudget.CpuScheduler)
    {
        using (YoloModel shared = YoloRuntime.LoadShared(sharedFirstFixture.DirectoryPath, customBudget))
        using (YoloSession only = shared.CreateSession())
        {
            Check(customBudget.ActiveSessions == 1, "Public shared loader uses caller session budget.");
            var rejected = Expect<EngineException>(() => shared.CreateSession(), "Caller session limit.");
            Check(rejected.Code == EngineError.BudgetExceeded && rejected.ObjectName == "sessions",
                "Public shared loader honors a one-session limit.");
            byte[] pixels = new byte[100 * 50 * 3];
            var image = new YoloImage(pixels, 100, 50, 300);
            CheckSessionBoxes(only.Detect(in image));
        }
        Check(customBudget.ReservedBytes == 0 && customBudget.ActiveSessions == 0 &&
            !customBudget.CpuScheduler.IsClosing && customBudget.CpuScheduler.HighWaterCompute is >= 1 and <= 2,
            "Closing shared model releases memory and leaves caller scheduler available.");
    }
    var sharedOptions = new EngineOptions
    {
        MaxControlledBytes = 32L << 20,
        MaxSessions = 1,
        MaxCpuConcurrency = 1,
    };
    var sharedBudget = new MemoryBudget(
        sharedOptions.MaxControlledBytes,
        sharedOptions.MaxSessions,
        sharedOptions.MaxCpuConcurrency,
        sharedOptions.MaxQueuedCompute);
    YoloModel sharedFirst = YoloRuntime.LoadWithOptions(
        sharedFirstFixture.DirectoryPath, sharedOptions, sharedBudget);
    long sharedResidentBytes = sharedBudget.ReservedBytes;
    try
    {
        Check(sharedResidentBytes > 0 && sharedFirst.ReservedBytes == sharedResidentBytes,
            "Shared YOLO model exposes aggregate budget residency.");
        EngineException aggregateAdmission = Expect<EngineException>(() =>
            YoloRuntime.LoadWithOptions(
                sharedSecondFixture.DirectoryPath, sharedOptions, sharedBudget),
            "A shared 32 MiB budget rejects a second resident fixture.");
        Check(aggregateAdmission.Code == EngineError.BudgetExceeded &&
            aggregateAdmission.ObjectName == "memory",
            "Shared model load uses aggregate byte admission.");
        Check(sharedBudget.ReservedBytes == sharedResidentBytes,
            "Failed aggregate admission rolls back its reservation.");
    }
    finally
    {
        sharedFirst.Dispose();
    }
    Check(sharedBudget.ReservedBytes == 0,
        "Shared model disposal releases aggregate residency.");

    using (YoloModel replacement = YoloRuntime.LoadWithOptions(
        sharedSecondFixture.DirectoryPath, sharedOptions, sharedBudget))
    using (YoloSession replacementSession = replacement.CreateSession())
    {
        byte[] sharedPixels = new byte[100 * 50 * 3];
        var sharedImage = new YoloImage(sharedPixels, 100, 50, 100 * 3);
        CheckSessionBoxes(replacementSession.Detect(in sharedImage));
    }
    Check(sharedBudget.ReservedBytes == 0,
        "Shared scheduler and budget remain reusable after model disposal and failed load.");

    YoloFixture incompatibleOutput = CreateFixture(
        temporary.Path, "incompatible-output", meta =>
            meta["names"] = new JsonArray("person", "car", "dog"));
    File.WriteAllText(incompatibleOutput.LabelsPath, "person\ncar\ndog\n");
    Expect<NotSupportedException>(
        () => YoloRuntime.Load(incompatibleOutput.DirectoryPath),
        "Reject an output shape that cannot represent the declared labels.");

    YoloFixture incompatibleInput = CreateFixture(temporary.Path, "incompatible-input");
    ReplaceOnnx(incompatibleInput, Path.Combine(
        AppContext.BaseDirectory, "fixtures", "yolo_split_two.onnx"));
    Expect<InvalidDataException>(
        () => YoloRuntime.Load(incompatibleInput.DirectoryPath),
        "Reject ONNX input shape outside the fixed YOLO binding.");

    string missingDirectory = Path.Combine(temporary.Path, "missing-directory");
    ExpectArgument<ArgumentException>(
        () => YoloRuntime.Load(missingDirectory), "directory", "Missing model directory.");
    ExpectArgument<ArgumentException>(
        () => YoloRuntime.Load(valid.ModelPath), "directory", "Reject an ONNX file path.");

    YoloFixture missingMeta = CreateFixture(temporary.Path, "missing-meta");
    File.Delete(missingMeta.MetaPath);
    ExpectArgument<ArgumentException>(
        () => YoloRuntime.Load(missingMeta.DirectoryPath), "directory", "Missing meta.json.");

    YoloFixture malformedJson = CreateFixture(temporary.Path, "malformed-json");
    File.WriteAllText(malformedJson.MetaPath, "{\"schema\":");
    Expect<InvalidDataException>(
        () => YoloRuntime.Load(malformedJson.DirectoryPath), "Malformed metadata JSON.");

    YoloFixture malformedShape = CreateFixture(temporary.Path, "malformed-shape", meta =>
        meta["onnx"] = "not-an-object");
    Expect<InvalidDataException>(
        () => YoloRuntime.Load(malformedShape.DirectoryPath), "Malformed metadata shape.");

    YoloFixture wrongSchema = CreateFixture(temporary.Path, "wrong-schema", meta =>
        meta["schema"] = "maomi-yolo-onnx-export-v2");
    Expect<InvalidDataException>(
        () => YoloRuntime.Load(wrongSchema.DirectoryPath), "Unsupported metadata schema.");

    Expect<InvalidDataException>(
        () => YoloRuntime.Load(CreateFixture(temporary.Path, "task-segment", meta =>
            meta["task"] = "segment").DirectoryPath), "Unsupported task.");

    foreach ((string name, Action<JsonObject> change) in new (string, Action<JsonObject>)[]
    {
        ("format", meta => meta["export"]!["format"] = "torchscript"),
        ("nms", meta => meta["export"]!["nms"] = true),
        ("half", meta => meta["export"]!["half"] = true),
        ("dynamic", meta => meta["export"]!["dynamic"] = true),
        ("end2end", meta => meta["export"]!["end2end"] = true),
        ("precision", meta => meta["export"]!["precision"] = "fp16"),
        ("imgsz", meta => meta["export"]!["imgsz"] = new JsonArray(640, 320)),
    })
    {
        YoloFixture unsupported = CreateFixture(temporary.Path, "unsupported-" + name, change);
        Expect<NotSupportedException>(
            () => YoloRuntime.Load(unsupported.DirectoryPath), "Unsupported export option: " + name);
    }

    foreach ((string name, JsonArray names) in new (string, JsonArray)[]
    {
        ("empty-names", new JsonArray()),
        ("blank-name", new JsonArray("person", "  ")),
        ("duplicate-name", new JsonArray("person", "person")),
    })
    {
        YoloFixture invalidNames = CreateFixture(temporary.Path, name, meta => meta["names"] = names.DeepClone());
        string labels = names.Count == 0
            ? ""
            : string.Concat(names.Select(item => item!.GetValue<string>() + "\n"));
        File.WriteAllText(invalidNames.LabelsPath, labels);
        Expect<InvalidDataException>(
            () => YoloRuntime.Load(invalidNames.DirectoryPath), "Invalid names: " + name);
    }

    YoloFixture missingLabels = CreateFixture(temporary.Path, "missing-labels");
    File.Delete(missingLabels.LabelsPath);
    Expect<InvalidDataException>(
        () => YoloRuntime.Load(missingLabels.DirectoryPath), "Missing labels.txt.");

    YoloFixture wrongLabelCount = CreateFixture(temporary.Path, "wrong-label-count");
    File.WriteAllText(wrongLabelCount.LabelsPath, "person\n");
    Expect<InvalidDataException>(
        () => YoloRuntime.Load(wrongLabelCount.DirectoryPath), "Labels count mismatch.");

    YoloFixture wrongLabelOrder = CreateFixture(temporary.Path, "wrong-label-order");
    File.WriteAllText(wrongLabelOrder.LabelsPath, "car\nperson\n");
    Expect<InvalidDataException>(
        () => YoloRuntime.Load(wrongLabelOrder.DirectoryPath), "Labels order mismatch.");

    YoloFixture missingModel = CreateFixture(temporary.Path, "missing-model");
    File.Delete(missingModel.ModelPath);
    Expect<InvalidDataException>(
        () => YoloRuntime.Load(missingModel.DirectoryPath), "Missing ONNX file.");

    YoloFixture wrongBytes = CreateFixture(temporary.Path, "wrong-bytes", meta =>
        meta["onnx"]!["bytes"] = 1);
    Expect<InvalidDataException>(
        () => YoloRuntime.Load(wrongBytes.DirectoryPath), "ONNX byte count mismatch.");

    YoloFixture wrongHash = CreateFixture(temporary.Path, "wrong-hash", meta =>
        meta["onnx"]!["sha256"] = new string('0', 64));
    Expect<InvalidDataException>(
        () => YoloRuntime.Load(wrongHash.DirectoryPath), "ONNX SHA-256 mismatch.");

    YoloFixture malformedHash = CreateFixture(temporary.Path, "malformed-hash", meta =>
        meta["onnx"]!["sha256"] = "not-a-sha256");
    Expect<InvalidDataException>(
        () => YoloRuntime.Load(malformedHash.DirectoryPath), "Malformed ONNX SHA-256.");

    YoloFixture wrongExtension = CreateFixture(temporary.Path, "wrong-extension", meta =>
        meta["onnx"]!["name"] = "tiny.pt");
    Expect<InvalidDataException>(
        () => YoloRuntime.Load(wrongExtension.DirectoryPath), "ONNX filename extension mismatch.");

    foreach ((string name, Action<JsonObject> change) in new (string, Action<JsonObject>)[]
    {
        ("missing-end2end", meta => meta["export"]!.AsObject().Remove("end2end")),
        ("missing-precision", meta => meta["export"]!.AsObject().Remove("precision")),
        ("missing-input-metadata", meta => meta["onnx"]!.AsObject().Remove("inputs")),
        ("missing-output-metadata", meta => meta["onnx"]!.AsObject().Remove("outputs")),
        ("missing-opsets", meta => meta["onnx"]!.AsObject().Remove("opsets")),
        ("opset-mismatch", meta => meta["export"]!["opset"] = 16),
        ("multiple-opset-imports", meta => meta["onnx"]!["opsets"] = new JsonArray(
            new JsonObject { ["domain"] = "", ["version"] = 17 },
            new JsonObject { ["domain"] = "ai.example", ["version"] = 1 })),
    })
    {
        YoloFixture incomplete = CreateFixture(temporary.Path, name, change);
        Expect<InvalidDataException>(
            () => YoloRuntime.Load(incomplete.DirectoryPath), "Incomplete graph metadata: " + name);
    }

    YoloFixture wrongTensorType = CreateFixture(temporary.Path, "wrong-tensor-type", meta =>
        meta["onnx"]!["inputs"]![0]!["data_type"] = "FLOAT16");
    Expect<NotSupportedException>(
        () => YoloRuntime.Load(wrongTensorType.DirectoryPath), "Reject graph metadata that is not FP32.");

    foreach (int unsupportedOpset in new[] { 10, 18 })
    {
        YoloFixture unsupportedOpsetFixture = CreateFixture(
            temporary.Path, "unsupported-opset-" + unsupportedOpset, meta =>
            {
                meta["onnx"]!["opsets"]![0]!["version"] = unsupportedOpset;
                meta["export"]!["opset"] = unsupportedOpset;
            });
        Expect<NotSupportedException>(
            () => YoloRuntime.Load(unsupportedOpsetFixture.DirectoryPath),
            "Reject unsupported YOLO opset " + unsupportedOpset + ".");
    }

    YoloFixture customOpsetDomain = CreateFixture(
        temporary.Path, "custom-opset-domain", meta =>
            meta["onnx"]!["opsets"]![0]!["domain"] = "ai.example");
    Expect<NotSupportedException>(
        () => YoloRuntime.Load(customOpsetDomain.DirectoryPath),
        "Reject non-default YOLO opset domain.");

    YoloFixture graphOpsetMismatch = CreateFixture(
        temporary.Path, "graph-opset-mismatch", meta =>
        {
            meta["onnx"]!["opsets"]![0]!["version"] = 16;
            meta["export"]!["opset"] = 16;
        });
    Expect<InvalidDataException>(
        () => YoloRuntime.Load(graphOpsetMismatch.DirectoryPath),
        "Reject compiled graph opset that differs from metadata.");

    YoloFixture graphMetadataMismatch = CreateFixture(
        temporary.Path, "graph-metadata-mismatch", meta =>
            meta["onnx"]!["outputs"]![0]!["shape"] = new JsonArray(1, 6, 3));
    Expect<InvalidDataException>(
        () => YoloRuntime.Load(graphMetadataMismatch.DirectoryPath),
        "Reject graph output shape that differs from metadata.");

    YoloFixture traversal = CreateFixture(temporary.Path, "traversal", meta =>
        meta["onnx"]!["name"] = "../outside.onnx");
    Expect<InvalidDataException>(
        () => YoloRuntime.Load(traversal.DirectoryPath), "Reject ONNX path traversal.");

    Check(YoloMeta.MaximumOnnxBytes == 512L * 1024 * 1024, "Runtime.Onnx size cap.");
    YoloFixture sparseOverLimit = CreateFixture(temporary.Path, "sparse-over-limit", meta =>
        meta["onnx"]!["bytes"] = YoloMeta.MaximumOnnxBytes);
    using (var sparse = new FileStream(sparseOverLimit.ModelPath, FileMode.OpenOrCreate,
        FileAccess.Write, FileShare.None))
        sparse.SetLength(YoloMeta.MaximumOnnxBytes + 1);
    Expect<InvalidDataException>(
        () => YoloRuntime.Load(sparseOverLimit.DirectoryPath), "Reject sparse ONNX over 512 MiB.");

    YoloFixture declaredOverLimit = CreateFixture(temporary.Path, "declared-over-limit", meta =>
        meta["onnx"]!["bytes"] = YoloMeta.MaximumOnnxBytes + 1);
    Expect<InvalidDataException>(
        () => YoloRuntime.Load(declaredOverLimit.DirectoryPath), "Reject declared ONNX over 512 MiB.");

    YoloFixture malformedMetaUtf8 = CreateFixture(temporary.Path, "malformed-meta-utf8");
    File.WriteAllBytes(malformedMetaUtf8.MetaPath, [0xff, 0xfe, 0xfd]);
    Expect<InvalidDataException>(
        () => YoloRuntime.Load(malformedMetaUtf8.DirectoryPath), "Reject malformed meta.json UTF-8.");

    YoloFixture malformedLabelsUtf8 = CreateFixture(temporary.Path, "malformed-labels-utf8");
    File.WriteAllBytes(malformedLabelsUtf8.LabelsPath, [0xff, 0xfe, 0xfd]);
    Expect<InvalidDataException>(
        () => YoloRuntime.Load(malformedLabelsUtf8.DirectoryPath), "Reject malformed labels.txt UTF-8.");

    YoloFixture duplicateProperty = CreateFixture(temporary.Path, "duplicate-property");
    string duplicateJson = File.ReadAllText(duplicateProperty.MetaPath);
    const string taskProperty = "\"task\":\"detect\"";
    Check(duplicateJson.Contains(taskProperty, StringComparison.Ordinal), "Duplicate test marker.");
    File.WriteAllText(duplicateProperty.MetaPath,
        duplicateJson.Replace(taskProperty, taskProperty + "," + taskProperty, StringComparison.Ordinal));
    Expect<InvalidDataException>(
        () => YoloRuntime.Load(duplicateProperty.DirectoryPath), "Reject duplicate JSON property.");

    YoloFixture oversizedMeta = CreateFixture(temporary.Path, "oversized-meta");
    File.WriteAllBytes(oversizedMeta.MetaPath, new byte[2 * 1024 * 1024]);
    Expect<InvalidDataException>(
        () => YoloRuntime.Load(oversizedMeta.DirectoryPath), "Reject oversized meta.json.");

    YoloFixture oversizedLabels = CreateFixture(temporary.Path, "oversized-labels");
    File.WriteAllBytes(oversizedLabels.LabelsPath, new byte[2 * 1024 * 1024]);
    Expect<InvalidDataException>(
        () => YoloRuntime.Load(oversizedLabels.DirectoryPath), "Reject oversized labels.txt.");

    using var cancelled = new CancellationTokenSource();
    cancelled.Cancel();
    Expect<OperationCanceledException>(
        () => YoloRuntime.Load(valid.DirectoryPath, cancelled.Token), "Honor cancellation.");
}

static YoloFixture CreateFixture(string root, string name, Action<JsonObject>? change = null)
{
    string directory = Path.Combine(root, name);
    Directory.CreateDirectory(directory);
    byte[] onnxBytes = File.ReadAllBytes(Path.Combine(
        AppContext.BaseDirectory, "fixtures", "yolo_session_fixed.onnx"));
    string modelName = "tiny.onnx";
    string sha256 = Convert.ToHexStringLower(SHA256.HashData(onnxBytes));
    var metadata = new JsonObject
    {
        ["schema"] = "maomi-yolo-onnx-export-v1",
        ["task"] = "detect",
        ["names"] = new JsonArray("person", "car"),
        ["source"] = new JsonObject
        {
            ["name"] = "source.pt",
            ["bytes"] = 123,
            ["sha256"] = new string('f', 64),
        },
        ["onnx"] = new JsonObject
        {
            ["name"] = modelName,
            ["bytes"] = onnxBytes.Length,
            ["sha256"] = sha256,
            ["inputs"] = new JsonArray(new JsonObject
            {
                ["name"] = "images",
                ["shape"] = new JsonArray(1, 3, 640, 640),
                ["elem_type"] = 1,
                ["data_type"] = "FLOAT",
            }),
            ["outputs"] = new JsonArray(new JsonObject
            {
                ["name"] = "output0",
                ["shape"] = new JsonArray(1, 6, 2),
                ["elem_type"] = 1,
                ["data_type"] = "FLOAT",
            }),
            ["opsets"] = new JsonArray(new JsonObject
            {
                ["domain"] = "",
                ["version"] = 17,
            }),
        },
        ["export"] = new JsonObject
        {
            ["format"] = "onnx",
            ["imgsz"] = new JsonArray(640, 640),
            ["opset"] = 17,
            ["dynamic"] = false,
            ["simplify"] = true,
            ["half"] = false,
            ["end2end"] = false,
            ["device"] = "cpu",
            ["nms"] = false,
            ["precision"] = "fp32",
        },
    };
    change?.Invoke(metadata);

    string metaPath = Path.Combine(directory, "meta.json");
    string labelsPath = Path.Combine(directory, "labels.txt");
    string modelPath = Path.Combine(directory, modelName);
    File.WriteAllText(metaPath, metadata.ToJsonString() + "\n");
    File.WriteAllText(labelsPath, "person\ncar\n");
    File.WriteAllBytes(modelPath, onnxBytes);
    return new(directory, metaPath, labelsPath, modelPath);
}

static void ReplaceOnnx(YoloFixture fixture, string sourcePath)
{
    byte[] bytes = File.ReadAllBytes(sourcePath);
    File.WriteAllBytes(fixture.ModelPath, bytes);
    JsonObject metadata = JsonNode.Parse(File.ReadAllText(fixture.MetaPath))!.AsObject();
    metadata["onnx"]!["bytes"] = bytes.Length;
    metadata["onnx"]!["sha256"] = Convert.ToHexStringLower(SHA256.HashData(bytes));
    File.WriteAllText(fixture.MetaPath, metadata.ToJsonString() + "\n");
}

static void RunSessionTests()
{
    using var temporary = new TemporaryDirectory();
    YoloFixture fixture = CreateFixture(temporary.Path, "session");
    var options = new EngineOptions
    {
        MaxControlledBytes = 64L << 20,
        MaxSessions = 1,
        MaxCpuConcurrency = 1,
    };
    YoloModel model = YoloRuntime.LoadWithOptions(fixture.DirectoryPath, options);
    long modelBytes = model.ReservedBytes;
    Check(modelBytes > 0 && model.ActiveSessions == 0, "Model owns resident bytes but no session.");

    var blocker = new BlockYoloPreprocess();
    YoloSession session = model.CreateSession(blocker, null);
    Check(model.ActiveSessions == 1, "YOLO session consumes the underlying session slot.");
    long oneSessionBytes = model.ReservedBytes;
    Check(oneSessionBytes > modelBytes, "YOLO session buffers and workspace are budgeted.");
    EngineException slot = Expect<EngineException>(() => model.CreateSession(),
        "Reject a second session after the slot is consumed.");
    Check(slot.Code == EngineError.BudgetExceeded, "Session slot returns the budget error code.");
    Check(model.ActiveSessions == 1 && model.ActiveBudgetSessions == 1 &&
        model.ReservedBytes == oneSessionBytes,
        "Rejected session rolls back its independent buffers.");

    var task = Task.Run(() =>
    {
        byte[] pixels = new byte[100 * 50 * 3];
        var image = new YoloImage(pixels, 100, 50, 100 * 3);
        return session.Detect(in image);
    });
    Check(blocker.Entered.Wait(TimeSpan.FromSeconds(10)), "Busy test reaches the blocking preprocess hook.");
    Expect<InvalidOperationException>(() =>
    {
        byte[] pixels = new byte[3];
        var image = new YoloImage(pixels, 1, 1, 3);
        session.Detect(in image);
    }, "Busy session rejects a second detection call.");
    Expect<InvalidOperationException>(() => session.DetectNchw([], 100, 50),
        "A prepared tensor cannot overwrite an active session.");
    Expect<InvalidOperationException>(() => session.Dispose(), "Busy session rejects disposal.");
    blocker.Release.Set();
    YoloBox[] boxes = task.GetAwaiter().GetResult();
    CheckSessionBoxes(boxes);
    float[] nchw = new float[3 * 640 * 640];
    Expect<ArgumentException>(() => session.DetectNchw(nchw.AsSpan(1), 100, 50),
        "Prepared tensor must be complete.");
    Expect<ArgumentOutOfRangeException>(() => session.DetectNchw(nchw, 0, 50),
        "Prepared tensor requires original dimensions.");
    Expect<OperationCanceledException>(() =>
        session.DetectNchw(nchw, 100, 50, cancellationToken: new CancellationToken(true)),
        "Prepared inference honors cancellation.");
    CheckSessionBoxes(session.DetectNchw(nchw, 100, 50));

    using var preCancelled = new CancellationTokenSource();
    preCancelled.Cancel();
    OperationCanceledException beforeRun = Expect<OperationCanceledException>(() =>
    {
        byte[] pixels = new byte[3];
        var image = new YoloImage(pixels, 1, 1, 3);
        session.Detect(in image, cancellationToken: preCancelled.Token);
    }, "Pre-cancelled detection.");
    Check(beforeRun.CancellationToken == preCancelled.Token, "Pre-cancelled token is retained.");
    session.Dispose();
    session.Dispose();
    Expect<ObjectDisposedException>(() => session.DetectNchw(nchw, 100, 50),
        "Disposed session refuses prepared tensors.");
    Check(model.ActiveSessions == 0 && model.ActiveBudgetSessions == 0 &&
        model.ReservedBytes == modelBytes,
        "Session release returns buffers, workspace and slot.");
    Expect<ObjectDisposedException>(() =>
    {
        byte[] pixels = new byte[3];
        var image = new YoloImage(pixels, 1, 1, 3);
        session.Detect(in image);
    }, "Disposed session refuses detection.");

    using var postCancelled = new CancellationTokenSource();
    var postCancellation = new CancelYoloPostProcessor(postCancelled,
        YoloPostprocessCancellationPoint.Decode);
    using (YoloSession cancelling = model.CreateSession(null, postCancellation))
    {
        OperationCanceledException inFlight = Expect<OperationCanceledException>(() =>
        {
            byte[] pixels = new byte[3];
            var image = new YoloImage(pixels, 1, 1, 3);
            cancelling.Detect(in image, cancellationToken: postCancelled.Token);
        }, "In-flight postprocessing cancellation.");
        Check(inFlight.CancellationToken == postCancelled.Token,
            "Postprocessing cancellation token is retained.");
        Check(postCancellation.Observations == 1, "Postprocessing cancellation checkpoint ran once.");
        int cancellationObservations = postCancellation.Observations;
        byte[] reusePixels = new byte[100 * 50 * 3];
        var reuseImage = new YoloImage(reusePixels, 100, 50, 100 * 3);
        CheckSessionBoxes(cancelling.Detect(in reuseImage));
        Check(postCancellation.Observations > cancellationObservations,
            "Cancelled session remains reusable for normal detection.");
    }
    Check(model.ActiveSessions == 0 && model.ActiveBudgetSessions == 0 &&
        model.ReservedBytes == modelBytes,
        "Cancelled session returns all budget reservations.");

    var closingBlocker = new BlockYoloPreprocess();
    YoloSession survivor = model.CreateSession(closingBlocker, null);
    Task<YoloBox[]> activeDetection = Task.Run(() =>
    {
        byte[] pixels = new byte[100 * 50 * 3];
        var image = new YoloImage(pixels, 100, 50, 100 * 3);
        return survivor.Detect(in image);
    });
    Check(closingBlocker.Entered.Wait(TimeSpan.FromSeconds(10)),
        "Close test reaches the blocking preprocess hook.");
    long retainedBytes = model.ReservedBytes;
    model.Dispose();
    model.Dispose();
    Check(model.ActiveSessions == 1 && model.ActiveBudgetSessions == 1,
        "Model close waits for the active detection session and graph slot.");
    Check(!activeDetection.IsCompleted && model.ReservedBytes == retainedBytes,
        "Model close retains graph and buffers while detection is blocked.");
    Expect<ObjectDisposedException>(() => model.CreateSession(), "Closed model refuses a new session.");
    closingBlocker.Release.Set();
    CheckSessionBoxes(activeDetection.GetAwaiter().GetResult());
    Check(model.ReservedBytes > 0,
        "Existing session retains graph and buffers after its active detection completes.");
    YoloImageDecodeTests.RunExtensions(survivor);
    survivor.Dispose();
    Check(model.ActiveSessions == 0 && model.ActiveBudgetSessions == 0 &&
        model.ReservedBytes == 0,
        "Final session release reclaims graph, buffers and session budget.");

    RunConcurrentSessionTests(fixture);
    RunConstrainedSessionBudgetTests(fixture);

    Console.WriteLine("PASS YOLO sessions.");
}

static void RunConcurrentSessionTests(YoloFixture fixture)
{
    using YoloModel model = YoloRuntime.LoadWithOptions(fixture.DirectoryPath, new EngineOptions
    {
        MaxControlledBytes = 64L << 20,
        MaxSessions = 2,
        MaxCpuConcurrency = 2,
    });
    long modelBytes = model.ReservedBytes;
    var firstBlocker = new BlockYoloPreprocess();
    var secondBlocker = new BlockYoloPreprocess();
    YoloSession first = model.CreateSession(firstBlocker, null);
    YoloSession second = model.CreateSession(secondBlocker, null);
    Check(model.ActiveSessions == 2 && model.ActiveBudgetSessions == 2,
        "Two independent sessions consume two graph/session slots.");

    Task<YoloBox[]> firstDetection = Task.Run(() =>
    {
        byte[] pixels = new byte[100 * 50 * 3];
        var image = new YoloImage(pixels, 100, 50, 100 * 3);
        return first.Detect(in image);
    });
    Task<YoloBox[]> secondDetection = Task.Run(() =>
    {
        byte[] pixels = new byte[100 * 50 * 3];
        var image = new YoloImage(pixels, 100, 50, 100 * 3);
        return second.Detect(in image);
    });
    Check(firstBlocker.Entered.Wait(TimeSpan.FromSeconds(10)) &&
        secondBlocker.Entered.Wait(TimeSpan.FromSeconds(10)),
        "Both independently admitted Detect calls enter concurrently.");
    Check(!firstDetection.IsCompleted && !secondDetection.IsCompleted,
        "Both concurrent detections remain active at the deterministic checkpoint.");
    firstBlocker.Release.Set();
    secondBlocker.Release.Set();
    CheckSessionBoxes(firstDetection.GetAwaiter().GetResult());
    CheckSessionBoxes(secondDetection.GetAwaiter().GetResult());

    first.Dispose();
    second.Dispose();
    Check(model.ActiveSessions == 0 && model.ActiveBudgetSessions == 0 &&
        model.ReservedBytes == modelBytes,
        "Concurrent sessions independently release their graph slots and buffers.");
}

static void RunConstrainedSessionBudgetTests(YoloFixture fixture)
{
    const long parseReservationBytes = 16L << 20;
    const long sessionBufferBytes = (3L * 640 * 640 + 6L * 2) * sizeof(float);
    long modelBytes;
    long onnxSessionBytes;
    using (YoloModel reference = YoloRuntime.LoadWithOptions(fixture.DirectoryPath, new EngineOptions
    {
        MaxControlledBytes = 64L << 20,
        MaxSessions = 2,
        MaxCpuConcurrency = 1,
    }))
    {
        modelBytes = reference.ReservedBytes;
        using (YoloSession session = reference.CreateSession())
            onnxSessionBytes = reference.ReservedBytes - modelBytes - sessionBufferBytes;
        Check(reference.ActiveSessions == 0 && reference.ActiveBudgetSessions == 0 &&
            reference.ReservedBytes == modelBytes,
            "Reference session releases before the constrained load.");
    }
    Check(onnxSessionBytes > 0, "Reference session has a positive ONNX reservation.");
    Check(2 * onnxSessionBytes + sessionBufferBytes <= parseReservationBytes &&
        parseReservationBytes < 2 * onnxSessionBytes + 2 * sessionBufferBytes,
        "Budget boundary admits a second ONNX session but not its post-ONNX buffers.");

    YoloModel constrained = YoloRuntime.LoadWithOptions(fixture.DirectoryPath, new EngineOptions
    {
        MaxControlledBytes = checked(modelBytes + parseReservationBytes),
        MaxSessions = 2,
        MaxCpuConcurrency = 1,
    });
    YoloSession first = constrained.CreateSession();
    long admittedBytes = constrained.ReservedBytes;
    EngineException admission = Expect<EngineException>(() => constrained.CreateSession(),
        "Constrained second session fails after admitting its ONNX session.");
    Check(admission.Code == EngineError.BudgetExceeded && admission.ObjectName == "memory",
        "Second session reaches the post-ONNX memory reservation failure.");
    Check(constrained.ActiveSessions == 1 && constrained.ActiveBudgetSessions == 1 &&
        constrained.ReservedBytes == admittedBytes,
        "Post-ONNX failure rolls back graph session, slot and buffer budget.");
    byte[] pixels = new byte[100 * 50 * 3];
    var image = new YoloImage(pixels, 100, 50, 100 * 3);
    CheckSessionBoxes(first.Detect(in image));
    first.Dispose();
    Check(constrained.ActiveSessions == 0 && constrained.ActiveBudgetSessions == 0 &&
        constrained.ReservedBytes == modelBytes,
        "Admitted session release restores the constrained model baseline.");

    using (YoloSession replacement = constrained.CreateSession())
    {
        byte[] replacementPixels = new byte[100 * 50 * 3];
        var replacementImage = new YoloImage(replacementPixels, 100, 50, 100 * 3);
        CheckSessionBoxes(replacement.Detect(in replacementImage));
    }
    Check(constrained.ActiveSessions == 0 && constrained.ActiveBudgetSessions == 0 &&
        constrained.ReservedBytes == modelBytes,
        "Graph remains reusable after post-ONNX rollback.");
    constrained.Dispose();
    Check(constrained.ActiveSessions == 0 && constrained.ActiveBudgetSessions == 0 &&
        constrained.ReservedBytes == 0,
        "Constrained model final release reaches zero.");
}

static void CheckSessionBoxes(YoloBox[] boxes)
{
    Check(boxes.Length == 2, "End-to-end fixture returns both class-aware detections.");
    CheckBox(boxes[0], 0, 0, 10, 5, 0, "person", 0.9f,
        "First end-to-end box restored to source coordinates.");
    CheckBox(boxes[1], 40, 20, 20, 10, 1, "car", 0.8f,
        "Second end-to-end box restored to source coordinates.");
}

sealed class BlockYoloPreprocess : IYoloPreprocessCheckpoint
{
    private int _entered;

    internal ManualResetEventSlim Entered { get; } = new();
    internal ManualResetEventSlim Release { get; } = new();

    public void Row(int row)
    {
        if (row == 0 && Interlocked.Exchange(ref _entered, 1) == 0)
        {
            Entered.Set();
            Release.Wait();
        }
    }
}

sealed record YoloFixture(string DirectoryPath, string MetaPath, string LabelsPath, string ModelPath);

sealed class CancelYoloPreprocessorAtRow(CancellationTokenSource source, int rowToCancel)
    : IYoloPreprocessCheckpoint
{
    public int RowsSeen { get; private set; }

    public void Row(int row)
    {
        RowsSeen++;
        if (row == rowToCancel)
            source.Cancel();
    }
}

enum YoloPostprocessCancellationPoint
{
    Decode,
    Nms,
    Result,
}

sealed class CancelYoloPostProcessor(CancellationTokenSource source,
    YoloPostprocessCancellationPoint point) : IYoloPostprocessCheckpoint
{
    public int Observations { get; private set; }

    public void Decode(int proposal) => Observe(YoloPostprocessCancellationPoint.Decode);

    public void Nms(int selected, int candidate) => Observe(YoloPostprocessCancellationPoint.Nms);

    public void Result(int index) => Observe(YoloPostprocessCancellationPoint.Result);

    private void Observe(YoloPostprocessCancellationPoint observed)
    {
        if (observed != point)
            return;
        Observations++;
        if (Observations == 1)
            source.Cancel();
    }
}

sealed class TemporaryDirectory : IDisposable
{
    public TemporaryDirectory()
    {
        Path = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "maomi-yolo-tests-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(Path);
    }

    public string Path { get; }

    public void Dispose()
    {
        try { Directory.Delete(Path, recursive: true); }
        catch { }
    }
}
