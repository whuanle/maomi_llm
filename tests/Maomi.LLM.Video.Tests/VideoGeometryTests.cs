using Maomi.LLM.Image;
using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Models.Vision.Yolo;

internal static class VideoGeometryTests
{
    private const int MaximumFrameBytes = 16 * 1024 * 1024;

    public static void Run()
    {
        CheckExtentAndImage();
        CheckDimensions();
        CheckFrameValidation();
        CheckTimestamps();
        CheckMapping();
        Console.WriteLine("PASS YOLO video geometry and display mapping.");
    }

    private static void CheckExtentAndImage()
    {
        var packed = new YoloVideoGeometry(2, 2, 2, 2, 2, 2, 6, 0, 1, 1);
        var padded = packed with { StrideBytes = 8 };
        Check(packed.PixelExtentBytes == 12,
            "Packed RGB24 extent uses the final packed row.");
        Check(padded.PixelExtentBytes == 14,
            "Padded RGB24 extent includes stride between rows.");

        var owner = new CountingMemoryOwner(checked((int)padded.PixelExtentBytes));
        YoloVideoFrame frame = YoloVideoFrame.CreateOwned(
            Info(padded), owner, checked((int)padded.PixelExtentBytes));
        ImageView view = frame.GetImageView();
        var image = new YoloImage(
            view.Pixels,
            view.Width,
            view.Height,
            view.StrideBytes);
        Check(image.Width == 2 && image.Height == 2 && image.StrideBytes == 8 &&
            image.Pixels.Length == 14,
            "Synchronous conversion preserves padded geometry and extent.");
        frame.Dispose();
        Check(owner.Disposals == 1, "Converted owned frame remains singly owned.");
    }

    private static void CheckDimensions()
    {
        YoloVideoGeometry valid = BaseGeometry();
        foreach (int invalid in new[] { 0, 4097 })
        {
            YoloVideoGeometry[] geometries =
            [
                valid with { EncodedWidth = invalid },
                valid with { EncodedHeight = invalid },
                valid with { DisplayWidth = invalid },
                valid with { DisplayHeight = invalid },
                valid with { DecodedWidth = invalid },
                valid with { DecodedHeight = invalid },
            ];

            foreach (YoloVideoGeometry geometry in geometries)
            {
                var owner = new CountingMemoryOwner(12);
                Expect<ArgumentOutOfRangeException>(() =>
                    YoloVideoFrame.CreateOwned(Info(geometry), owner, 12));
                Check(owner.Disposals == 1,
                    "Every invalid dimension releases its supplied owner once.");
            }
        }

        foreach (int invalid in new[] { -1, 1, 360, 4097 })
        {
            var owner = new CountingMemoryOwner(12);
            YoloVideoGeometry geometry = BaseGeometry() with
            {
                RotationDegrees = invalid,
            };
            Expect<ArgumentOutOfRangeException>(() =>
                YoloVideoFrame.CreateOwned(Info(geometry), owner, 12));
            Check(owner.Disposals == 1,
                "An unsupported rotation releases its supplied owner once.");
        }

        foreach (int rotation in new[] { 0, 90, 180, 270 })
        {
            var owner = new CountingMemoryOwner(12);
            YoloVideoFrame frame = YoloVideoFrame.CreateOwned(
                Info(BaseGeometry() with { RotationDegrees = rotation }), owner, 12);
            frame.Dispose();
            Check(owner.Disposals == 1,
                "Each supported rotation accepts the upright native buffer.");
        }
    }

    private static void CheckFrameValidation()
    {
        YoloVideoGeometry valid = BaseGeometry();

        var lowStrideOwner = new CountingMemoryOwner(12);
        Expect<ArgumentOutOfRangeException>(() => YoloVideoFrame.CreateOwned(
            Info(valid with { StrideBytes = 5 }), lowStrideOwner, 12));
        Check(lowStrideOwner.Disposals == 1,
            "Stride below the RGB24 row width releases the owner once.");

        foreach (YoloVideoGeometry invalidSar in new[]
        {
            valid with { SampleAspectRatioNumerator = 0 },
            valid with { SampleAspectRatioNumerator = -1 },
            valid with { SampleAspectRatioDenominator = 0 },
            valid with { SampleAspectRatioDenominator = -1 },
        })
        {
            var owner = new CountingMemoryOwner(12);
            Expect<ArgumentOutOfRangeException>(() =>
                YoloVideoFrame.CreateOwned(Info(invalidSar), owner, 12));
            Check(owner.Disposals == 1,
                "Every invalid sample aspect ratio releases its owner once.");
        }

        var exactOwner = new CountingMemoryOwner(MaximumFrameBytes);
        YoloVideoGeometry exact = new(
            1, 2, 1, 2, 1, 2,
            MaximumFrameBytes - 3,
            0, 1, 1);
        Check(exact.PixelExtentBytes == MaximumFrameBytes,
            "Boundary geometry computes exactly 16 MiB.");
        YoloVideoFrame exactFrame = YoloVideoFrame.CreateOwned(
            Info(exact), exactOwner, MaximumFrameBytes);
        exactFrame.Dispose();
        Check(exactOwner.Disposals == 1,
            "The exact 16 MiB boundary is accepted and singly released.");

        var overOwner = new CountingMemoryOwner(MaximumFrameBytes + 1);
        YoloVideoGeometry over = exact with
        {
            StrideBytes = MaximumFrameBytes - 2,
        };
        Check(over.PixelExtentBytes == MaximumFrameBytes + 1,
            "Boundary geometry computes 16 MiB plus one.");
        Expect<ArgumentOutOfRangeException>(() => YoloVideoFrame.CreateOwned(
            Info(over), overOwner, MaximumFrameBytes + 1));
        Check(overOwner.Disposals == 1,
            "The 16 MiB plus one boundary releases its owner once.");

        YoloVideoGeometry[] overLimitAndInvalidProvenance =
        [
            over with { SampleAspectRatioNumerator = 0 },
            over with { RotationDegrees = 360 },
        ];
        foreach (YoloVideoGeometry invalid in overLimitAndInvalidProvenance)
        {
            var owner = new CountingMemoryOwner(MaximumFrameBytes + 1);
            ArgumentOutOfRangeException error = Expect<ArgumentOutOfRangeException>(() =>
                YoloVideoFrame.CreateOwned(
                    Info(invalid), owner, MaximumFrameBytes + 1));
            Check(error.ParamName == "info",
                "Frame extent validation precedes SAR and rotation validation.");
            Check(owner.Disposals == 1,
                "Combined extent and provenance failures release the owner once.");
        }

        foreach (int mismatchedLength in new[] { 11, 13 })
        {
            var owner = new CountingMemoryOwner(mismatchedLength);
            Expect<ArgumentException>(() => YoloVideoFrame.CreateOwned(
                Info(valid), owner, mismatchedLength));
            Check(owner.Disposals == 1,
                "A pixel length differing from RGB24 extent releases its owner once.");
        }

        foreach (int mismatchedVisibleLength in new[] { 11, 13 })
        {
            var owner = new CountingMemoryOwner(mismatchedVisibleLength);
            Expect<ArgumentException>(() => YoloVideoFrame.CreateOwned(
                Info(valid), owner, 12));
            Check(owner.Disposals == 1,
                "Visible owner capacity must equal the requested exact length.");
        }
    }

    private static void CheckTimestamps()
    {
        YoloVideoTimestamp valid = new(100, 5, 1, 30_000);
        var owner = new CountingMemoryOwner(12);
        YoloVideoFrame frame = YoloVideoFrame.CreateOwned(
            Info(BaseGeometry(), valid), owner, 12);
        frame.Dispose();
        Check(owner.Disposals == 1,
            "A valid rational presentation timestamp is accepted.");

        (YoloVideoTimestamp Timestamp, string ParameterName)[] invalid =
        [
            (valid with { EpochValue = -1 }, "EpochValue"),
            (valid with { TimeBaseNumerator = 0 }, "TimeBaseNumerator"),
            (valid with { TimeBaseNumerator = -1 }, "TimeBaseNumerator"),
            (valid with { TimeBaseDenominator = 0 }, "TimeBaseDenominator"),
            (valid with { TimeBaseDenominator = -1 }, "TimeBaseDenominator"),
        ];

        foreach ((YoloVideoTimestamp timestamp, string parameterName) in invalid)
        {
            var invalidOwner = new CountingMemoryOwner(12);
            ArgumentOutOfRangeException error = Expect<ArgumentOutOfRangeException>(() =>
                YoloVideoFrame.CreateOwned(
                    Info(BaseGeometry(), timestamp), invalidOwner, 12));
            Check(error.ParamName == parameterName,
                "Invalid timestamp rule reports its exact parameter.");
            Check(invalidOwner.Disposals == 1,
                "Every invalid presentation timestamp releases its owner once.");
        }

        YoloVideoGeometry baseGeometry = BaseGeometry();
        (YoloVideoGeometry Geometry, int PixelLength)[] invalidStructuralGeometry =
        [
            (baseGeometry with { EncodedWidth = 0 }, 12),
            (baseGeometry with { EncodedWidth = 4097 }, 12),
            (baseGeometry with { EncodedHeight = 0 }, 12),
            (baseGeometry with { EncodedHeight = 4097 }, 12),
            (baseGeometry with { DisplayWidth = 0 }, 12),
            (baseGeometry with { DisplayWidth = 4097 }, 12),
            (baseGeometry with { DisplayHeight = 0 }, 12),
            (baseGeometry with { DisplayHeight = 4097 }, 12),
            (baseGeometry with { DecodedWidth = 0 }, 6),
            (baseGeometry with
            {
                DecodedWidth = 4097,
                StrideBytes = 4097 * 3,
            }, (4097 * 3 * 2)),
            (baseGeometry with { DecodedHeight = 0 }, 0),
            (baseGeometry with { DecodedHeight = 4097 }, (4096 * 6) + 6),
            (baseGeometry with { StrideBytes = 5 }, 11),
            (new YoloVideoGeometry(
                1,
                2,
                1,
                2,
                1,
                2,
                MaximumFrameBytes - 2,
                0,
                1,
                1), MaximumFrameBytes + 1),
        ];
        foreach ((YoloVideoTimestamp timestamp, string parameterName) in invalid)
        {
            foreach ((YoloVideoGeometry geometry, int pixelLength) in
                invalidStructuralGeometry)
            {
                var invalidOwner = new CountingMemoryOwner(pixelLength);
                ArgumentOutOfRangeException error = Expect<ArgumentOutOfRangeException>(() =>
                    YoloVideoFrame.CreateOwned(
                        Info(geometry, timestamp), invalidOwner, pixelLength));
                Check(error.ParamName == parameterName,
                    "Timestamp validation precedes dimensions, stride, and extent.");
                Check(invalidOwner.Disposals == 1,
                    "Combined timestamp and structural failures release the owner once.");
            }
        }

        YoloVideoGeometry[] invalidProvenance =
        [
            BaseGeometry() with { SampleAspectRatioNumerator = 0 },
            BaseGeometry() with { RotationDegrees = 360 },
        ];
        foreach ((YoloVideoTimestamp timestamp, string parameterName) in invalid)
        {
            foreach (YoloVideoGeometry geometry in invalidProvenance)
            {
                var invalidOwner = new CountingMemoryOwner(12);
                ArgumentOutOfRangeException error = Expect<ArgumentOutOfRangeException>(() =>
                    YoloVideoFrame.CreateOwned(
                        Info(geometry, timestamp), invalidOwner, 12));
                Check(error.ParamName == parameterName,
                    "Timestamp validation precedes SAR and rotation validation.");
                Check(invalidOwner.Disposals == 1,
                    "Combined timestamp and provenance failures release the owner once.");
            }
        }
    }

    private static void CheckMapping()
    {
        var geometry = new YoloVideoGeometry(
            720, 480, 480, 1080, 240, 540, 720, 90, 3, 2);
        var box = new YoloBox(60, 135, 80, 90, 7, "target", 0.75f);
        YoloBox mapped = VideoCoordinateMapper.ToDisplay(box, geometry);
        CheckBox(mapped, 120, 270, 160, 180, 7, "target", 0.75f);

        foreach (int rotation in new[] { 0, 90, 180, 270 })
        {
            YoloBox rotationMapped = VideoCoordinateMapper.ToDisplay(
                box, geometry with { RotationDegrees = rotation });
            CheckBox(rotationMapped, 120, 270, 160, 180, 7, "target", 0.75f);
        }

        YoloVideoGeometry clippingGeometry = new(
            100, 80, 100, 80, 50, 40, 150, 0, 1, 1);
        YoloBox clipped = VideoCoordinateMapper.ToDisplay(
            new YoloBox(-10, -5, 40, 30, 3, "edge", 0.5f),
            clippingGeometry);
        CheckBox(clipped, 0, 0, 60, 50, 3, "edge", 0.5f);

        YoloBox outside = VideoCoordinateMapper.ToDisplay(
            new YoloBox(60, 50, 10, 10, 9, "outside", 0.25f),
            clippingGeometry);
        CheckBox(outside, 100, 80, 0, 0, 9, "outside", 0.25f);

        YoloBox[] nonFinite =
        [
            new(float.NaN, 1, 1, 1, 0, "nonfinite", 1),
            new(1, float.PositiveInfinity, 1, 1, 0, "nonfinite", 1),
            new(1, 1, float.NegativeInfinity, 1, 0, "nonfinite", 1),
            new(1, 1, 1, float.NaN, 0, "nonfinite", 1),
        ];
        foreach (YoloBox invalid in nonFinite)
            Expect<ArgumentOutOfRangeException>(() =>
                VideoCoordinateMapper.ToDisplay(invalid, clippingGeometry));

        YoloBox[] nonFiniteConfidence =
        [
            new(1, 1, 1, 1, 0, "nonfinite", float.NaN),
            new(1, 1, 1, 1, 0, "nonfinite", float.PositiveInfinity),
            new(1, 1, 1, 1, 0, "nonfinite", float.NegativeInfinity),
        ];
        foreach (YoloBox invalid in nonFiniteConfidence)
            Expect<ArgumentOutOfRangeException>(() =>
                VideoCoordinateMapper.ToDisplay(invalid, clippingGeometry));
    }

    private static YoloVideoGeometry BaseGeometry() =>
        new(2, 2, 2, 2, 2, 2, 6, 0, 1, 1);

    private static YoloVideoFrameInfo Info(
        YoloVideoGeometry geometry,
        YoloVideoTimestamp? timestamp = null) =>
        new(1, 0, timestamp, 123, geometry);

    private static void CheckBox(
        YoloBox actual,
        float x,
        float y,
        float width,
        float height,
        int classId,
        string className,
        float confidence)
    {
        const float tolerance = 0.001f;
        Check(Math.Abs(actual.X - x) <= tolerance &&
            Math.Abs(actual.Y - y) <= tolerance &&
            Math.Abs(actual.Width - width) <= tolerance &&
            Math.Abs(actual.Height - height) <= tolerance &&
            actual.ClassId == classId && actual.ClassName == className &&
            Math.Abs(actual.Confidence - confidence) <= tolerance,
            $"Mapped box mismatch: ({actual.X},{actual.Y},{actual.Width},{actual.Height}).");
    }

    private static TException Expect<TException>(Action action)
        where TException : Exception
    {
        try { action(); }
        catch (Exception error)
        {
            if (error.GetType() != typeof(TException))
                throw new InvalidOperationException(
                    $"Expected exact {typeof(TException).Name}, got {error.GetType().Name}.",
                    error);
            return (TException)error;
        }

        throw new InvalidOperationException($"Expected {typeof(TException).Name}.");
    }

    private static void Check(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException("Test assertion failed: " + message);
    }
}
