using System.Buffers;
using Maomi.LLM.Image;
using Maomi.LLM.Runtime.Models.Vision.Yolo;

internal static class YoloImageDecodeTests
{
    private const string PngBase64 =
        "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAFklEQVR4nGP4z8DA8J+BkYHh////DAAe9gT9Ce00PgAAAABJRU5ErkJggg==";
    private const string JpegBase64 =
        "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQH/2wBDAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQH/wAARCAACAAIDAREAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD+sD/gnB8CPgf4l/4J4/sGeIvEXwa+FOv+INf/AGMP2XNa13Xda+HfhDVdZ1rWdV+B/ga+1TVtW1S+0ee91LU9SvZ57y/v7yea6vLqaW4uJZJpHdvoPpQ/R88A8q+kx9InK8r8EPCDLcty3x08W8Bl2XYDw04MweBwGBwfH/EGHwmCwWEw+S08PhcJhcPTp0MPhqFOnRoUacKVKEYRjFfj+P8ABfwd49x2N46468J/DTjTjbjTF4nizjHjHizgThbiPiriziriOtPOOIeJuJuIc4yrGZvn3EGe5vjMZmmc5zmmMxWY5pmOKxOOx2Jr4mvVqy//2Q==";
    private const string WidePngBase64 =
        "iVBORw0KGgoAAAANSUhEUgAAEAEAAAABCAIAAAA+gZcVAAAAJklEQVR42u3BMQEAAAgDIOf6d7aGB5BsBwAAAAAAAAAAAAAAeO8AgCEACHkWQlAAAAAASUVORK5CYII=";
    private const string LargePngBase64 =
        "iVBORw0KGgoAAAANSUhEUgAACUIAAAlCAQAAAAAl+kYTAAACw0lEQVR42u3BMQEAAADCoPVPbQsvoAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAHgbx2oAARz6Q5gAAAAASUVORK5CYII=";

    public static void RunDecoder()
    {
        byte[] png = Convert.FromBase64String(PngBase64);
        YoloDecodedImage decodedPng = YoloImageDecoder.Load(png, CancellationToken.None);
        Check(decodedPng.Width == 2 && decodedPng.Height == 2, "PNG dimensions.");
        Check(decodedPng.StrideBytes == 6, "Packed PNG stride.");
        Check(decodedPng.Pixels.SequenceEqual(
            new byte[] { 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255 }),
            "PNG RGB24 channel and row order.");

        var writer = new ArrayBufferWriter<byte>();
        writer.Write(new byte[] { 77 });
        var size = SkiaImageDecoder.DecodeToWriter(png, writer);
        Check(size == (2, 2) && writer.WrittenSpan[0] == 77 &&
            writer.WrittenSpan[1..].SequenceEqual(decodedPng.Pixels), "Writer appends packed pixels.");
        int written = writer.WrittenCount;
        Expect<InvalidDataException>(() => SkiaImageDecoder.DecodeToWriter(
            Convert.FromBase64String(WidePngBase64), writer, options: YoloImageDecoder.DecodeOptions),
            "Writer rejects oversized images.");
        Check(writer.WrittenCount == written, "Failed decode does not advance the writer.");

        YoloDecodedImage decodedJpeg = YoloImageDecoder.Load(
            Convert.FromBase64String(JpegBase64), CancellationToken.None);
        Check(decodedJpeg.Width == 2 && decodedJpeg.Height == 2, "JPEG dimensions.");
        Check(decodedJpeg.StrideBytes == 6, "Packed JPEG stride.");
        Check(decodedJpeg.Pixels.SequenceEqual(
            new byte[] { 254, 0, 0, 0, 255, 1, 0, 0, 254, 255, 255, 255 }),
            "JPEG RGB24 channel and row order.");

        YoloDecodedImage fromMemory = YoloImageDecoder.Load(
            png.AsMemory(), CancellationToken.None);
        Check(fromMemory.Pixels.SequenceEqual(decodedPng.Pixels), "Memory decoding matches bytes.");

        byte[] prefixed = new byte[png.Length + 2];
        png.CopyTo(prefixed, 2);
        using (var stream = new MemoryStream(prefixed, writable: false))
        {
            stream.Position = 2;
            YoloDecodedImage fromStream = YoloImageDecoder.Load(stream, CancellationToken.None);
            Check(fromStream.Pixels.SequenceEqual(decodedPng.Pixels), "Stream starts at current position.");
            Check(stream.CanRead, "Seekable stream remains open.");
        }
        using (var stream = new NonSeekableReadStream(png))
        {
            YoloDecodedImage fromStream = YoloImageDecoder.Load(stream, CancellationToken.None);
            Check(fromStream.Pixels.SequenceEqual(decodedPng.Pixels), "Non-seekable upload decoding.");
            Check(!stream.WasDisposed, "Non-seekable stream remains open.");
        }

        string directory = Path.Combine(Path.GetTempPath(), "maomi-yolo-image-tests-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            string path = Path.Combine(directory, "input.png");
            File.WriteAllBytes(path, png);
            Check(YoloImageDecoder.Load(path, CancellationToken.None).Pixels.SequenceEqual(decodedPng.Pixels),
                "Path decoding.");
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }

        Expect<ArgumentNullException>(() => YoloImageDecoder.Load((byte[])null!, CancellationToken.None),
            "Null encoded bytes.");
        Expect<ArgumentNullException>(() => YoloImageDecoder.Load((Stream)null!, CancellationToken.None),
            "Null stream.");
        Expect<InvalidDataException>(() => YoloImageDecoder.Load(new byte[64], CancellationToken.None),
            "Unsupported payload.");
        Expect<InvalidDataException>(() => YoloImageDecoder.Load(png.AsSpan(0, 8).ToArray(), CancellationToken.None),
            "Truncated PNG.");
        Expect<InvalidDataException>(() => YoloImageDecoder.Load(
            Convert.FromBase64String(WidePngBase64), CancellationToken.None), "Over-width PNG.");
        Expect<InvalidDataException>(() => YoloImageDecoder.Load(
            Convert.FromBase64String(LargePngBase64), CancellationToken.None), "Over-budget decoded PNG.");
        byte[] oversizedEncoded = new byte[YoloImageDecoder.MaximumEncodedBytes + 1];
        Expect<InvalidDataException>(() => YoloImageDecoder.Load(
            oversizedEncoded, CancellationToken.None), "Over-budget encoded bytes.");
        using (var oversizedStream = new NonSeekableReadStream(oversizedEncoded))
        {
            Expect<InvalidDataException>(() => YoloImageDecoder.Load(
                oversizedStream, CancellationToken.None), "Over-budget non-seekable stream.");
            Check(!oversizedStream.WasDisposed, "Rejected stream remains open.");
        }

        using var cancelled = new CancellationTokenSource();
        cancelled.Cancel();
        OperationCanceledException error = Expect<OperationCanceledException>(
            () => YoloImageDecoder.Load(png, cancelled.Token), "Pre-cancelled image decode.");
        Check(error.CancellationToken == cancelled.Token, "Cancellation token identity.");

        Console.WriteLine("PASS YOLO image decoding.");
    }

    public static void RunExtensions(YoloSession session)
    {
        byte[] png = Convert.FromBase64String(PngBase64);
        IReadOnlyList<YoloBox> expected = session.Detect(png);
        CheckSmallBoxes(expected);
        Expect<InvalidDataException>(() => session.Detect(new byte[20]), "Invalid pooled input.");
        Expect<InvalidDataException>(() => session.Detect(Convert.FromBase64String(LargePngBase64)),
            "Reject oversized RGB output before renting storage.");
        using var stop = new CancellationTokenSource();
        stop.Cancel();
        Expect<OperationCanceledException>(() => session.Detect(png, cancellationToken: stop.Token),
            "Cancel before renting RGB storage.");
        CheckBoxesEqual(expected, session.Detect(png), "Pooled recovery after failure.");

        string directory = Path.Combine(Path.GetTempPath(), "maomi-yolo-extension-tests-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            string path = Path.Combine(directory, "input.png");
            File.WriteAllBytes(path, png);
            CheckBoxesEqual(expected, session.Detect(path), "Path extension.");
            CheckBoxesEqual(expected, session.Detect(Convert.FromBase64String(JpegBase64)),
                "JPEG byte extension.");
            CheckBoxesEqual(expected, session.Detect(png.AsMemory()), "Memory extension.");
            using var stream = new NonSeekableReadStream(png);
            CheckBoxesEqual(expected, session.Detect(stream), "Stream extension.");
            Check(!stream.WasDisposed, "Extension leaves caller stream open.");
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
        Console.WriteLine("PASS YOLO encoded-image extensions.");
    }

    private static void CheckSmallBoxes(IReadOnlyList<YoloBox> boxes)
    {
        Check(boxes.Count == 2, "Small encoded image box count.");
        CheckBox(boxes[0], new YoloBox(0, 0.5f, 0.2f, 0.1f, 0, "person", 0.9f), "First small box.");
        CheckBox(boxes[1], new YoloBox(0.8f, 0.9f, 0.4f, 0.2f, 1, "car", 0.8f), "Second small box.");
    }

    private static void CheckBoxesEqual(IReadOnlyList<YoloBox> expected,
        IReadOnlyList<YoloBox> actual, string message)
    {
        Check(expected.Count == actual.Count, message + " count.");
        for (int index = 0; index < expected.Count; index++)
            CheckBox(actual[index], expected[index], message + $" box {index}.");
    }

    private static void CheckBox(YoloBox actual, YoloBox expected, string message)
    {
        Check(MathF.Abs(actual.X - expected.X) < 1e-5f &&
              MathF.Abs(actual.Y - expected.Y) < 1e-5f &&
              MathF.Abs(actual.Width - expected.Width) < 1e-5f &&
              MathF.Abs(actual.Height - expected.Height) < 1e-5f &&
              actual.ClassId == expected.ClassId && actual.ClassName == expected.ClassName &&
              MathF.Abs(actual.Confidence - expected.Confidence) < 1e-6f, message);
    }

    private static T Expect<T>(Action action, string message) where T : Exception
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

    private static void Check(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException("Test assertion failed: " + message);
    }

    private sealed class NonSeekableReadStream(byte[] bytes) : Stream
    {
        private readonly MemoryStream _inner = new(bytes, writable: false);

        public bool WasDisposed { get; private set; }
        public override bool CanRead => true;
        public override bool CanSeek => false;
        public override bool CanWrite => false;
        public override long Length => throw new NotSupportedException();
        public override long Position
        {
            get => throw new NotSupportedException();
            set => throw new NotSupportedException();
        }

        public override int Read(byte[] buffer, int offset, int count) =>
            _inner.Read(buffer, offset, count);
        public override void Flush() { }
        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
        public override void SetLength(long value) => throw new NotSupportedException();
        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();

        protected override void Dispose(bool disposing)
        {
            WasDisposed = true;
            if (disposing)
                _inner.Dispose();
            base.Dispose(disposing);
        }
    }
}
