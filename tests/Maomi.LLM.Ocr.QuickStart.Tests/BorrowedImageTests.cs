using Maomi.LLM.Runtime.Models.Ocr;

internal static class BorrowedImageTests
{
    internal static void Run(byte[] encoded)
    {
        var expected = OcrImage.Load(encoded);
        var pixels = expected.AsView().Pixels;
        byte[] storage = new byte[pixels.Length + 61];
        storage.AsSpan().Fill(0xA7);
        Memory<byte> destination = storage.AsMemory(7);

        var borrowed = OcrImage.LoadInto(encoded, destination);
        var actual = borrowed.AsView();
        if (actual.Width != expected.Width || actual.Height != expected.Height ||
            actual.StrideBytes != expected.Width * 3 || actual.Format != ImagePixelFormat.Rgb24 ||
            !actual.Pixels.SequenceEqual(pixels) ||
            !actual.Pixels.Overlaps(destination.Span, out var offset) || offset != 0)
            throw new InvalidDataException("RGB decode, visible extent or storage identity changed.");
        if (storage.AsSpan(0, 7).ContainsAnyExcept((byte)0xA7) ||
            destination.Span[pixels.Length..].ContainsAnyExcept((byte)0xA7))
            throw new InvalidDataException("Borrowed decode modified unused bytes.");

        int x = expected.Width / 2, y = expected.Height / 2;
        int w = expected.Width - x, h = expected.Height - y;
        var crop = borrowed.Crop(x, y, w, h).AsView();
        if (!crop.CopyPackedPixels().SequenceEqual(expected.Crop(x, y, w, h).AsView().CopyPackedPixels()) ||
            crop.Pixels.Length != pixels.Length - y * actual.StrideBytes - x * 3)
            throw new InvalidDataException("Crop leaked the unused storage tail.");

        // Drop all readers before reusing storage. Keep a second independent
        // image alive across failures and a new decode into the first buffer.
        var other = OcrImage.LoadInto(encoded, new byte[pixels.Length]);
        int shortLength = pixels.Length - 1;
        Expect<ArgumentException>(() => OcrImage.LoadInto(encoded, destination[..shortLength]));
        Expect<ArgumentException>(() => OcrImage.LoadInto(encoded, encoded));
        Expect<InvalidDataException>(() => OcrImage.LoadInto(new byte[64], destination));
        Expect<OperationCanceledException>(() => OcrImage.LoadInto(encoded, destination, new CancellationToken(true)));
        destination.Span.Fill(0x51);
        if (!other.AsView().Pixels.SequenceEqual(pixels))
            throw new InvalidDataException("Independent RGB storage changed.");
        if (!OcrImage.LoadInto(encoded, destination).AsView().Pixels.SequenceEqual(pixels))
            throw new InvalidDataException("RGB decode failed to recover.");
    }

    private static void Expect<T>(Action call) where T : Exception
    {
        try { call(); }
        catch (T) { return; }
        throw new InvalidOperationException($"Expected {typeof(T).Name}.");
    }
}
