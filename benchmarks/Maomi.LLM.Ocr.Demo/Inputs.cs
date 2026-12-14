using System.Security.Cryptography;
using System.Text.Json;
using Maomi.LLM.Runtime.Models.Ocr;

internal sealed record Picture(string Key, string Truth, string Sha256, byte[] Pixels, int Width, int Height, int Stride)
{
    public ImageView View => new(Pixels, Width, Height, Stride, ImagePixelFormat.Rgb24);

    public static Picture[] Read(string directory, bool pages)
    {
        byte[] manifest = File.ReadAllBytes(Path.Combine(directory, "manifest.json"));
        if (Convert.ToHexString(SHA256.HashData(manifest)).ToLowerInvariant() != "790c1d345f788b1fe964c48f41db0781af95bbb6711581450e7e788411174b15")
            throw new InvalidDataException("Unexpected OCR fixture manifest.");
        using var document = JsonDocument.Parse(manifest);
        List<Picture> pictures = [];
        foreach (var asset in document.RootElement.GetProperty("raw_assets").EnumerateArray())
        {
            string key = asset.GetProperty("key").GetString()!;
            if (asset.GetProperty("pixel_format").GetString() != "RGB24" ||
                !key.StartsWith(pages ? "page-" : "line-", StringComparison.Ordinal)) continue;
            var truth = asset.GetProperty("truth");
            string text = pages ? string.Join("\n", truth.GetProperty("lines").EnumerateArray()
                .Select(line => line.GetProperty("text").GetString())) : truth.GetProperty("text").GetString()!;
            byte[] bytes = File.ReadAllBytes(Path.Combine(directory, asset.GetProperty("path").GetString()!));
            string hash = Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant();
            if (hash != asset.GetProperty("sha256").GetString()) throw new InvalidDataException(key);
            pictures.Add(new(key, text, hash, bytes, asset.GetProperty("width").GetInt32(),
                asset.GetProperty("height").GetInt32(), asset.GetProperty("stride_bytes").GetInt32()));
        }
        if (pictures.Count != (pages ? 2 : 6)) throw new InvalidDataException("Incomplete OCR fixtures.");
        return pictures.ToArray();
    }
}
