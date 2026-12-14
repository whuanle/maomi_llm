using System.Security.Cryptography;
using System.Text.Json;

namespace Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

// Frozen tokenizers 0.21.4 / Oniguruma scalar categories, not the host runtime's Unicode tables.
internal sealed class UnicodeCategories
{
    private readonly (int First, int Last)[] _letters, _numbers;
    internal const string Hash = "bb81774dfc7e7a5df9ac8796c2a7b6a7b760a0fee4dba39deb913ee45cb7c673";
    internal UnicodeCategories()
    {
        using Stream stream = typeof(UnicodeCategories).Assembly.GetManifestResourceStream("Maomi.LLM.JevEmbed.UnicodeCategories.json") ?? throw new InvalidOperationException("Missing frozen Unicode resource.");
        byte[] bytes = new byte[37583]; stream.ReadExactly(bytes);
        if (stream.ReadByte() != -1 || Convert.ToHexStringLower(SHA256.HashData(bytes)) != Hash) throw new InvalidOperationException("Frozen Unicode resource digest mismatch.");
        using var doc = JsonDocument.Parse(bytes, new JsonDocumentOptions { MaxDepth = 8 });
        var ranges = doc.RootElement.GetProperty("ranges");
        _letters = Read(ranges.GetProperty("L")); _numbers = Read(ranges.GetProperty("N"));
    }
    private static (int, int)[] Read(JsonElement array) => array.EnumerateArray().Select(r => (r[0].GetInt32(), r[1].GetInt32())).ToArray();
    internal bool Letter(int scalar) => Contains(_letters, scalar);
    internal bool Number(int scalar) => Contains(_numbers, scalar);
    private static bool Contains((int First, int Last)[] ranges, int value)
    {
        int lo = 0, hi = ranges.Length - 1;
        while (lo <= hi) { int mid = lo + (hi - lo) / 2; var r = ranges[mid]; if (value < r.First) hi = mid - 1; else if (value > r.Last) lo = mid + 1; else return true; }
        return false;
    }
    internal static bool White(int c) => c is >= 9 and <= 13 or 32 or 0x85 or 0xA0 or 0x1680 or >= 0x2000 and <= 0x200A or 0x2028 or 0x2029 or 0x202F or 0x205F or 0x3000;
    internal static bool Strip(int c) => White(c) || c is >= 0x1C and <= 0x1F;
}
