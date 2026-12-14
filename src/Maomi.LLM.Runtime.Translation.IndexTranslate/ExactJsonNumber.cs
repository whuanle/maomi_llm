using System.Globalization;
using System.Numerics;
using System.Text.Json;

namespace Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

/// <summary>Exact decimal-rational equality for already syntax-checked, bounded JSON numbers.</summary>
internal static class ExactJsonNumber
{
    private readonly record struct Canonical(bool Negative, string Digits, BigInteger Exponent);

    internal static bool Equal(JsonElement actual, JsonElement expected, CancellationToken ct) =>
        IsInteger(actual.GetRawText()) == IsInteger(expected.GetRawText()) &&
        Normalize(actual.GetRawText(), ct) == Normalize(expected.GetRawText(), ct);

    private static bool IsInteger(string text) => text.AsSpan().IndexOfAny('.', 'e', 'E') < 0;

    private static Canonical Normalize(string raw, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        // ValidateConfig bounds the entire UTF-8 document at 65536 bytes. Never expand
        // a power of ten: even an exponent with thousands of digits remains bounded
        // metadata, rather than an allocation proportional to the exponent's value.
        int exponentAt = raw.AsSpan().IndexOfAny('e', 'E');
        if (exponentAt < 0) exponentAt = raw.Length;
        bool negative = raw[0] == '-';
        int start = negative ? 1 : 0;
        int point = raw.AsSpan(start, exponentAt - start).IndexOf('.');
        int fractionalDigits = point < 0 ? 0 : exponentAt - start - point - 1;
        string digits = raw[start..exponentAt].Replace(".", "", StringComparison.Ordinal);
        int first = 0;
        while (first < digits.Length && digits[first] == '0')
        {
            ct.ThrowIfCancellationRequested();
            first++;
        }
        // Signed zero with any decimal scale or exponent is exactly zero. There
        // is no need to parse an irrelevant huge exponent for an all-zero coefficient.
        if (first == digits.Length) return new(false, "0", BigInteger.Zero);
        int last = digits.Length;
        while (digits[last - 1] == '0')
        {
            ct.ThrowIfCancellationRequested();
            last--;
        }
        BigInteger exponent = exponentAt == raw.Length ? BigInteger.Zero :
            BigInteger.Parse(raw.AsSpan(exponentAt + 1), NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture);
        exponent += digits.Length - last - fractionalDigits;
        ct.ThrowIfCancellationRequested();
        return new(negative, digits[first..last], exponent);
    }
}
