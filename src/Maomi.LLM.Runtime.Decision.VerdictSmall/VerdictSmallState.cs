using System.Globalization;
using System.Text.Json;

namespace Maomi.LLM.Runtime.Models.Decision.VerdictSmall;

/// <summary>Pinned Verdict render_state: insertion-order dotted objects, scalar lists, indexed nested lists.</summary>
public static class VerdictSmallState
{
    public static string Render(JsonElement state)
    {
        if (state.GetRawText().Length > 32768) throw new EngineException(EngineError.InputLimitExceeded, "JSON state exceeds its bound.", "state");
        string result = RenderValue(state, 0); DecisionText.Validate(result, 32768); return result;
    }
    public static string Render(string state)
    {
        DecisionText.Validate(state, 32768); string trimmed = Strip(state);
        if (trimmed.StartsWith('{') && trimmed.EndsWith('}'))
        {
            try { using var doc = JsonDocument.Parse(trimmed, new() { MaxDepth = 32 }); return Render(doc.RootElement); }
            catch (JsonException) { }
        }
        return state;
    }
    private static string Strip(string text)
    {
        static bool Space(char value) => char.IsWhiteSpace(value) || value is >= '\u001c' and <= '\u001f';
        int start = 0, end = text.Length;
        while (start < end && Space(text[start])) start++;
        while (end > start && Space(text[end-1])) end--;
        return text[start..end];
    }
    public static DecisionRequest Request(JsonElement state, IReadOnlyList<DecisionQuestion> questions, bool diagnostics = false)
        => new(Render(state), questions, diagnostics);
    private static string RenderValue(JsonElement value, int depth)
    {
        if (depth > 32) throw new ArgumentException("JSON state depth exceeds 32.", nameof(value));
        if (value.ValueKind == JsonValueKind.Null) return "";
        if (value.ValueKind == JsonValueKind.String) return Render(value.GetString()!);
        if (value.ValueKind == JsonValueKind.Array) return string.Join('\n', value.EnumerateArray().Select(x => RenderValue(x, depth + 1)));
        if (value.ValueKind != JsonValueKind.Object) return Scalar(value);
        List<string> lines = new(); Walk("", value, depth); return string.Join('\n', lines);
        void Walk(string prefix, JsonElement item, int level)
        {
            if (level > 32) throw new ArgumentException("JSON state depth exceeds 32.", nameof(value));
            if (item.ValueKind == JsonValueKind.Object)
            {
                HashSet<string> names = new(StringComparer.Ordinal);
                foreach (var pair in item.EnumerateObject())
                {
                    if (!names.Add(pair.Name)) throw new ArgumentException("Duplicate JSON state keys.", nameof(value));
                    Walk(prefix.Length == 0 ? pair.Name : prefix + "." + pair.Name, pair.Value, level + 1);
                }
            }
            else if (item.ValueKind == JsonValueKind.Array)
            {
                var items = item.EnumerateArray().ToArray();
                if (items.Length > 0 && items.All(x => x.ValueKind is not (JsonValueKind.Object or JsonValueKind.Array)))
                    lines.Add(prefix + ": " + string.Join(", ", items.Select(Scalar)));
                else for (int i = 0; i < items.Length; i++) Walk(prefix + $"[{i}]", items[i], level + 1);
            }
            else lines.Add(prefix + ": " + Scalar(item));
        }
    }
    private static string Scalar(JsonElement value) => value.ValueKind switch
    {
        JsonValueKind.Null => "None", JsonValueKind.True => "True", JsonValueKind.False => "False",
        JsonValueKind.String => value.GetString()!, JsonValueKind.Number => Number(value), _ => throw new ArgumentException("Invalid JSON scalar.")
    };
    private static string Number(JsonElement value)
    {
        string raw = value.GetRawText();
        if (!raw.Contains('.') && !raw.Contains('e') && !raw.Contains('E')) return raw == "-0" ? "0" : raw;
        double number = value.GetDouble(); if (!double.IsFinite(number)) throw new ArgumentException("Nonfinite JSON number.");
        string text = number.ToString("R", CultureInfo.InvariantCulture).ToLowerInvariant();
        if (Math.Abs(number) >= 1e16 && !text.Contains('e')) text = number.ToString("0.################e+00", CultureInfo.InvariantCulture);
        return text.Contains('e') || text.Contains('.') ? text : text + ".0";
    }
}
