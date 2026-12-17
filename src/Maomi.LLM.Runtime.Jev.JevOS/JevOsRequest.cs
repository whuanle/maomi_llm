using System.Text;

#if JEVOS_V5
namespace Maomi.LLM.Runtime.Models.Jev.JevOS.V5;
#else
namespace Maomi.LLM.Runtime.Models.Jev.JevOS;
#endif

/// <summary>Bounded immutable input owned by the caller; Core accounts its retained representation at Submit.</summary>
public sealed class JevOsRequest
{
    private static readonly UTF8Encoding Utf8 = new(false, true);
    private JevOsRequest(JevOsRequestKind kind, string[] prompts, int[]? tokens = null,
        bool diagnostics = false, bool addBos = false, int maxTokens = 512)
    {
        Kind = kind; Prompts = prompts; Tokens = tokens; CaptureDiagnostics = diagnostics; AddBos = addBos; MaxTokens = maxTokens;
        InputBytes = 256L + prompts.Length * 32L + (tokens?.Length ?? 0) * 4L;
        foreach (string prompt in prompts) InputBytes += 24L + prompt.Length * 2L;
    }
    public JevOsRequestKind Kind { get; }
    internal string[] Prompts { get; }
    internal int[]? Tokens { get; }
    internal bool CaptureDiagnostics { get; }
    internal bool AddBos { get; }
    internal int MaxTokens { get; }
    /// <summary>Conservative retained object/array/UTF-16 payload allowance, rather than just source UTF-8 length.</summary>
    public long InputBytes { get; }

    public static JevOsRequest Run(string evidence, string question) => RunPrompt(JevOsSession.BuildPrompt(evidence, question));
    /// <summary>Two or three independent binary prompts. Results preserve the input order.</summary>
    public static JevOsRequest RunBatch(ReadOnlySpan<(string Evidence, string Question)> items)
    {
        if (items.Length is < 2 or > 3) throw new ArgumentOutOfRangeException(nameof(items));
        var prompts = new string[items.Length];
        for (int i = 0; i < prompts.Length; i++)
            prompts[i] = JevOsSession.BuildPrompt(items[i].Evidence, items[i].Question);
        return new(JevOsRequestKind.Batch, prompts);
    }
    public static JevOsRequest RunPrompt(string prompt, bool captureDiagnostics = false)
    { ValidateText(prompt); return new(JevOsRequestKind.Binary, [prompt], diagnostics: captureDiagnostics); }
    /// <summary>Copies at most 512 IDs before returning; never retains the caller's span or array.</summary>
    public static JevOsRequest RunTokens(ReadOnlySpan<int> promptTokens, bool captureDiagnostics = false)
    {
        if (promptTokens.Length is < 1 or > 512) throw Limit("Prompt must contain 1..512 tokens.");
        foreach (int id in promptTokens) if ((uint)id >= JevOsProfile.Vocab) throw new ArgumentOutOfRangeException(nameof(promptTokens));
        return new(JevOsRequestKind.Binary, [], promptTokens.ToArray(), captureDiagnostics);
    }
    public static JevOsRequest TokenizePrompt(string text, bool addBos = false, int maxTokens = 512)
    {
        if (maxTokens is < 1 or > 512) throw Limit("Token limit must be between 1 and 512.");
        ValidateText(text); return new(JevOsRequestKind.Tokenize, [text], addBos: addBos, maxTokens: maxTokens);
    }
    public static JevOsRequest Choose(string evidence, string instructions, IReadOnlyList<string> candidates)
        => Decision(evidence, instructions, candidates, false);
    public static JevOsRequest Score(string evidence, string instructions, IReadOnlyList<string> levels)
        => Decision(evidence, instructions, levels, true);
    private static JevOsRequest Decision(string evidence, string instructions, IReadOnlyList<string> entries, bool score)
    {
        ArgumentNullException.ThrowIfNull(evidence); ArgumentNullException.ThrowIfNull(instructions); ArgumentNullException.ThrowIfNull(entries);
        if (instructions.Length > 8192) throw Limit("Instructions exceed JevOS limit.");
        int count = entries.Count, maximum = score ? 10 : 26;
        if (count < 2 || count > maximum) throw new ArgumentOutOfRangeException(nameof(entries), $"Expected 2..{maximum} entries.");
        string[] values = new string[count]; var seen = new HashSet<string>(StringComparer.Ordinal);
        for (int i = 0; i < count; i++)
        {
            string value = entries[i]; ArgumentNullException.ThrowIfNull(value);
            if (value.Length is < 1 or > 8192 || !seen.Add(value)) throw new ArgumentException("Entries must be distinct nonempty bounded strings.", nameof(entries));
            values[i] = value;
        }
        string body = score ? instructions + "\nScale from lowest to highest: " + string.Join(" < ", values)
            : instructions + "\nCandidates:" + string.Concat(values.Select(v => "\n- " + v));
        string[] prompts = new string[score ? count - 1 : count];
        for (int i = 0; i < prompts.Length; i++)
        {
            string question = score ? body + "\nIs the answer at the following level or higher?\nLevel: " + values[i + 1]
                : body + "\nAmong the candidates, is it this one?\nCandidate: " + values[i];
            prompts[i] = JevOsSession.BuildPrompt(evidence, question);
        }
        return new(score ? JevOsRequestKind.Score : JevOsRequestKind.Choose, prompts);
    }
    private static void ValidateText(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (text.Length > 32768) throw Limit("Text exceeds 32768 UTF-8 bytes.");
        int count;
        try { count = Utf8.GetByteCount(text); }
        catch (EncoderFallbackException error) { throw new ArgumentException("Text contains invalid UTF-16.", nameof(text), error); }
        if (count > 32768) throw Limit("Text exceeds 32768 UTF-8 bytes.");
    }
    private static EngineException Limit(string message) => new(EngineError.InputLimitExceeded, message, "input");
}

public enum JevOsRequestKind { Binary, Tokenize, Choose, Score, Batch }

/// <summary>Exactly one result is populated according to the request kind. Results own their storage.</summary>
public sealed record JevOsOutput(JevOsResult? Binary = null, IReadOnlyList<int>? Tokens = null,
    JevOsChoiceResult? Choice = null, JevOsScoreResult? Score = null)
{
    [System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)]
    public IReadOnlyList<JevOsResult>? Batch { get; init; }
}
