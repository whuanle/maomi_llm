using System.Collections.ObjectModel;
using System.Text;

namespace Maomi.LLM.Runtime.Models.Decision;

public enum DecisionKind { Choice, Score, Noul }
public sealed record DecisionOption(string Label, string? Description = null);

/// <summary>Immutable bounded question. Native modules retain their own rendering/calibration semantics.</summary>
public sealed class DecisionQuestion
{
    private DecisionQuestion(string id, DecisionKind kind, string instructions, DecisionOption[] options)
    { Id = id; Kind = kind; Instructions = instructions; Options = Array.AsReadOnly(options); }
    public string Id { get; }
    public DecisionKind Kind { get; }
    public string Instructions { get; }
    public IReadOnlyList<DecisionOption> Options { get; }
    public static DecisionQuestion Choose(string id, string instructions, IReadOnlyList<DecisionOption> options)
        => Create(id, DecisionKind.Choice, instructions, options);
    public static DecisionQuestion Score(string id, string instructions, IReadOnlyList<string> levels)
    {
        ArgumentNullException.ThrowIfNull(levels);
        if (levels.Count is < 2 or > 10) throw new ArgumentOutOfRangeException(nameof(levels));
        return Create(id, DecisionKind.Score, instructions, levels.Select((x, i) => new DecisionOption(i.ToString(System.Globalization.CultureInfo.InvariantCulture), x)).ToArray());
    }
    public static DecisionQuestion Noul(string id, string instructions, string? falseDescription = null, string? trueDescription = null)
        => Create(id, DecisionKind.Noul, instructions, [new("false", falseDescription), new("true", trueDescription)]);
    private static DecisionQuestion Create(string id, DecisionKind kind, string instructions, IReadOnlyList<DecisionOption> options)
    {
        DecisionText.Validate(id, 128); DecisionText.Validate(instructions, 8192);
        if (id.Length == 0) throw new ArgumentException("Question ID is empty.", nameof(id));
        ArgumentNullException.ThrowIfNull(options);
        if (options.Count is < 2 or > 26) throw new ArgumentOutOfRangeException(nameof(options));
        DecisionOption[] copy = new DecisionOption[options.Count]; HashSet<string> labels = new(StringComparer.Ordinal);
        for (int i = 0; i < copy.Length; i++)
        {
            DecisionOption option = options[i]; ArgumentNullException.ThrowIfNull(option);
            DecisionText.Validate(option.Label, 1024); if (option.Description is { } text) DecisionText.Validate(text, 8192);
            if (option.Label.Length == 0 || !labels.Add(option.Label)) throw new ArgumentException("Option labels must be distinct and nonempty.", nameof(options));
            copy[i] = option;
        }
        return new(id, kind, instructions, copy);
    }
}

public sealed class DecisionRequest
{
    public DecisionRequest(string state, IReadOnlyList<DecisionQuestion> questions, bool captureDiagnostics = false)
    {
        DecisionText.Validate(state, 32768); ArgumentNullException.ThrowIfNull(questions);
        if (questions.Count is < 1 or > 8) throw new ArgumentOutOfRangeException(nameof(questions));
        DecisionQuestion[] copy = new DecisionQuestion[questions.Count]; HashSet<string> ids = new(StringComparer.Ordinal);
        long bytes = 512 + state.Length * 2L;
        for (int i = 0; i < copy.Length; i++)
        {
            DecisionQuestion question = questions[i]; ArgumentNullException.ThrowIfNull(question);
            if (!ids.Add(question.Id)) throw new ArgumentException("Question IDs must be distinct.", nameof(questions));
            copy[i] = question;
            bytes += 256L + question.Id.Length * 2L + question.Instructions.Length * 2L;
            foreach (var option in question.Options) bytes += 128L + option.Label.Length * 2L + (option.Description?.Length ?? 0) * 2L;
        }
        if (bytes > 256 * 1024) throw new EngineException(EngineError.InputLimitExceeded, "Combined request exceeds its 256 KiB retained representation bound.", "input");
        State = state; Questions = Array.AsReadOnly(copy); CaptureDiagnostics = captureDiagnostics; InputBytes = bytes;
    }
    public string State { get; }
    public IReadOnlyList<DecisionQuestion> Questions { get; }
    public bool CaptureDiagnostics { get; }
    public long InputBytes { get; }
    public static DecisionRequest Choose(string state, string instructions, IReadOnlyList<DecisionOption> options, bool diagnostics = false)
        => new(state, [DecisionQuestion.Choose("answer", instructions, options)], diagnostics);
    public static DecisionRequest Score(string state, string instructions, IReadOnlyList<string> levels, bool diagnostics = false)
        => new(state, [DecisionQuestion.Score("answer", instructions, levels)], diagnostics);
    public static DecisionRequest Noul(string state, string instructions, bool diagnostics = false)
        => new(state, [DecisionQuestion.Noul("answer", instructions)], diagnostics);
}

public sealed class DecisionAnswer
{
    public DecisionAnswer(DecisionQuestion question, ReadOnlySpan<float> logits, double temperature = 1)
    {
        if (logits.Length != question.Options.Count || !double.IsFinite(temperature) || temperature <= 0) throw new ArgumentException("Invalid logit shape/temperature.");
        Id = question.Id; Kind = question.Kind;
        float[] z = logits.ToArray(); double[] p = new double[z.Length]; double max = double.NegativeInfinity;
        foreach (float value in z) { if (!float.IsFinite(value)) throw new EngineException(EngineError.InvalidModelSchema, "Nonfinite decision logit.", "weights"); max = Math.Max(max, value / temperature); }
        double sum = 0; for (int i = 0; i < z.Length; i++) sum += p[i] = Math.Exp(z[i] / temperature - max);
        int best = 0; double expected = 0, entropy = 0;
        for (int i = 0; i < p.Length; i++) { p[i] /= sum; expected += i * p[i]; if (p[i] > p[best]) best = i; if (p[i] > 0) entropy -= p[i] * Math.Log(p[i]); }
        BestIndex = best; Label = question.Options[best].Label; Confidence = p[best]; Entropy = entropy;
        ExpectedLevel = question.Kind == DecisionKind.Score ? expected : null;
        YesProbability = question.Kind == DecisionKind.Noul ? p[1] : null;
        Logits = Array.AsReadOnly(z); Probabilities = Array.AsReadOnly(p);
    }
    public string Id { get; }
    public DecisionKind Kind { get; }
    public int BestIndex { get; }
    public string Label { get; }
    public double Confidence { get; }
    public double Entropy { get; }
    public double? ExpectedLevel { get; }
    public double? YesProbability { get; }
    public IReadOnlyList<float> Logits { get; }
    public IReadOnlyList<double> Probabilities { get; }
}
public sealed record DecisionResult(IReadOnlyList<DecisionAnswer> Answers, int ComputedTokens,
    IReadOnlyDictionary<string, IReadOnlyList<float>>? Diagnostics = null);

public static class DecisionText
{
    private static readonly UTF8Encoding Utf8 = new(false, true);
    public static void Validate(string text, int maxBytes)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (text.Length > maxBytes) throw new EngineException(EngineError.InputLimitExceeded, "Text exceeds bounded input bytes.", "input");
        int bytes;
        try { bytes = Utf8.GetByteCount(text); } catch (EncoderFallbackException e) { throw new ArgumentException("Invalid UTF-16.", nameof(text), e); }
        if (bytes > maxBytes) throw new EngineException(EngineError.InputLimitExceeded, "Text exceeds bounded UTF-8 input bytes.", "input");
    }
}
