#if JEVOS_V5
namespace Maomi.LLM.Runtime.Models.Jev.JevOS.V5;
#else
namespace Maomi.LLM.Runtime.Models.Jev.JevOS;
#endif

/// <summary>Owned binary answer; logits are for vocabulary tokens "0" and "1", not generated text.</summary>
public sealed record JevOsResult(float NoLogit, float YesLogit, double YesProbability, int PromptTokens,
    IReadOnlyDictionary<string, IReadOnlyList<float>>? Diagnostics = null)
{
    public bool Answer => YesProbability >= .5;
}

public sealed class JevOsChoiceResult
{
    internal JevOsChoiceResult(int best, double confidence, double[] probabilities)
    { BestIndex = best; Confidence = confidence; Probabilities = Array.AsReadOnly(probabilities); }
    public int BestIndex { get; }
    public double Confidence { get; }
    public IReadOnlyList<double> Probabilities { get; }
    /// <summary>Combines independently executed candidate P(yes) values using the JevOS choice protocol.</summary>
    public static JevOsChoiceResult FromBinaryProbabilities(ReadOnlySpan<double> yesProbabilities)
    {
        DecisionProbabilities.Validate(yesProbabilities, 2, 26);
        double[] p = yesProbabilities.ToArray(); double sum = p.Sum();
        for (int i = 0; i < p.Length; i++) p[i] = sum > 0 ? p[i] / sum : 1d / p.Length;
        int best = 0; for (int i = 1; i < p.Length; i++) if (p[i] > p[best]) best = i;
        double uniform = 1d / p.Length;
        return new(best, Math.Clamp((p[best] - uniform) / (1 - uniform), 0, 1), p);
    }
}

public sealed class JevOsScoreResult
{
    internal JevOsScoreResult(double score, double confidence, double[] probabilities)
    { Score = score; Confidence = confidence; Probabilities = Array.AsReadOnly(probabilities); }
    public double Score { get; }
    public double Confidence { get; }
    public IReadOnlyList<double> Probabilities { get; }
    /// <summary>Combines P(level >= k), k=1..n-1, including nonmonotone independent answers through PAV.</summary>
    public static JevOsScoreResult FromThresholdProbabilities(ReadOnlySpan<double> thresholds)
    {
        DecisionProbabilities.Validate(thresholds, 1, 9);
        Span<double> sums = stackalloc double[9], ge = stackalloc double[9]; Span<int> counts = stackalloc int[9]; int pools = 0;
        foreach (double v in thresholds)
        {
            sums[pools] = v; counts[pools++] = 1;
            while (pools > 1 && sums[pools - 2] * counts[pools - 1] < sums[pools - 1] * counts[pools - 2])
            { sums[pools - 2] += sums[pools - 1]; counts[pools - 2] += counts[pools - 1]; pools--; }
        }
        int at = 0; for (int p = 0; p < pools; p++) for (int i = 0; i < counts[p]; i++) ge[at++] = Math.Clamp(sums[p] / counts[p], 0, 1);
        double[] probabilities = new double[thresholds.Length + 1]; double score = 0; int mode = 0;
        for (int i = 0; i < probabilities.Length; i++)
        {
            probabilities[i] = Math.Max(0, (i == 0 ? 1 : ge[i - 1]) - (i == thresholds.Length ? 0 : ge[i]));
            score += i * probabilities[i]; if (probabilities[i] > probabilities[mode]) mode = i;
        }
        double spread = 0, uniform = 0, middle = thresholds.Length / 2d;
        for (int i = 0; i < probabilities.Length; i++) { spread += probabilities[i] * Math.Abs(i - mode); uniform += Math.Abs(i - middle) / probabilities.Length; }
        return new(score, Math.Clamp(1 - spread / uniform, 0, 1), probabilities);
    }
}

internal static class DecisionProbabilities
{
    internal static void Validate(ReadOnlySpan<double> values, int minimum, int maximum)
    {
        if (values.Length < minimum || values.Length > maximum) throw new ArgumentException($"Expected {minimum}..{maximum} probabilities.", nameof(values));
        foreach (double value in values) if (!double.IsFinite(value) || value < 0 || value > 1) throw new ArgumentOutOfRangeException(nameof(values), "Probabilities must be finite and in [0,1].");
    }
}
