namespace Maomi.LLM.Runtime.Models.Decision;

/// <summary>Reusable classifier for a fixed set of choices.</summary>
public sealed class DecisionModel(ModelHandle<DecisionSession> handle) : IDisposable
{
    public DecisionAnswer Classify(string text, params string[] labels)
    {
        ArgumentNullException.ThrowIfNull(labels);
        return Choose(text, "Choose the best matching label.", labels.Select(label => new DecisionOption(label)).ToArray());
    }

    public DecisionAnswer Choose(string text, string instructions, IReadOnlyList<DecisionOption> options,
        CancellationToken cancellationToken = default)
        => handle.Session.Choose(text, instructions, options, cancellationToken).Answers.Single();

    public void Dispose() => handle.Dispose();
}
