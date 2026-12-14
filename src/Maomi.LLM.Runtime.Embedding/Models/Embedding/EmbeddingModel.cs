namespace Maomi.LLM.Runtime.Models.Embedding;

/// <summary>A reusable encoder with an owned session and model lifetime.</summary>
public sealed class EmbeddingModel : IEmbeddingSession
{
    private readonly IEmbeddingSession _session;
    private readonly IDisposable _owner;

    /// <summary>The owner is responsible for disposing the supplied session and its resources.</summary>
    public EmbeddingModel(IEmbeddingSession session, IDisposable owner)
    {
        _session = session ?? throw new ArgumentNullException(nameof(session));
        _owner = owner ?? throw new ArgumentNullException(nameof(owner));
    }

    public EmbeddingResult Run(string input, CancellationToken cancellationToken = default)
        => _session.Run(input, cancellationToken);

    public IReadOnlyList<float> Embed(string text, CancellationToken cancellationToken = default)
        => Run(text, cancellationToken).Vector;

    public double Similarity(string first, string second, CancellationToken cancellationToken = default)
    {
        var a = Embed(first, cancellationToken);
        var b = Embed(second, cancellationToken);
        if (a.Count != b.Count) throw new InvalidOperationException("Embedding dimensions differ.");
        double dot = 0, left = 0, right = 0;
        for (int i = 0; i < a.Count; i++)
        {
            double x = a[i], y = b[i];
            dot += x * y;
            left += x * x;
            right += y * y;
        }
        if (left == 0 || right == 0) throw new InvalidOperationException("Cannot compare a zero vector.");
        return Math.Clamp(dot / Math.Sqrt(left * right), -1, 1);
    }

    public void Dispose() => _owner.Dispose();
}
