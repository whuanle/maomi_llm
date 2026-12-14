namespace Maomi.LLM.Runtime.Models.Jev;

/// <summary>Caller-owned immutable result snapshot. Retained results are outside the engine workspace budget.</summary>
public sealed class JevResult
{
    internal JevResult(ReadOnlySpan<sbyte> logits, ReadOnlySpan<byte> scores, ReadOnlySpan<sbyte> nextState)
    {
        if (logits.Length != 4 || scores.Length != 4 || nextState.Length != 32)
            throw new ArgumentException("JEV result requires logits[4], scores[4], nextState[32].");
        Logits = Array.AsReadOnly(logits.ToArray());
        Scores = Array.AsReadOnly(scores.ToArray());
        _state = Array.AsReadOnly(nextState.ToArray());
    }

    public IReadOnlyList<sbyte> Logits { get; }
    public IReadOnlyList<byte> Scores { get; }
    public IReadOnlyList<sbyte> NextState => _state;
    private readonly System.Collections.ObjectModel.ReadOnlyCollection<sbyte> _state;
    internal void CopyState(sbyte[] destination) => _state.CopyTo(destination, 0);
}
