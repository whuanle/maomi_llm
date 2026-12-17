#if JEVOS_V5
namespace Maomi.LLM.Runtime.Models.Jev.JevOS.V5;
#else
namespace Maomi.LLM.Runtime.Models.Jev.JevOS;
#endif

public sealed partial class JevOsSession
{
    /// <summary>One Core operation, with a yield between independent binary candidates.</summary>
    public JevOsChoiceResult Choose(string evidence, string instructions, IReadOnlyList<string> candidates, CancellationToken cancellationToken = default)
    {
        CheckOpen(); cancellationToken.ThrowIfCancellationRequested();
        return Execute(JevOsRequest.Choose(evidence, instructions, candidates), cancellationToken).Choice!;
    }
    /// <summary>One Core operation, with ordinal thresholds combined using the original PAV protocol.</summary>
    public JevOsScoreResult Score(string evidence, string instructions, IReadOnlyList<string> levels, CancellationToken cancellationToken = default)
    {
        CheckOpen(); cancellationToken.ThrowIfCancellationRequested();
        return Execute(JevOsRequest.Score(evidence, instructions, levels), cancellationToken).Score!;
    }
}
