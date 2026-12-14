namespace Maomi.LLM.Runtime.Models.Decision.WattFlash;

internal sealed class WattLayout(int[] ids, int[] positions, int[] segments, int[][] markers, string[] truncated)
{
    internal readonly int[] Ids = ids, Positions = positions, Segments = segments;
    internal readonly int[][] Markers = markers;
    internal readonly string[] Truncated = truncated;
    internal static WattLayout Build(DecisionRequest request, DecisionModelConstants constants, CancellationToken token)
    {
        List<string>? truncated = null;
        int[] Encode(string text) => constants.Encode(text.Replace("<mask>", " ", StringComparison.Ordinal), false, 32768, token);
        int[] stateTokens = Encode(request.State);
        int state = stateTokens.Length + 2;
        if (state > 8192) throw new EngineException(EngineError.InputLimitExceeded, "State exceeds packed token limit.", "tokens");
        List<int> ids = new(Math.Min(8192, state + 32)) { 2 };
        ids.AddRange(stateTokens); ids.Add(1);
        // DecisionRequest admits at most eight questions. Record each end so the final two arrays need no growth.
        Span<int> ends = stackalloc int[request.Questions.Count];
        int[][] markers = new int[request.Questions.Count][];
        for (int qi = 0; qi < request.Questions.Count; qi++)
        {
            var question = request.Questions[qi]; string kind = question.Kind switch { DecisionKind.Choice => "choice", DecisionKind.Score => "score", _ => "noul" };
            int[] instruction = Encode(kind + " question: " + question.Instructions);
            if (instruction.Length > 256) (truncated ??= new()).Add(question.Id + ".instructions");
            ids.AddRange(instruction.AsSpan(0, Math.Min(instruction.Length, 256)));
            int[] offsets = markers[qi] = new int[question.Options.Count];
            for (int i = 0; i < offsets.Length; i++)
            {
                var option = question.Options[i]; string text = question.Kind switch
                {
                    DecisionKind.Choice => string.IsNullOrEmpty(option.Description) ? option.Label : option.Label + ": " + option.Description,
                    DecisionKind.Score => $"level {i}: " + (option.Description ?? "None"),
                    _ => option.Label + ": " + (string.IsNullOrEmpty(option.Description) ? i == 0 ? "no, the statement does not hold" : "yes, the statement holds" : option.Description)
                };
                int[] tokens = Encode(" " + text); if (tokens.Length > 64) (truncated ??= new()).Add(question.Id + $".options[{i}]");
                offsets[i] = ids.Count; ids.Add(4); ids.AddRange(tokens.AsSpan(0, Math.Min(tokens.Length, 64)));
            }
            ids.Add(1);
            if (ids.Count > 8192) throw new EngineException(EngineError.InputLimitExceeded, "Combined packed request exceeds 8192 tokens.", "tokens");
            ends[qi] = ids.Count;
        }
        int[] positions = new int[ids.Count], segments = new int[ids.Count];
        for (int i = 0; i < state; i++) positions[i] = i;
        int start = state;
        for (int qi = 0; qi < ends.Length; qi++)
        {
            for (int i = start; i < ends[qi]; i++) { positions[i] = state + i - start; segments[i] = qi + 1; }
            start = ends[qi];
        }
        token.ThrowIfCancellationRequested(); return new(ids.ToArray(), positions, segments, markers, truncated?.ToArray() ?? []);
    }
    internal DecisionLayout Snapshot() => new(Array.AsReadOnly(Ids), Array.AsReadOnly(Positions), Array.AsReadOnly(Segments),
        Array.AsReadOnly(Markers.Select(x => (IReadOnlyList<int>)Array.AsReadOnly(x)).ToArray()));
}
