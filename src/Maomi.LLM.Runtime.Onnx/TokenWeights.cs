using Maomi.LLM.Runtime.Memory;

namespace Maomi.LLM.Runtime.Onnx;

internal sealed partial class CompiledGraph
{
    // Image slices survive recompilation across sequence lengths. Never use a
    // graph slot number as a cross-session identity, or pack the same slice twice.
    internal sealed class TokenWeights(MemoryReservation reservation) : IDisposable
    {
        internal readonly Dictionary<(ReadOnlyMemory<byte> Data, int Width), float[]> Panels = [];
        public void Dispose() => reservation.Dispose();
    }

    internal bool UsesPackedWeights => _tokenPanels != null;

    internal TokenWeights? TryPackTokens(MemoryBudget budget, CancellationToken ct)
    {
        if (_tokenBias == null) return null;
        var matrices = new Dictionary<(ReadOnlyMemory<byte>, int), Value>();
        long bytes = 256;
        for (int i = 0; i < code.Length; i++)
        {
            if (_tokenBias[i] == null) continue;
            var matrix = code[i].Inputs[1];
            var data = constants[matrix.Slot];
            if (matrices.TryAdd((data, matrix.Shape[1]), matrix))
                bytes += data.Length + 256L;
        }

        // The workspace and session slot have already been admitted. Insufficient
        // room for the optional cache must not prevent the regular session.
        MemoryReservation reservation;
        try { reservation = budget.Reserve(bytes); }
        catch (EngineException e) when (e.Code == EngineError.BudgetExceeded) { return null; }
        try
        {
            var weights = new TokenWeights(reservation);
            foreach (var (key, matrix) in matrices)
            {
                ct.ThrowIfCancellationRequested();
                var source = Constant(matrix);
                var panel = GC.AllocateUninitializedArray<float>(source.Length);
                int k = matrix.Shape[0], n = matrix.Shape[1];
                // Each K x 16 panel is consumed in linear order by one tile.
                for (int c = 0; c < n; c += 16)
                {
                    ct.ThrowIfCancellationRequested();
                    for (int j = 0; j < k; j++)
                        source.Slice(j * n + c, 16).CopyTo(panel.AsSpan(c * k + j * 16));
                }
                weights.Panels.Add(key, panel);
            }
            return weights;
        }
        catch { reservation.Dispose(); throw; }
    }

    internal void BindTokenWeights(TokenWeights weights)
    {
        if (_tokenBias == null) return;
        for (int i = 0; i < code.Length; i++)
        {
            if (_tokenBias[i] == null) continue;
            var matrix = code[i].Inputs[1];
            if (weights.Panels.TryGetValue((constants[matrix.Slot], matrix.Shape[1]), out var panel))
            {
                _tokenPanels ??= new float[]?[code.Length];
                _tokenPanels[i] = panel;
            }
        }
    }
}
