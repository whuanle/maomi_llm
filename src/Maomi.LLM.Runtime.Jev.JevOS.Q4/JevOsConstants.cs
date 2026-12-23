using System.Buffers.Binary;
using Maomi.LLM.Runtime.Extensibility;

namespace Maomi.LLM.Runtime.Models.Jev.JevOS.Q4;

internal sealed class JevOsConstants(JevOsTokenizer tokenizer, float[] norms, float[] cos, float[] sin) : LoadedModelConstants
{
    // These four rows belong to the fixed prompt grammar. With a causal mask
    // their normalized inputs at every layer depend only on the model and
    // the activation precision. Keep both inputs separate for mixed sessions.
    private readonly int[] _headerIds = tokenizer.Encode(JevOsSession.EvidenceHeader, false, JevOsRuntime.MaximumPromptTokens);
    private float[]? _headerInputs, _int8HeaderInputs;

    internal int MatchHeader(ReadOnlySpan<int> ids) =>
        _headerIds.Length == HeaderRows && ids.Length > HeaderRows && ids.StartsWith(_headerIds) ? HeaderRows : 0;
    internal const int HeaderRows = 4;
    internal const int HeaderFloats = HeaderRows * JevOsProfile.Hidden * JevOsProfile.Layers;
    internal float[]? GetHeader(bool int8) =>
        int8 ? Volatile.Read(ref _int8HeaderInputs) : Volatile.Read(ref _headerInputs);

    internal void PublishHeader(bool int8, float[] inputs)
    {
        if (int8) Interlocked.CompareExchange(ref _int8HeaderInputs, inputs, null);
        else Interlocked.CompareExchange(ref _headerInputs, inputs, null);
    }

    private JevOsTokenizer? _tokenizer = tokenizer;
    internal JevOsTokenizer Tokenizer => _tokenizer ?? throw new EngineException(EngineError.Disposed, "JevOS constants are disposed.", "constants");
    internal float[] Norms { get; private set; } = norms;
    internal float[] Cos { get; private set; } = cos;
    internal float[] Sin { get; private set; } = sin;
    internal static JevOsConstants Build(JevOsProfile profile, ModelLoadContext context, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        var tokenizer = new JevOsTokenizer(profile.Tokens, profile.Merges, profile.Types);
        ct.ThrowIfCancellationRequested();
        // Only 35 small RMS vectors are retained; all dense matrices stay mapped and encoded.
        float[] norms = new float[(1 + 2 * JevOsProfile.Layers) * JevOsProfile.Hidden];
        for (int i = 0; i < 1 + 2 * JevOsProfile.Layers; i++)
        {
            ct.ThrowIfCancellationRequested(); int slot = i == 0 ? 1 : 3 + (i - 1) / 2 * 9 + ((i - 1) % 2 == 0 ? 0 : 5);
            context.WithTensorBytes(slot, 0, JevOsProfile.Hidden * 4, static (bytes, destination) =>
            {
                for (int j = 0; j < destination.Length; j++)
                {
                    float value = BinaryPrimitives.ReadSingleLittleEndian(bytes.Slice(j * 4, 4));
                    if (!float.IsFinite(value)) throw new EngineException(EngineError.InvalidModelSchema, "Nonfinite RMS weight.", "norm");
                    destination[j] = value;
                }
            }, norms.AsSpan(i * JevOsProfile.Hidden, JevOsProfile.Hidden));
        }
        float[] cos = new float[JevOsRuntime.MaximumPromptTokens * 64], sin = new float[cos.Length];
        for (int p = 0; p < JevOsRuntime.MaximumPromptTokens; p++) for (int d = 0; d < 64; d++)
        { ct.ThrowIfCancellationRequested(); double angle = p / Math.Pow(JevOsProfile.RopeBase, d / 64d); cos[p * 64 + d] = (float)Math.Cos(angle); sin[p * 64 + d] = (float)Math.Sin(angle); }
        return new(tokenizer, norms, cos, sin);
    }
    public override void Dispose() { _tokenizer = null; _headerInputs = _int8HeaderInputs = null; Norms = []; Cos = []; Sin = []; }
}
