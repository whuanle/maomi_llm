using System.Buffers.Binary;
using Maomi.LLM.Runtime.Extensibility;

#if JEVOS_V5
namespace Maomi.LLM.Runtime.Models.Jev.JevOS.V5;
#else
namespace Maomi.LLM.Runtime.Models.Jev.JevOS;
#endif

internal sealed class JevOsConstants(JevOsTokenizer tokenizer, float[] norms, float[] cos, float[] sin) : LoadedModelConstants
{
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
    public override void Dispose() { _tokenizer = null; Norms = []; Cos = []; Sin = []; }
}
