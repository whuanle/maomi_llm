using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Extensibility;

namespace Maomi.LLM.Runtime.Models.Translation.Hunyuan;

internal sealed class HunyuanConstants : LoadedModelConstants
{
    internal TemplateCache Templates { get; } = new(32, 512);
    private HunyuanTokenizer? _tokenizer;
    private float[]? _cos, _sin, _invFrequency;
    internal HunyuanTokenizer Tokenizer => _tokenizer ?? throw new ObjectDisposedException(nameof(HunyuanConstants));
    internal ReadOnlySpan<float> Cos => _cos ?? throw new ObjectDisposedException(nameof(HunyuanConstants));
    internal ReadOnlySpan<float> Sin => _sin ?? throw new ObjectDisposedException(nameof(HunyuanConstants));
    internal ReadOnlySpan<float> InvFrequency => _invFrequency ?? throw new ObjectDisposedException(nameof(HunyuanConstants));

    internal HunyuanConstants(HunyuanProfile profile, ModelLoadContext context, CancellationToken ct)
    {
        if (profile.IsOriginal)
        {
            _invFrequency = RotaryFrequencies.Default.ToArray();
            (_cos, _sin) = RotaryTables.Create(HunyuanProfile.PositionRows, _invFrequency, ct);
            _tokenizer = new(context.ReadCompanion(HunyuanProfile.TokenizerFile, ct),
                NativeResources.Read("categories"), NativeResources.Read("prompt"), ct);
            return;
        }
        byte[] prompt = ReadAuxiliary(profile, context, 0, ct);
        _cos = ReadFloats(profile, context, 1, ct);
        _invFrequency = ReadFloats(profile, context, 2, ct);
        _sin = ReadFloats(profile, context, 3, ct);
        byte[] backend = ReadAuxiliary(profile, context, 4, ct);
        byte[] categories = ReadAuxiliary(profile, context, 5, ct);
        _tokenizer = new(backend, categories, prompt, ct);
        ct.ThrowIfCancellationRequested();
    }

    private static float[] ReadFloats(HunyuanProfile profile, ModelLoadContext context, int auxiliary, CancellationToken ct)
    {
        byte[] bytes = ReadAuxiliary(profile, context, auxiliary, ct);
        return MemoryMarshal.Cast<byte, float>(bytes).ToArray();
    }

    private static byte[] ReadAuxiliary(HunyuanProfile profile, ModelLoadContext context, int auxiliary, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        var spec = HunyuanProfile.Auxiliary[auxiliary];
        int slot = profile.Slot(spec.Name);
        var result = new byte[checked((int)profile.Tensors[slot].ByteLength!.Value)];
        context.WithTensorBytes(slot, 0, result.Length, static (data, state) =>
        {
            VerifyMappedAuxiliary(data, state.Auxiliary, state.Token);
            data.CopyTo(state.Output);
            state.Token.ThrowIfCancellationRequested();
        }, (Output: result, Auxiliary: auxiliary, Token: ct));
        return result;
    }

    internal static void VerifyMappedAuxiliary(ReadOnlySpan<byte> data, int auxiliary, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        var spec = HunyuanProfile.Auxiliary[auxiliary];
        if (HunyuanProfile.Digest(data) != spec.Digest)
            throw HunyuanProfile.SchemaError(spec.Name, "Mapped auxiliary SHA-256 mismatch after admission.");
        ct.ThrowIfCancellationRequested();
    }
    public override void Dispose()
    {
        Templates.Clear();
        _tokenizer = null;
        _cos = _sin = _invFrequency = null;
    }
}
