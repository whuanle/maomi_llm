using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Memory;

namespace Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

internal sealed class JevEmbedConstants : LoadedModelConstants
{
    internal QwenTokenizer Tokenizer { get; }
    internal float[]? Cos { get; }
    internal float[]? Sin { get; }
    internal JevEmbedBuffers Buffers { get; }
    internal JevInt8File? Mapped { get; }
    internal byte[]?[]? Packed { get; }
    private readonly object[]? _packingLocks;
    private bool _ready;

    internal JevEmbedConstants(JevEmbedProfile profile, ModelLoadContext context, CancellationToken ct)
    {
        byte[] bytes;
        if (profile.IsOriginal)
        {
            bytes = context.ReadCompanion(profile.Spec.TokenizerFile, ct);
            int half = profile.Spec.HeadWidth / 2;
            Span<float> frequencies = stackalloc float[half];
            for (int i = 0; i < half; i++) frequencies[i] = 1f / MathF.Pow(1_000_000f, (float)i / half);
            (Cos, Sin) = RotaryTables.Create(JevEmbedSpec.MaxTokens, frequencies, ct);
        }
        else
        {
            bytes = new byte[profile.Spec.TokenizerBytes];
            context.WithTensorBytes(profile.Spec.TokenizerSlot, 0, bytes.Length, static (span, destination) => span.CopyTo(destination), bytes);
        }
        if (profile.Int8 && profile.Adapter.PackedPath is null)
        {
            var spec = profile.Spec;
            Packed = new byte[profile.Tensors.Count][];
            _packingLocks = new object[spec.Int8MatrixCount];
            for (int i = 0; i < _packingLocks.Length; i++) _packingLocks[i] = new();
        }
        Tokenizer = new(bytes, ct);
        try
        {
            Buffers = profile.Buffers;
            ct.ThrowIfCancellationRequested();
            if (profile.Adapter.PackedPath is { } path)
            {
                try { Mapped = new(profile.Spec, path, ct); }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
                {
                    throw new EngineException(EngineError.IoError, "Cannot open or map JevEmbed INT8 weights.", path, innerException: ex);
                }
            }
        }
        catch { Tokenizer.Dispose(); throw; }
    }

    // Called inside the requesting session's CPU permit and constants borrow.
    // Concurrent first documents skip busy matrices, then join any still missing.
    internal void EnsurePacked(ModelLease<JevEmbedProfile, JevEmbedConstants> lease, CancellationToken ct)
    {
        if (Volatile.Read(ref _ready)) return;
        var spec = lease.Profile.Spec;
        var locks = _packingLocks!;
        var panels = Packed!;
        int passes = 1;
        for (int pass = 0; pass < passes; pass++)
        for (int i = 0; i < locks.Length; i++)
        {
            ct.ThrowIfCancellationRequested();
            int slot = spec.Int8Slot(i);
            if (Volatile.Read(ref panels[slot]) is not null) continue;
            object gate = locks[i];
            if (!Monitor.TryEnter(gate))
            {
                if (pass == 0) { passes = 2; continue; }
                while (!Monitor.TryEnter(gate, 5)) ct.ThrowIfCancellationRequested();
            }
            try
            {
                if (panels[slot] is not null) continue;
                ct.ThrowIfCancellationRequested();
                var packed = GC.AllocateUninitializedArray<byte>(spec.Int8MatrixBytes);
                JevInt8File.PackMatrix(lease, i, packed, ct);
                // Cancellation or failure leaves the unfinished slot available for retry.
                Volatile.Write(ref panels[slot], packed);
            }
            finally { Monitor.Exit(gate); }
        }
        Volatile.Write(ref _ready, true);
    }

    public override void Dispose()
    {
        // A disposed model or lease can still hold this constants object.
        if (Packed is { } panels) Array.Clear(panels);
        try { Mapped?.Dispose(); }
        finally { Tokenizer.Dispose(); }
    }
}
