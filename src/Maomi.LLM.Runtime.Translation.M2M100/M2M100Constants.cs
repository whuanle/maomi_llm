using System.Runtime.ExceptionServices;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Extensibility;

namespace Maomi.LLM.Runtime.Models.Translation.M2M100;

internal sealed class M2M100Constants : LoadedModelConstants
{
    private float[]? _positions;
    internal ushort[]?[]? Packed { get; private set; }
    internal DecoderBatch? Decoder { get; private set; }
    internal VocabularyBatch? Vocabulary { get; private set; }
    private M2M100Tokenizer? _tokenizer;

    internal M2M100Tokenizer Tokenizer => _tokenizer ?? throw new ObjectDisposedException(nameof(M2M100Constants));
    internal ReadOnlySpan<float> PositionEmbeddings => _positions ?? throw new ObjectDisposedException(nameof(M2M100Constants));

    internal M2M100Constants(M2M100Profile profile, ModelLoadContext context, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        var positions = new float[M2M100Profile.PositionRows * M2M100Profile.HiddenSize];
        if (profile.IsOriginal)
        {
            var pieces = context.ReadCompanion(M2M100Profile.SentencePieceFile, ct);
            var words = context.ReadCompanion(M2M100Profile.VocabularyFile, ct);
            void PrepareTokenizer()
            {
                FillPositions(positions, ct);
                _tokenizer = new(profile, pieces, words, NativeResources.Read("specials"), ct);
            }

            var scheduler = context.CpuScheduler;
            TokenizerPreparation? helper = null;
            if (profile.FilterVocabulary && scheduler is { MaxConcurrency: > 1, IsExecutingOnCurrentThread: false })
            {
                helper = new(scheduler, PrepareTokenizer);
                ThreadPool.UnsafeQueueUserWorkItem(helper, preferLocal: false);
            }
            try { PackWeights(profile, context, ct); }
            finally { helper?.Join(); }
            helper?.ThrowIfFailed();
            if (_tokenizer is null) PrepareTokenizer();
            _positions = positions;
            return;
        }

        PackWeights(profile, context, ct);
        int slot = M2M100Profile.PositionSlot;
        context.WithTensorBytes(slot, 0, positions.Length * sizeof(float), static (data, state) =>
        {
            VerifyMappedBytes(data, state.Profile, M2M100Profile.PositionSlot);
            MemoryMarshal.Cast<byte, float>(data).CopyTo(state.Positions);
        }, (Profile: profile, Positions: positions));

        byte[] sentencePiece = ReadAuxiliary(profile, context, M2M100Profile.SentencePieceSlot, ct);
        byte[] vocabulary = ReadAuxiliary(profile, context, M2M100Profile.VocabularySlot, ct);
        byte[] specials = ReadAuxiliary(profile, context, M2M100Profile.SpecialsSlot, ct);
        _tokenizer = new(profile, sentencePiece, vocabulary, specials, ct);
        _positions = positions;
    }

    // Only the loader accesses mapped tensors. The helper uses verified, owned
    // bytes and runs at most once, entirely inside the model reservation.
    internal sealed class TokenizerPreparation(CpuScheduler scheduler, Action prepare) : IThreadPoolWorkItem
    {
        private Action? _pending = prepare;
        private ExceptionDispatchInfo? _failure;

        public void Execute()
        {
            lock (this)
            {
                if (_pending is null) return;
                try
                {
                    scheduler.TryExecuteSpare(() =>
                    {
                        // Keep a permit available to the thread packing weights.
                        if (scheduler.ActiveCompute < scheduler.MaxConcurrency) _pending();
                    });
                }
                catch (Exception error) { _failure = ExceptionDispatchInfo.Capture(error); }
                finally { _pending = null; }
            }
        }

        internal void Join()
        {
            // Revoke unstarted work immediately, even under ThreadPool starvation.
            // An admitted helper must finish before the loader can roll back.
            ExceptionDispatchInfo? interruption = null;
            while (true)
            {
                try
                {
                    lock (this) _pending = null;
                    break;
                }
                catch (ThreadInterruptedException error)
                {
                    interruption ??= ExceptionDispatchInfo.Capture(error);
                }
            }
            _failure ??= interruption;
        }

        internal void ThrowIfFailed() => _failure?.Throw();
    }

    private void PackWeights(M2M100Profile profile, ModelLoadContext context, CancellationToken ct)
    {
        if (profile.PackDecoder) Packed = M2M100PackedProjection.Pack(profile, context, ct);
        if (profile.BatchVocabulary)
        {
            int shared = profile.Slot("model.shared.weight");
            var batch = new VocabularyBatch(M2M100Profile.HiddenSize, M2M100Profile.VocabularySize, M2M100Profile.VocabularySize);
            bool ready = profile.FilterVocabulary
                ? batch.PrepareFilter(context, shared, null, center: profile.DecoderLayers == 3, ct,
                    profile.IsOriginal ? context.CpuScheduler : null)
                : Packed![shared] is not null;
            if (ready)
            {
                Decoder = new();
                Vocabulary = batch;
            }
        }
    }

    private static void FillPositions(float[] positions, CancellationToken ct)
    {
        // Sinusoidal embedding: padding row is zero, first real token starts at row two.
        const int half = M2M100Profile.HiddenSize / 2;
        float step = (float)(Math.Log(10000.0) / (half - 1));
        for (int i = 0; i < half; i++)
        {
            ct.ThrowIfCancellationRequested();
            float frequency = MathF.Exp(-i * step);
            for (int row = 0; row < M2M100Profile.PositionRows; row++)
            {
                if (row == M2M100Profile.PaddingId) continue;
                int index = row * M2M100Profile.HiddenSize + i;
                (positions[index], positions[index + half]) = MathF.SinCos(row * frequency);
            }
        }
    }

    private static byte[] ReadAuxiliary(M2M100Profile profile, ModelLoadContext context, int slot, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        var result = new byte[checked((int)profile.Tensors[slot].ByteLength!.Value)];
        context.WithTensorBytes(slot, 0, result.Length, static (data, state) =>
        {
            VerifyMappedBytes(data, state.Profile, state.Slot);
            data.CopyTo(state.Result);
        }, (Profile: profile, Slot: slot, Result: result));
        return result;
    }

    private static void VerifyMappedBytes(ReadOnlySpan<byte> data, M2M100Profile profile, int slot)
    {
        if (Convert.ToHexStringLower(SHA256.HashData(data)) != profile.AuxiliaryDigest(slot))
            throw M2M100Profile.SchemaError(profile.Tensors[slot].Name, "Mapped M2M100 auxiliary SHA-256 does not match the export profile.");
    }

    public override void Dispose()
    {
        _tokenizer = null;
        _positions = null;
        Decoder = null;
        Vocabulary = null;
        Packed = null;
    }
}
