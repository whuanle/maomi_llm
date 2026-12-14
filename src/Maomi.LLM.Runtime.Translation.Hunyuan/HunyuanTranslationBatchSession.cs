using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.State;
using static Maomi.LLM.Runtime.Models.Translation.Hunyuan.HunyuanProfile;

namespace Maomi.LLM.Runtime.Models.Translation.Hunyuan;

public static partial class HunyuanTranslationRuntime
{
    /// <summary>Creates an explicit two- or three-request batch. No other session is coalesced.</summary>
    public static HunyuanTranslationBatchSession CreateHunyuanTranslationBatchSession(this InferenceRuntime runtime,
        LoadedModel model, HunyuanTranslationSessionOptions? options = null)
        => new(runtime, model, new HunyuanTranslationProgram(model, options));
}

/// <summary>One atomic task per batch. Results follow input order. Cancellation rolls back the entire batch.</summary>
public sealed class HunyuanTranslationBatchSession : IAsyncDisposable
{
    private readonly BatchSession<HunyuanTranslationRequest, HunyuanTranslationResult> _session;

    internal HunyuanTranslationBatchSession(InferenceRuntime runtime, LoadedModel model, HunyuanTranslationProgram program)
        => _session = new(runtime, model, HunyuanTranslationRuntime.Adapter,
            new(Layers, KvHeads, HeadWidth, 3 * program.CacheCapacity, KvCacheElementType.Float32),
            program.RetainedKvBlocks, program, requests => new HunyuanTranslationProgram.BatchOperation(program, requests));

    public InferenceSessionSnapshot Snapshot => _session.Snapshot;

    /// <summary>Snapshots two or three inputs. Streaming deltas are comma-separated token IDs in input order.
    /// A value of -1 means this input emitted nothing during this step. ExpectedRevision is checked before reset.</summary>
    public InferenceTask<IReadOnlyList<HunyuanTranslationResult>> Submit(ReadOnlySpan<HunyuanTranslationRequest> requests,
        InferenceSubmissionOptions? options = null, CancellationToken cancellationToken = default)
        => _session.Submit(requests, options, cancellationToken);

    public ValueTask DisposeAsync() => _session.DisposeAsync();
}

public sealed partial class HunyuanTranslationProgram
{
    internal sealed class BatchOperation(HunyuanTranslationProgram program, HunyuanTranslationRequest[] requests)
        : Bf16BatchOperation<HunyuanTranslationRequest, HunyuanTranslationResult, HunyuanConstants>(
            requests, program.WorkspaceBytes, VocabularySize, program._maxTokens, program._modelId, program._profile)
    {
        private readonly ParallelAttention? _attention = program.CreateAttention();
        private readonly Bf16ParallelProjection? _parallel = program.CreateProjection();
        private readonly QuantizedMatrices? _quant = program.CreateQuantProjection();

        protected override BatchRow Prefill(InferenceContext context, HunyuanConstants constants, Span<byte> arena,
            int index, HunyuanTranslationRequest request, CancellationToken ct)
        {
            var encoded = constants.Tokenizer.EncodeInput(request.Source, request.SourceLanguage, request.TargetLanguage, ct);
            var row = new BatchRow(index, context.Cache.ValidTokenCount, encoded.SourceIds.Length, encoded.PromptIds);
            var model = new HunyuanModel(context, program._kernels, program._weights, constants, new(arena),
                null, ct, _parallel, _attention, _quant);
            model.Forward(encoded.PromptIds, 0, cacheStart: row.Start);
            return row;
        }

        protected override void Decode(InferenceContext context, HunyuanConstants constants, Span<byte> arena,
            ReadOnlySpan<BatchRow> active, ReadOnlySpan<int> ids, CancellationToken ct)
        {
            var model = new HunyuanModel(context, program._kernels, program._weights, constants, new(arena),
                null, ct, _parallel, _attention, _quant);
            model.DecodeBatch(active, ids);
        }

        protected override Span<float> Logits(Span<byte> arena, int count) => new HunyuanBuffers(arena).BatchLogits(count);

        protected override int SelectToken(BatchRow row, Span<float> logits, bool limit, CancellationToken ct)
        {
            int token = Select(logits, CollectionsMarshal.AsSpan(row.History), ct);
            return limit ? EndId : token;
        }

        protected override bool IsEnd(int token) => token is EndId;

        protected override HunyuanTranslationResult Finish(BatchRow row, HunyuanConstants constants, bool limit, CancellationToken ct)
        {
            var text = constants.Tokenizer.Decode(CollectionsMarshal.AsSpan(row.History)[row.InputCount..], ct: ct);
            return new(text, row.History, row.SourceCount, row.InputCount, limit, row.History.Count - 1);
        }
    }
}
