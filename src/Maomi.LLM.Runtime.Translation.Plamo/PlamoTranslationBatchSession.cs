using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.State;
using static Maomi.LLM.Runtime.Models.Translation.Plamo.PlamoProfile;

namespace Maomi.LLM.Runtime.Models.Translation.Plamo;

public static partial class PlamoTranslationRuntime
{
    /// <summary>Creates an explicit two- or three-request batch. No other session is coalesced.</summary>
    public static PlamoTranslationBatchSession CreatePlamoTranslationBatchSession(this InferenceRuntime runtime,
        LoadedModel model, PlamoTranslationSessionOptions? options = null)
        => new(runtime, model, new PlamoTranslationProgram(model, options));
}

/// <summary>One atomic task per batch. Results follow input order. Cancellation rolls back the entire batch.</summary>
public sealed class PlamoTranslationBatchSession : IAsyncDisposable
{
    private readonly BatchSession<PlamoTranslationRequest, PlamoTranslationResult> _session;

    internal PlamoTranslationBatchSession(InferenceRuntime runtime, LoadedModel model, PlamoTranslationProgram program)
        => _session = new(runtime, model, PlamoTranslationRuntime.Adapter,
            new(Layers, KvHeads, HeadWidth, 3 * program.CacheCapacity, KvCacheElementType.Float32),
            program.RetainedKvBlocks, program, requests => new PlamoTranslationProgram.BatchOperation(program, requests));

    public InferenceSessionSnapshot Snapshot => _session.Snapshot;

    /// <summary>Snapshots two or three inputs. Streaming deltas are comma-separated token IDs in input order.
    /// A value of -1 means this input emitted nothing during this step. ExpectedRevision is checked before reset.</summary>
    public InferenceTask<IReadOnlyList<PlamoTranslationResult>> Submit(ReadOnlySpan<PlamoTranslationRequest> requests,
        InferenceSubmissionOptions? options = null, CancellationToken cancellationToken = default)
        => _session.Submit(requests, options, cancellationToken);

    public ValueTask DisposeAsync() => _session.DisposeAsync();
}

public sealed partial class PlamoTranslationProgram
{
    internal sealed class BatchOperation(PlamoTranslationProgram program, PlamoTranslationRequest[] requests)
        : Bf16BatchOperation<PlamoTranslationRequest, PlamoTranslationResult, PlamoConstants>(
            requests, program.WorkspaceBytes, VocabularySize, program._maxTokens, program._modelId, program._profile)
    {
        private readonly ParallelAttention? _attention = program.CreateAttention();
        private readonly Bf16ParallelProjection? _parallel = program.CreateProjection();
        private readonly QuantizedMatrices? _quant = program.CreateQuantProjection();

        protected override BatchRow Prefill(InferenceContext context, PlamoConstants constants, Span<byte> arena,
            int index, PlamoTranslationRequest request, CancellationToken ct)
        {
            var encoded = constants.Tokenizer.Prepare(request.Source, request.SourceLanguage, request.TargetLanguage, program._maxTokens, ct);
            var row = new BatchRow(index, context.Cache.ValidTokenCount, encoded.SourceIds.Length, encoded.InputIds);
            var model = new PlamoModel(context, program._kernels, program._weights, constants, new(arena),
                null, ct, _parallel, _attention, _quant);
            model.Forward(encoded.InputIds, 0, cacheStart: row.Start);
            return row;
        }

        protected override void Decode(InferenceContext context, PlamoConstants constants, Span<byte> arena,
            ReadOnlySpan<BatchRow> active, ReadOnlySpan<int> ids, CancellationToken ct)
        {
            var model = new PlamoModel(context, program._kernels, program._weights, constants, new(arena),
                null, ct, _parallel, _attention, _quant);
            model.Forward(ids, 0, cacheStart: context.Cache.ValidTokenCount, batch: active);
        }

        protected override Span<float> Logits(Span<byte> arena, int count) => new PlamoBuffers(arena).BatchLogits(count);

        protected override int SelectToken(BatchRow row, Span<float> logits, bool limit, CancellationToken ct)
        {
            int token = Select(logits, ct);
            return limit ? EndId : token;
        }

        protected override bool IsEnd(int token) => token is EndId or 16;

        protected override PlamoTranslationResult Finish(BatchRow row, PlamoConstants constants, bool limit, CancellationToken ct)
        {
            var text = constants.Tokenizer.Decode(row.History.Skip(row.InputCount));
            return new(text, row.History, row.SourceCount, row.InputCount, limit, row.History.Count - 1);
        }
    }
}
