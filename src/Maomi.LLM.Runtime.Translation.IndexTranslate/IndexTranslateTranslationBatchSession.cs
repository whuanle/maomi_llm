using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.State;
using static Maomi.LLM.Runtime.Models.Translation.IndexTranslate.IndexTranslateProfile;

namespace Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

public static partial class IndexTranslateRuntime
{
    /// <summary>Creates an explicit two- or three-request batch. No other session is coalesced. Allow 105 MiB of operation state for three inputs.</summary>
    public static IndexTranslateTranslationBatchSession CreateIndexTranslateTranslationBatchSession(this InferenceRuntime runtime,
        LoadedModel model, IndexTranslateTranslationSessionOptions? options = null)
        => new(runtime, model, new IndexTranslateTranslationProgram(model, options));
}

/// <summary>One atomic task per batch. Results follow input order. Cancellation rolls back the entire batch.</summary>
public sealed class IndexTranslateTranslationBatchSession : IAsyncDisposable
{
    private readonly BatchSession<IndexTranslateTranslationRequest, IndexTranslateTranslationResult> _session;

    internal IndexTranslateTranslationBatchSession(InferenceRuntime runtime, LoadedModel model, IndexTranslateTranslationProgram program)
        => _session = new(runtime, model, IndexTranslateRuntime.Adapter,
            new(6, 2, 256, 3 * program.CacheCapacity, KvCacheElementType.Float32),
            program.RetainedKvBlocks, program, requests => new IndexTranslateTranslationProgram.BatchOperation(program, requests),
            extraStatePerRow: 20L << 20);

    public InferenceSessionSnapshot Snapshot => _session.Snapshot;

    /// <summary>Snapshots two or three inputs. Streaming deltas are comma-separated token IDs in input order.
    /// A value of -1 means this input emitted nothing during this step. ExpectedRevision is checked before reset.</summary>
    public InferenceTask<IReadOnlyList<IndexTranslateTranslationResult>> Submit(ReadOnlySpan<IndexTranslateTranslationRequest> requests,
        InferenceSubmissionOptions? options = null, CancellationToken cancellationToken = default)
        => _session.Submit(requests, options, cancellationToken);

    public ValueTask DisposeAsync() => _session.DisposeAsync();
}

public sealed partial class IndexTranslateTranslationProgram
{
    internal sealed class BatchOperation(IndexTranslateTranslationProgram program, IndexTranslateTranslationRequest[] requests)
        : Bf16BatchOperation<IndexTranslateTranslationRequest, IndexTranslateTranslationResult, IndexTranslateConstants>(
            requests, program.WorkspaceBytes, VocabularySize, program._maxTokens, program._modelId, program._profile)
    {
        private readonly ParallelAttention? _attention = program.CreateAttention();
        private readonly Bf16ParallelProjection? _parallel = program.CreateProjection();
        private readonly QuantizedMatrices? _quant = program.CreateQuantProjection();
        private readonly IndexTranslateParallelHeads? _heads = program._projectionThreads > 1
            ? new(program._scheduler, program._projectionThreads, program._kernels) : null;
        private readonly IndexTranslateLinearState[] _states = new IndexTranslateLinearState[requests.Length];

        public override void Dispose()
        {
            foreach (var state in _states) state?.Dispose();
        }

        protected override BatchRow Prefill(InferenceContext context, IndexTranslateConstants constants, Span<byte> arena,
            int index, IndexTranslateTranslationRequest request, CancellationToken ct)
        {
            var encoded = constants.Tokenizer.Prepare(request.Source, request.SourceLanguage, request.TargetLanguage, program._maxTokens, ct);
            var row = new BatchRow(index, context.Cache.ValidTokenCount, encoded.SourceIds.Length, encoded.PromptIds);
            _states[index] = new(program._stateRetention > 0 ? constants.StatePool : null, program._stateRetention);
            var model = new IndexTranslateModel(context, program._kernels, program._weights, constants, new(arena),
                _states[index], null, ct, _parallel, _heads, _attention, _quant);
            model.Forward(encoded.PromptIds, 0, cacheStart: row.Start);
            return row;
        }

        protected override void Decode(InferenceContext context, IndexTranslateConstants constants, Span<byte> arena,
            ReadOnlySpan<BatchRow> active, ReadOnlySpan<int> ids, CancellationToken ct)
        {
            var model = new IndexTranslateModel(context, program._kernels, program._weights, constants, new(arena),
                _states[active[0].Index], null, ct, _parallel, _heads, _attention, _quant);
            model.Forward(ids, 0, cacheStart: context.Cache.ValidTokenCount, batch: active, states: _states);
        }

        protected override Span<float> Logits(Span<byte> arena, int count) => new IndexTranslateBuffers(arena).BatchLogits(count);

        protected override int SelectToken(BatchRow row, Span<float> logits, bool limit, CancellationToken ct)
        {
            int token = Select(logits, ct);
            return limit ? 248044 : token;
        }

        protected override bool IsEnd(int token) => token is 248044 or 248046;

        protected override IndexTranslateTranslationResult Finish(BatchRow row, IndexTranslateConstants constants, bool limit, CancellationToken ct)
        {
            var text = constants.Tokenizer.Cleanup(constants.Tokenizer.Decode(CollectionsMarshal.AsSpan(row.History)[row.InputCount..], true, ct), ct);
            return new(text, row.History, row.SourceCount, row.InputCount, limit, row.History.Count - 1);
        }
    }
}
