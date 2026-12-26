using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Embedding.Bert;

/// <summary>A snapshot of 2..8 independent texts, in output order.</summary>
public sealed class BertBatch
{
    internal const int Limit = 8;
    private readonly string[] _texts;
    internal long Bytes { get; }
    internal ReadOnlySpan<string> Texts => _texts;

    public BertBatch(ReadOnlySpan<string> texts)
    {
        if (texts.Length is < 2 or > Limit) throw new ArgumentOutOfRangeException(nameof(texts));
        _texts = texts.ToArray();
        long bytes = 64 + 8L * texts.Length;
        foreach (string text in _texts)
        {
            ArgumentNullException.ThrowIfNull(text);
            bytes += 24L + 2L * text.Length;
        }
        Bytes = bytes;
    }
}

internal sealed class BertBatchProgram : InferenceProgram<BertBatch, IReadOnlyList<EmbeddingResult>>
{
    private readonly BertEmbeddingProgram _encoder;
    internal BertBatchProgram(BertEmbeddingProgram encoder) => _encoder = encoder;
    public override int WorkspaceBytes => _encoder.WorkspaceBytes;
    public override long OperationStateBytes => _encoder.OperationStateBytes;
    public override long GetInputBytes(BertBatch input) => input.Bytes;
    public override InferenceOperation<IReadOnlyList<EmbeddingResult>> CreateOperation(BertBatch input) =>
        new Operation(this, input);

    internal sealed class Operation(BertBatchProgram program, BertBatch input)
        : InferenceOperation<IReadOnlyList<EmbeddingResult>>
    {
        private int WorkspaceBytes => program.WorkspaceBytes;
        private readonly EmbeddingResult[] _results = new EmbeddingResult[input.Texts.Length];

        public override InferenceStep<IReadOnlyList<EmbeddingResult>> ExecuteStep(InferenceContext context, CancellationToken ct)
        {
            ct.ThrowIfCancellationRequested();
            if (context.ModelInstanceId != program._encoder.ModelId || context.Profile is not BertEmbeddingProfile || context.HasCache)
                throw new EngineException(EngineError.UnsupportedProfile, "Invalid BERT batch context.", "inference");
            context.WithConstants(static (BertEmbeddingConstants constants, State s) =>
            {
                s.Constants = constants;
                s.Context.WithWorkspace(0, s.Job.WorkspaceBytes, static (bytes, run) =>
                    run.Job.Compute(run.Context, run.Constants!, bytes, run.Token), s);
            }, new State(context, this, ct));
            ct.ThrowIfCancellationRequested();
            return InferenceStep<IReadOnlyList<EmbeddingResult>>.Complete(Array.AsReadOnly(_results));
        }

        private void Compute(InferenceContext context, BertEmbeddingConstants constants, Span<byte> bytes, CancellationToken ct)
        {
            // A sentence is never split. Tokenize once, then flush complete groups
            // into the existing 512-token workspace without padding.
            Span<int> ids = stackalloc int[BertEmbeddingDefinition.MaxTokens];
            Span<int> next = stackalloc int[BertEmbeddingDefinition.MaxTokens];
            Span<int> lengths = stackalloc int[BertBatch.Limit];
            Span<bool> truncated = stackalloc bool[BertBatch.Limit];
            int first = 0, used = 0;
            var encoder = program._encoder;
            var math = new BertModel(context, encoder.Kernels, constants.Packed, encoder.Parallel(ids.Length));
            for (int i = 0; i < input.Texts.Length; i++)
            {
                int n = constants.Tokenizer.Encode(encoder.Render(input.Texts[i], ct), next,
                    encoder.RejectTruncation, out truncated[i], ct);
                if (used + n > ids.Length)
                {
                    math.Forward(bytes, ids[..used], null, constants.Plan, ct, lengths[first..i],
                        truncated[first..i], _results.AsSpan(first, i - first));
                    first = i;
                    used = 0;
                }
                next[..n].CopyTo(ids[used..]);
                lengths[i] = n;
                used += n;
            }
            math.Forward(bytes, ids[..used], null, constants.Plan, ct, lengths[first.._results.Length],
                truncated[first.._results.Length], _results.AsSpan(first));
        }

        internal ref struct State(InferenceContext context, Operation job, CancellationToken token)
        {
            internal readonly InferenceContext Context = context;
            internal readonly Operation Job = job;
            internal readonly CancellationToken Token = token;
            internal BertEmbeddingConstants? Constants;
        }
    }
}
