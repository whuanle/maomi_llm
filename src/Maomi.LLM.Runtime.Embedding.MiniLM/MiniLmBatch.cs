using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Embedding.MiniLM;

/// <summary>A snapshot of 2..8 independent texts, in output order.</summary>
public sealed class MiniLmBatch
{
    internal const int Limit = 8;
    private readonly string[] _texts;
    internal long Bytes { get; }
    internal ReadOnlySpan<string> Texts => _texts;

    public MiniLmBatch(ReadOnlySpan<string> texts)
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

internal sealed class MiniLmBatchProgram : InferenceProgram<MiniLmBatch, IReadOnlyList<EmbeddingResult>>
{
    private readonly ModelInstanceId _model;
    private readonly CpuKernelDispatch _cpu;
    private readonly CpuScheduler? _scheduler;
    private readonly bool _rejectTruncation;

    internal MiniLmBatchProgram(LoadedModel model, EmbeddingSessionOptions? options)
    {
        ArgumentNullException.ThrowIfNull(model);
        if (model.Descriptor.ValidatedProfile is not BertProfile)
            throw new EngineException(EngineError.UnsupportedProfile, "Expected MiniLM.", "maomi.profile");
        _model = model.InstanceId;
        _cpu = model.Kernels;
        if (_cpu.Mode == CpuKernelMode.Avx2 && model.CpuScheduler.MaxConcurrency > 1) _scheduler = model.CpuScheduler;
        _rejectTruncation = options?.RejectTruncation ?? false;
    }

    public override int WorkspaceBytes => BertBuffers.CapacityBytes;
    public override long OperationStateBytes => 16 * 1024 * 1024;
    public override long GetInputBytes(MiniLmBatch input) => input.Bytes;
    public override InferenceOperation<IReadOnlyList<EmbeddingResult>> CreateOperation(MiniLmBatch input) =>
        new Operation(this, input);

    internal sealed class Operation(MiniLmBatchProgram program, MiniLmBatch input)
        : InferenceOperation<IReadOnlyList<EmbeddingResult>>
    {
        private readonly EmbeddingResult[] _results = new EmbeddingResult[input.Texts.Length];
        private readonly MiniLmParallelProjection? _parallel = program._scheduler is null
            ? null : new(program._scheduler, program._cpu);

        public override InferenceStep<IReadOnlyList<EmbeddingResult>> ExecuteStep(InferenceContext context, CancellationToken ct)
        {
            ct.ThrowIfCancellationRequested();
            if (context.ModelInstanceId != program._model || context.Profile is not BertProfile || context.HasCache)
                throw new EngineException(EngineError.UnsupportedProfile, "Invalid MiniLM batch context.", "inference");
            context.WithConstants(static (BertConstants constants, State s) =>
            {
                s.Constants = constants;
                s.Context.WithWorkspace(0, BertBuffers.CapacityBytes, static (bytes, run) =>
                    run.Job.Compute(run.Context, run.Constants!, bytes, run.Token), s);
            }, new State(context, this, ct));
            ct.ThrowIfCancellationRequested();
            return InferenceStep<IReadOnlyList<EmbeddingResult>>.Complete(Array.AsReadOnly(_results));
        }

        private void Compute(InferenceContext context, BertConstants constants, Span<byte> bytes, CancellationToken ct)
        {
            // A sentence is never split. Tokenize once, then flush complete groups
            // into the existing 256-token workspace without padding.
            Span<int> ids = stackalloc int[BertProfile.MaxTokens];
            Span<int> next = stackalloc int[BertProfile.MaxTokens];
            Span<int> lengths = stackalloc int[MiniLmBatch.Limit];
            Span<bool> truncated = stackalloc bool[MiniLmBatch.Limit];
            int first = 0, used = 0;
            var math = new BertModel(context, program._cpu, constants.Packed, _parallel);
            for (int i = 0; i < input.Texts.Length; i++)
            {
                int n = constants.Tokenizer.Encode(input.Texts[i], next, program._rejectTruncation, out truncated[i], ct);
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
            internal BertConstants? Constants;
        }
    }
}
