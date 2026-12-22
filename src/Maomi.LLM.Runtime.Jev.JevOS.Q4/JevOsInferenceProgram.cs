using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Jev.JevOS.Q4;

/// <summary>Production Core task program for the fixed JevOS profile. No legacy sessions or persistent KV.</summary>
public sealed class JevOsInferenceProgram : InferenceProgram<JevOsRequest, JevOsOutput>
{
    private readonly CpuKernelDispatch _kernels;
    private readonly CpuScheduler? _scheduler;
    private readonly bool _int8;
    internal JevOsInferenceProgram(CpuKernelDispatch kernels, CpuScheduler scheduler, bool int8 = false) : this(kernels)
    {
        _int8 = int8;
        if (int8 || kernels.Mode == CpuKernelMode.Avx2 && scheduler.MaxConcurrency > 1) _scheduler = scheduler;
    }
    public JevOsInferenceProgram(CpuKernelDispatch kernels) { ArgumentNullException.ThrowIfNull(kernels); _kernels = kernels; }
    public override int WorkspaceBytes => JevOsBuffers.Bytes;
    public override bool ReuseWorkspaceAcrossYields => true;
    public override int GetWorkspaceBytes(JevOsRequest input)
    {
        if (input.Kind == JevOsRequestKind.Tokenize) return 0;
        if (input.Tokens is { } ids) return JevOsBuffers.BytesFor(ids.Length);
        // Byte BPE only merges tokens. Each special token consumes at least
        // one input byte, and forward requests never insert a BOS token.
        int rows = input.Kind == JevOsRequestKind.Batch ? 0 : 1;
        foreach (string prompt in input.Prompts)
        {
            int bytes = System.Text.Encoding.UTF8.GetByteCount(prompt);
            rows = input.Kind == JevOsRequestKind.Batch ? rows + bytes : Math.Max(rows, bytes);
        }
        return JevOsBuffers.BytesFor(Math.Min(rows, JevOsRuntime.MaximumPromptTokens));
    }
    public override long GetOperationStateBytes(JevOsRequest input) => input.Kind == JevOsRequestKind.Tokenize
        ? Math.Min(OperationStateBytes, 2L * 1024 * 1024 + 256L * Math.Max(0,input.InputBytes-4096)) : OperationStateBytes;
    // Tokenizer work and the request-local KV prefix use the same allowance in
    // separate phases. Candidate IDs, probabilities and diagnostics are bounded.
    public override long OperationStateBytes => 16 * 1024 * 1024 + 26 * (512 * 4 + 128);
    public override long GetInputBytes(JevOsRequest input) { ArgumentNullException.ThrowIfNull(input); return input.InputBytes; }
    public override InferenceOperation<JevOsOutput> CreateOperation(JevOsRequest input)
    { ArgumentNullException.ThrowIfNull(input); return new Operation(input, _kernels, _scheduler, _int8); }

    internal sealed class Operation(JevOsRequest request, CpuKernelDispatch kernels, CpuScheduler? scheduler, bool int8) : InferenceOperation<JevOsOutput>
    {
        private readonly JevOsParallelProjection? _parallel = scheduler == null || request.Kind == JevOsRequestKind.Tokenize
            ? null : new(scheduler, kernels, int8);
        private JevOsRequest? _request = request;
        private int[][]? _tokens;
        private double[]? _probabilities;
        private JevOsPrefix? _prefix;
        private JevOsResult[]? _batch;
        private int _next;
        public override InferenceStep<JevOsOutput> ExecuteStep(InferenceContext context, CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (context.Profile is not JevOsProfile || context.HasCache) throw new EngineException(EngineError.UnsupportedProfile, "JevOS requires its fixed profile and no persistent KV.", "inference");
            JevOsRequest input = _request!;
            if (_tokens is null)
            {
                _tokens = input.Tokens is { } ids ? [ids] : new int[input.Prompts.Length][];
                if (input.Tokens is null)
                    context.WithConstants<JevOsConstants, TokenizeState>(static (constants, state) =>
                    {
                        for (int i = 0; i < state.Tokens.Length; i++)
                            state.Tokens[i] = constants.Tokenizer.Encode(state.Input.Prompts[i], state.Input.AddBos, state.Input.MaxTokens, state.Token);
                    }, new(input, _tokens, cancellationToken));
                if (input.Kind == JevOsRequestKind.Tokenize)
                    return InferenceStep<JevOsOutput>.Complete(new(Tokens: Array.AsReadOnly(_tokens[0])));
                if (input.Kind == JevOsRequestKind.Batch) _batch = new JevOsResult[_tokens.Length];
                else _probabilities = new double[_tokens.Length];
                // All prompts are valid before any candidate forward. Give other sessions a turn after preprocessing.
                return InferenceStep<JevOsOutput>.Yield();
            }
            JevOsResult? result = null;
            if (_batch is not null) return ExecuteBatch(context, _tokens, _batch, cancellationToken);
            if (_next == 0) _prefix = JevOsPrefix.Create(_tokens);
            context.WithConstants(static (JevOsConstants constants, ForwardState state) =>
                state.Context.WithWorkspace(0, JevOsBuffers.BytesFor(state.Ids.Length), static (bytes, args) =>
                    args.Result = new JevOsModel(args.Context, args.Kernels, args.Parallel).Forward(args.Constants, bytes, args.Ids, args.Diagnostics, args.Prefix, args.Token),
                    new ComputeState(state.Context, state.Kernels, constants, state.Ids, state.Diagnostics, state.Prefix, state.Parallel, state.Token, ref state.Result)),
                new(context, kernels, _tokens[_next], input.CaptureDiagnostics, _prefix, _parallel, cancellationToken, ref result));
            cancellationToken.ThrowIfCancellationRequested();
            if (_next == 0) _prefix?.CompleteFirstForward();
            if (input.Kind == JevOsRequestKind.Binary) return InferenceStep<JevOsOutput>.Complete(new(Binary: result));
            _probabilities![_next++] = result!.YesProbability;
            if (_next < _tokens.Length) return InferenceStep<JevOsOutput>.Yield();
            return InferenceStep<JevOsOutput>.Complete(input.Kind == JevOsRequestKind.Choose
                ? new(Choice: JevOsChoiceResult.FromBinaryProbabilities(_probabilities))
                : new(Score: JevOsScoreResult.FromThresholdProbabilities(_probabilities)));
        }
        private InferenceStep<JevOsOutput> ExecuteBatch(InferenceContext context, int[][] tokens, JevOsResult[] results, CancellationToken ct)
        {
            // Pack complete sequences only. Longer groups yield between bounded
            // forwards instead of allocating a larger workspace or truncating.
            int count = 0, total = 0;
            while (_next + count < tokens.Length && total + tokens[_next + count].Length <= JevOsRuntime.MaximumPromptTokens)
                total += tokens[_next + count++].Length;
            if (count == 0) throw new EngineException(EngineError.InputLimitExceeded, "Invalid JevOS prompt length.", "tokens");
            var lengths = new int[count];
            var ids = new int[total];
            int offset = 0;
            for (int i = 0; i < count; i++)
            {
                var row = tokens[_next + i];
                row.CopyTo(ids, offset);
                lengths[i] = row.Length;
                offset += row.Length;
            }
            context.WithConstants(static (JevOsConstants constants, BatchStep step) =>
                step.Context.WithWorkspace(0, JevOsBuffers.BytesFor(step.Ids.Length), static (arena, s) =>
                    new JevOsModel(s.Context, s.Kernels, s.Parallel).Forward(s.Constants!, arena, s.Ids, false, null, s.Token,
                        s.Lengths, s.Results.AsSpan(s.Start, s.Lengths.Length)), new BatchStep(step.Context, step.Kernels,
                        step.Parallel, constants, step.Ids, step.Lengths, step.Results, step.Start, step.Token)),
                new(context, kernels, _parallel, null, ids, lengths, results, _next, ct));
            _next += count;
            return _next < results.Length ? InferenceStep<JevOsOutput>.Yield()
                : InferenceStep<JevOsOutput>.Complete(new() { Batch = Array.AsReadOnly(results) });
        }

        internal readonly ref struct BatchStep(InferenceContext context, CpuKernelDispatch kernels, JevOsParallelProjection? parallel,
            JevOsConstants? constants, int[] ids, int[] lengths, JevOsResult[] results, int start, CancellationToken token)
        {
            internal readonly InferenceContext Context = context;
            internal readonly CpuKernelDispatch Kernels = kernels;
            internal readonly JevOsParallelProjection? Parallel = parallel;
            internal readonly JevOsConstants? Constants = constants;
            internal readonly int[] Ids = ids, Lengths = lengths;
            internal readonly JevOsResult[] Results = results;
            internal readonly int Start = start;
            internal readonly CancellationToken Token = token;
        }
        public override void Dispose()
        {
            _prefix?.Dispose();
            _prefix = null; _request = null; _tokens = null; _probabilities = null;
        }
        private readonly record struct TokenizeState(JevOsRequest Input, int[][] Tokens, CancellationToken Token);
        internal ref struct ForwardState(InferenceContext context, CpuKernelDispatch kernels, int[] ids, bool diagnostics, JevOsPrefix? prefix, JevOsParallelProjection? parallel, CancellationToken token, ref JevOsResult? result)
        {
            internal JevOsParallelProjection? Parallel = parallel;
            internal JevOsPrefix? Prefix = prefix;
            internal InferenceContext Context = context; internal CpuKernelDispatch Kernels = kernels; internal int[] Ids = ids;
            internal bool Diagnostics = diagnostics; internal CancellationToken Token = token; internal ref JevOsResult? Result = ref result;
        }
        internal ref struct ComputeState(InferenceContext context, CpuKernelDispatch kernels, JevOsConstants constants, int[] ids, bool diagnostics, JevOsPrefix? prefix, JevOsParallelProjection? parallel, CancellationToken token, ref JevOsResult? result)
        {
            internal JevOsParallelProjection? Parallel = parallel;
            internal JevOsPrefix? Prefix = prefix;
            internal InferenceContext Context = context; internal CpuKernelDispatch Kernels = kernels; internal JevOsConstants Constants = constants;
            internal int[] Ids = ids; internal bool Diagnostics = diagnostics; internal CancellationToken Token = token; internal ref JevOsResult? Result = ref result;
        }
    }
}
