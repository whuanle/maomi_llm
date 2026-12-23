using System.Collections.ObjectModel;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Decision.VerdictSmall;

public sealed class VerdictSmallProgram(CpuKernelDispatch kernels) : InferenceProgram<DecisionWork, DecisionOutput>
{
    // Two residual/normalization blocks, four attention or FFN blocks, one score per token.
    private static int ScratchBytes(int rows) => checked(rows * (6 * 384 + 1) * sizeof(float));
    public override int WorkspaceBytes => ScratchBytes(512);
    public override bool ReuseWorkspaceAcrossYields => true;
    public override long OperationStateBytes => 32 * 1024 * 1024;
    public override int GetWorkspaceBytes(DecisionWork input) => input.Request is null ? 0 : WorkspaceBytes;
    public override long GetOperationStateBytes(DecisionWork input) => input.Request is null ? input.TokenizerStateBytes : OperationStateBytes;
    public override long GetInputBytes(DecisionWork input) { ArgumentNullException.ThrowIfNull(input); return input.InputBytes; }
    private readonly CpuScheduler? _scheduler;
    internal VerdictSmallProgram(LoadedModel model) : this(model.Kernels) => _scheduler = model.CpuScheduler;
    public override InferenceOperation<DecisionOutput> CreateOperation(DecisionWork input) => new Operation(input, kernels, _scheduler);
    internal sealed class Operation(DecisionWork work, CpuKernelDispatch kernels, CpuScheduler? scheduler) : InferenceOperation<DecisionOutput>
    {
        internal readonly CpuScheduler? Scheduler = scheduler;
        private DecisionWork? _work = work;
        private List<(string Role, string Text)>? _texts;
        private int[][]? _tokens;
        private float[][]? _vectors;
        private Dictionary<string, IReadOnlyList<float>>? _traces;
        private int _next, _computedTokens, _stateChunks;
        public override InferenceStep<DecisionOutput> ExecuteStep(InferenceContext context, CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (context.Profile is not ClosedDecisionProfile profile || profile.ProfileName != VerdictSmallDefinition.Profile || context.HasCache)
                throw new EngineException(EngineError.UnsupportedProfile, "Verdict Small requires its closed profile and no KV cache.", "inference");
            if (_tokens is null)
            {
                DecisionOutput? tokenOutput = null;
                context.WithConstants(static (DecisionModelConstants constants, InitializeState s) =>
                {
                    var input = s.Operation._work!;
                    if (input.Request is null) { s.Output = new(Tokens: Array.AsReadOnly(constants.Encode(input.Text!, input.AddSpecial, input.MaxTokens, s.Token))); return; }
                    string state = VerdictSmallState.Render(input.Request.State);
                    int[] ids = constants.Encode(state, false, 32768, s.Token);
                    var text = new List<(string Role, string Text)>();
                    if (ids.Length <= 504) text.Add(("state", "query: " + state));
                    else for (int at = 0; at < ids.Length; at += 453)
                        text.Add(($"state-chunk/{text.Count}", "query: " + constants.DecodeUnigram(ids.AsSpan(at, Math.Min(504, ids.Length - at)), s.Token)));
                    s.Operation._stateChunks = text.Count;
                    foreach (var q in input.Request.Questions)
                        for (int i = 0; i < q.Options.Count; i++) text.Add(($"{q.Id}/{i}", "passage: " + Render(q, i)));
                    s.Operation._texts = text; s.Operation._tokens = new int[text.Count][];
                    for (int i = 0; i < text.Count; i++) s.Operation._tokens[i] = constants.Encode(text[i].Text, true, 512, s.Token);
                    s.Operation._vectors = new float[text.Count][];
                    if (input.Request.CaptureDiagnostics) s.Operation._traces = new(StringComparer.Ordinal);
                }, new(this, cancellationToken, ref tokenOutput));
                return tokenOutput is null ? InferenceStep<DecisionOutput>.Yield() : InferenceStep<DecisionOutput>.Complete(tokenOutput);
            }
            // Only whole sequences share the row-wise projections. One step still
            // fits the original 512-row workspace, including multi-chunk states.
            int end = _next, rows = 0;
            while (end < _tokens.Length && _tokens[end].Length <= 512 - rows)
            {
                if (_tokens[end].Length == 0) throw new EngineException(EngineError.InputLimitExceeded, "Empty encoder sequence.", "tokens");
                rows += _tokens[end++].Length;
            }
            if (rows == 0) throw new EngineException(EngineError.InputLimitExceeded, "Encoder expects 1..512 tokens.", "tokens");
            context.WithConstants(static (DecisionModelConstants constants, ForwardState s) =>
                s.Context.WithWorkspace(0, ScratchBytes(s.Rows), static (bytes, a) =>
                {
                    var batch = a.Batch;
                    var operation = batch.Operation;
                    var model = new VerdictSmallModel(batch.Context, batch.Kernels, operation.Scheduler);
                    model.Forward(batch.Profile, a.Constants, bytes, batch.Rows,
                        operation._tokens.AsSpan(operation._next, batch.Count),
                        operation._vectors.AsSpan(operation._next, batch.Count),
                        operation._next == 0 ? operation._traces : null, batch.Token);
                }, new ComputeState(s, constants)),
                new(context, profile, kernels, this, cancellationToken, rows, end - _next));
            _computedTokens += rows;
            if (_traces is not null)
                for (int i = _next; i < end; i++)
                    _traces.Add("sequence/" + _texts![i].Role, Array.AsReadOnly(_vectors![i]));
            _next = end;
            if (_next < _tokens.Length) return InferenceStep<DecisionOutput>.Yield();
            float[] stateVector = _vectors![0];
            if (_stateChunks > 1)
            {
                stateVector = new float[384];
                for (int d = 0; d < stateVector.Length; d++)
                {
                    float sum = 0; for (int i = 0; i < _stateChunks; i++) sum += _vectors[i][d];
                    stateVector[d] = sum / _stateChunks;
                }
                double square = 0; foreach (float x in stateVector) square += (double)x * x;
                float denominator = (float)Math.Sqrt(square) + 1e-9f;
                for (int i = 0; i < stateVector.Length; i++) stateVector[i] /= denominator;
            }
            if (_traces is not null) _traces.Add("state-aggregate", Array.AsReadOnly(stateVector));
            List<DecisionAnswer> answers = new(); int at = _stateChunks;
            foreach (var q in _work!.Request!.Questions)
            {
                float[] logits = new float[q.Options.Count];
                for (int i = 0; i < logits.Length; i++) { cancellationToken.ThrowIfCancellationRequested(); logits[i] = kernels.Dot(_vectors[at++], stateVector) * 20; }
                answers.Add(new(q, logits));
            }
            cancellationToken.ThrowIfCancellationRequested();
            var sequences = _work.Request.CaptureDiagnostics ? Array.AsReadOnly(_tokens.Select((ids, i) => new DecisionTokenSequence(_texts![i].Role, Array.AsReadOnly(ids))).ToArray()) : null;
            return InferenceStep<DecisionOutput>.Complete(new(new(Array.AsReadOnly(answers.ToArray()), _computedTokens,
                _traces is null ? null : new ReadOnlyDictionary<string, IReadOnlyList<float>>(_traces)), Sequences: sequences));
        }
        private static string Render(DecisionQuestion q, int option)
        {
            if (q.Kind == DecisionKind.Noul)
            {
                string claim = q.Instructions.Length == 0 ? "the statement holds" : q.Instructions;
                if (!string.IsNullOrEmpty(q.Options[1].Description)) claim += " (" + q.Options[1].Description + ")";
                return "It is " + (option == 0 ? "false" : "true") + " that " + claim;
            }
            var o = q.Options[option]; string body = string.IsNullOrEmpty(o.Description)
                ? q.Kind == DecisionKind.Score ? $"level {option}" : o.Label.Replace('_', ' ').Replace('-', ' ') : o.Description;
            return q.Instructions.Length == 0 ? body : q.Instructions + " " + body;
        }
        public override void Dispose() { _work = null; _texts = null; _tokens = null; _vectors = null; _traces = null; }
        internal ref struct InitializeState(Operation operation, CancellationToken token, ref DecisionOutput? output)
        { internal Operation Operation = operation; internal CancellationToken Token = token; internal ref DecisionOutput? Output = ref output; }
        internal readonly ref struct ForwardState(InferenceContext context, ClosedDecisionProfile profile,
            CpuKernelDispatch kernels, Operation operation, CancellationToken token, int rows, int count)
        {
            internal readonly InferenceContext Context = context;
            internal readonly ClosedDecisionProfile Profile = profile;
            internal readonly CpuKernelDispatch Kernels = kernels;
            internal readonly Operation Operation = operation;
            internal readonly CancellationToken Token = token;
            internal readonly int Rows = rows, Count = count;
        }
        internal readonly ref struct ComputeState(ForwardState batch, DecisionModelConstants constants)
        {
            internal readonly ForwardState Batch = batch;
            internal readonly DecisionModelConstants Constants = constants;
        }
    }
}
