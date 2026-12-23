using System.Collections.ObjectModel;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Decision.WattFlash;

public sealed class WattFlashProgram(CpuKernelDispatch kernels) : InferenceProgram<DecisionWork, DecisionOutput>
{
    // Residual and normalized rows plus six blocks shared by attention and Wi.
    private static int ScratchBytes(int rows) => checked(rows * (8 * 384 + 1) * sizeof(float));
    public override int WorkspaceBytes => ScratchBytes(8192);
    public override bool ReuseWorkspaceAcrossYields => true;
    public override long OperationStateBytes => 32 * 1024 * 1024;
    public override int GetWorkspaceBytes(DecisionWork input) => input.Request is null ? 0 : ScratchBytes(Capacity(input.Request));
    public override long GetOperationStateBytes(DecisionWork input) => input.Request is null ? input.TokenizerStateBytes : OperationStateBytes;
    private static int Capacity(DecisionRequest request)
    {
        // BOS, EOS and an optional initial Metaspace ID.
        int legacyRows = 3 + System.Text.Encoding.UTF8.GetByteCount(request.State);
        int tokens = legacyRows + request.State.AsSpan().Count('\n');
        foreach (var question in request.Questions)
        {
            // The pinned BPE merges the prefix through the colon into 3 IDs
            // (choice, score) or 4 (noul). A trailing space starts a new word.
            int length = System.Text.Encoding.UTF8.GetByteCount(question.Instructions);
            tokens += Math.Min(256, 5 + length + question.Instructions.AsSpan().Count('\n')) + 1;
            legacyRows += Math.Min(256, 32 + length) + 1;
            foreach (var option in question.Options)
            {
                string description = option.Description ?? "";
                int bytes = System.Text.Encoding.UTF8.GetByteCount(option.Label) + System.Text.Encoding.UTF8.GetByteCount(description);
                // Choice adds a leading space and optionally ": ". Score and
                // Noul also render level numbers or default descriptions.
                int extra = question.Kind == DecisionKind.Choice ? (description.Length == 0 ? 1 : 3) : 32;
                int lineFeeds = option.Label.AsSpan().Count('\n') + description.AsSpan().Count('\n');
                tokens += 1 + Math.Min(64, extra + bytes + lineFeeds);
                legacyRows += 1 + Math.Min(64, 32 + bytes);
            }
        }
        // LF is the only single-byte special token. Its next plain segment
        // can add a Metaspace ID, exceeding the old UTF-8 byte estimate.
        // Only round up for arena reuse when the old budget covers it.
        int rows = tokens >= legacyRows ? tokens : Math.Min(legacyRows, (tokens + 63) & ~63);
        return Math.Min(8192, rows);
    }

    public override long GetInputBytes(DecisionWork input) { ArgumentNullException.ThrowIfNull(input); return input.InputBytes; }
    private readonly CpuScheduler? _scheduler;
    internal WattFlashProgram(LoadedModel model) : this(model.Kernels) => _scheduler = model.CpuScheduler;
    public override InferenceOperation<DecisionOutput> CreateOperation(DecisionWork input) => new Operation(input, kernels, _scheduler);
    internal sealed class Operation(DecisionWork work, CpuKernelDispatch kernels, CpuScheduler? scheduler) : InferenceOperation<DecisionOutput>
    {
        internal readonly CpuScheduler? Scheduler = scheduler;
        private DecisionWork? _work = work;
        private WattLayout? _layout;
        private Dictionary<string, IReadOnlyList<float>>? _traces;
        public override InferenceStep<DecisionOutput> ExecuteStep(InferenceContext context, CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (context.Profile is not ClosedDecisionProfile profile || profile.ProfileName != WattFlashDefinition.Profile || context.HasCache)
                throw new EngineException(EngineError.UnsupportedProfile, "Watt Flash requires its closed profile and no KV cache.", "inference");
            if (_layout is null)
            {
                DecisionOutput? tokenized = null;
                context.WithConstants(static (DecisionModelConstants constants, InitializeState s) =>
                {
                    DecisionWork input = s.Operation._work!;
                    if (input.Request is null) { s.Output = new(Tokens: Array.AsReadOnly(constants.Encode(input.Text!, input.AddSpecial, input.MaxTokens, s.Token))); return; }
                    s.Operation._layout = WattLayout.Build(input.Request, constants, s.Token);
                    if (input.Request.CaptureDiagnostics) s.Operation._traces = new(StringComparer.Ordinal);
                }, new(this, cancellationToken, ref tokenized));
                return tokenized is null ? InferenceStep<DecisionOutput>.Yield() : InferenceStep<DecisionOutput>.Complete(tokenized);
            }
            float[][]? logits = null;
            context.WithConstants(static (DecisionModelConstants constants, ForwardState s) =>
                s.Context.WithWorkspace(0, ScratchBytes(s.Operation._layout!.Ids.Length), static (bytes, a) =>
                    a.Logits = new WattFlashModel(a.Context, a.Kernels, a.Operation.Scheduler).Forward(a.Profile, a.Constants, bytes, a.Operation._layout!, a.Operation._traces, a.Token),
                    new ComputeState(s.Context, s.Profile, constants, s.Kernels, s.Operation, s.Token, ref s.Logits)),
                new(context, profile, kernels, this, cancellationToken, ref logits));
            DecisionRequest request = _work!.Request!; DecisionAnswer[] answers = new DecisionAnswer[request.Questions.Count];
            for (int i = 0; i < answers.Length; i++) answers[i] = new(request.Questions[i], logits![i], Temperature(request.Questions[i]));
            cancellationToken.ThrowIfCancellationRequested();
            return InferenceStep<DecisionOutput>.Complete(new(new(Array.AsReadOnly(answers), _layout.Ids.Length,
                _traces is null ? null : new ReadOnlyDictionary<string, IReadOnlyList<float>>(_traces)), Layout: request.CaptureDiagnostics ? _layout.Snapshot() : null,
                TruncatedFields: Array.AsReadOnly(_layout.Truncated)));
        }
        private static double Temperature(DecisionQuestion question) => question.Kind switch
        {
            DecisionKind.Choice => question.Options.Count <= 2 ? 1.2502 : question.Options.Count <= 5 ? 1.334 : question.Options.Count <= 20 ? 1.2571 : .647,
            DecisionKind.Score => question.Options.Count is >= 3 and <= 5 ? .8116 : .8119,
            _ => 1
        };
        public override void Dispose() { _work = null; _layout = null; _traces = null; }
        internal ref struct InitializeState(Operation operation, CancellationToken token, ref DecisionOutput? output)
        { internal Operation Operation = operation; internal CancellationToken Token = token; internal ref DecisionOutput? Output = ref output; }
        internal ref struct ForwardState(InferenceContext context, ClosedDecisionProfile profile, CpuKernelDispatch kernels, Operation operation, CancellationToken token, ref float[][]? logits)
        { internal InferenceContext Context = context; internal ClosedDecisionProfile Profile = profile; internal CpuKernelDispatch Kernels = kernels; internal Operation Operation = operation; internal CancellationToken Token = token; internal ref float[][]? Logits = ref logits; }
        internal ref struct ComputeState(InferenceContext context, ClosedDecisionProfile profile, DecisionModelConstants constants, CpuKernelDispatch kernels, Operation operation, CancellationToken token, ref float[][]? logits)
        { internal InferenceContext Context = context; internal ClosedDecisionProfile Profile = profile; internal DecisionModelConstants Constants = constants; internal CpuKernelDispatch Kernels = kernels; internal Operation Operation = operation; internal CancellationToken Token = token; internal ref float[][]? Logits = ref logits; }
    }
}
