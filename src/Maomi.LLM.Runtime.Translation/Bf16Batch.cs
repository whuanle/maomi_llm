using System.Globalization;
using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.State;

namespace Maomi.LLM.Runtime.Models.Translation;

// One physical cache transaction, separate logical sequences. All three
// profiles permit 512 prompt tokens and up to 160 generated tokens.
internal sealed class BatchRow(int index, int start, int sourceCount, int[] prompt)
{
    internal readonly int Index = index, Start = start, InputCount = prompt.Length, SourceCount = sourceCount;
    internal readonly List<int> History = new(prompt);
    private readonly int[] _offsets = new int[159];
    internal int Past => History.Count - 1;

    internal int AppendAt(int offset)
    {
        _offsets[Past - InputCount] = offset;
        return History[^1];
    }

    internal void Gather(InferenceCache cache, int layer, Span<float> keys, Span<float> values,
        ReadOnlySpan<float> key, ReadOnlySpan<float> value)
    {
        int width = key.Length;
        int prefix = InputCount * width;
        cache.ReadKeys(layer, Start, MemoryMarshal.AsBytes(keys[..prefix]));
        cache.ReadValues(layer, Start, MemoryMarshal.AsBytes(values[..prefix]));
        for (int t = InputCount; t < Past; t++)
        {
            int source = _offsets[t - InputCount];
            cache.ReadKeys(layer, source, MemoryMarshal.AsBytes(keys.Slice(t * width, width)));
            cache.ReadValues(layer, source, MemoryMarshal.AsBytes(values.Slice(t * width, width)));
        }
        key.CopyTo(keys[^width..]);
        value.CopyTo(values[^width..]);
    }
}

internal sealed class BatchSession<TInput, TResult> : IAsyncDisposable where TInput : class
{
    private readonly object _gate = new();
    private readonly int _retained;
    private readonly InferenceSession<TInput[], IReadOnlyList<TResult>> _session;

    internal BatchSession(InferenceRuntime runtime, LoadedModel model, ModelAdapter adapter, KvCacheLayout layout,
        int retained, InferenceProgram<TInput, TResult> owner, Func<TInput[], InferenceOperation<IReadOnlyList<TResult>>> create,
        long extraStatePerRow = 0)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        _retained = retained;
        _session = runtime.CreateSession(model, adapter, new Program(owner, create, extraStatePerRow), new() { KvCacheLayout = layout });
    }

    internal InferenceSessionSnapshot Snapshot => _session.Snapshot;

    internal InferenceTask<IReadOnlyList<TResult>> Submit(ReadOnlySpan<TInput> requests,
        InferenceSubmissionOptions? options, CancellationToken cancellationToken)
    {
        if (requests.Length is < 2 or > 3) throw new ArgumentOutOfRangeException(nameof(requests));
        var copy = requests.ToArray();
        foreach (var request in copy) ArgumentNullException.ThrowIfNull(request);
        options ??= new();
        lock (_gate)
        {
            var snapshot = _session.Snapshot;
            if (snapshot.Busy) throw new EngineException(EngineError.SessionBusy, "Batch already active.", "session");
            if (options.ExpectedRevision is long expected && expected != snapshot.Revision)
                throw new EngineException(EngineError.StaleSessionRevision, "Stale batch revision.", "session");
            cancellationToken.ThrowIfCancellationRequested();
            _session.ResetSession(_retained);
            return _session.Submit(copy, options with { ExpectedRevision = _session.Snapshot.Revision }, cancellationToken);
        }
    }

    public ValueTask DisposeAsync() { lock (_gate) return _session.DisposeAsync(); }

    private sealed class Program(InferenceProgram<TInput, TResult> owner,
        Func<TInput[], InferenceOperation<IReadOnlyList<TResult>>> create, long extraStatePerRow)
        : InferenceProgram<TInput[], IReadOnlyList<TResult>>
    {
        public override int WorkspaceBytes => owner.WorkspaceBytes;
        public override bool ReuseWorkspaceAcrossYields => owner.ReuseWorkspaceAcrossYields;
        // One tokenizer at a time, plus histories and outputs, plus model-specific per-row state.
        private long State(int rows) => owner.OperationStateBytes + (1 << 20) + (rows - 1) * extraStatePerRow;
        public override long OperationStateBytes => State(3);
        public override long GetOperationStateBytes(TInput[] input) => State(input.Length);
        public override long GetInputBytes(TInput[] input)
        {
            long bytes = 24 + 8 * input.Length;
            foreach (var item in input) bytes += owner.GetInputBytes(item);
            return bytes;
        }
        public override InferenceOperation<IReadOnlyList<TResult>> CreateOperation(TInput[] input) => create(input);
    }
}

internal abstract class Bf16BatchOperation<TInput, TResult, TConstants>(TInput[] requests, int workspaceBytes,
    int vocabulary, int maxTokens, ModelInstanceId modelId, ValidatedModelProfile profile)
    : InferenceOperation<IReadOnlyList<TResult>> where TConstants : LoadedModelConstants
{
    private readonly TResult[] _results = new TResult[requests.Length];
    private readonly BatchRow[] _active = new BatchRow[requests.Length];
    private int _next, _count;
    private string? _delta;

    protected abstract BatchRow Prefill(InferenceContext context, TConstants constants, Span<byte> arena,
        int index, TInput request, CancellationToken ct);
    protected abstract void Decode(InferenceContext context, TConstants constants, Span<byte> arena,
        ReadOnlySpan<BatchRow> active, ReadOnlySpan<int> ids, CancellationToken ct);
    protected abstract Span<float> Logits(Span<byte> arena, int count);
    protected abstract int SelectToken(BatchRow row, Span<float> logits, bool limit, CancellationToken ct);
    protected abstract bool IsEnd(int token);
    protected abstract TResult Finish(BatchRow row, TConstants constants, bool limit, CancellationToken ct);

    public override InferenceStep<IReadOnlyList<TResult>> ExecuteStep(InferenceContext context, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        if (context.ModelInstanceId != modelId || !ReferenceEquals(context.Profile, profile) || !context.HasCache)
            throw new InvalidOperationException("Unexpected translation batch model or KV layout.");
        if (_next == requests.Length && _count == 0)
            return InferenceStep<IReadOnlyList<TResult>>.Complete(Array.AsReadOnly(_results));
        context.WithWorkspace(0, workspaceBytes, static (arena, step) =>
            step.Context.WithConstants(static (TConstants constants, Step state) =>
                state.Op.RunStep(state.Context, constants, state.Arena, state.Token),
                new Step(step.Op, step.Context, step.Token, arena)), new Step(this, context, ct, default));
        return InferenceStep<IReadOnlyList<TResult>>.Yield(_delta);
    }

    internal readonly ref struct Step(Bf16BatchOperation<TInput, TResult, TConstants> op,
        InferenceContext context, CancellationToken token, Span<byte> arena)
    {
        internal readonly Bf16BatchOperation<TInput, TResult, TConstants> Op = op;
        internal readonly InferenceContext Context = context;
        internal readonly CancellationToken Token = token;
        internal readonly Span<byte> Arena = arena;
    }

    private void RunStep(InferenceContext context, TConstants constants, Span<byte> arena, CancellationToken ct)
    {
        Span<int> tokens = stackalloc int[requests.Length];
        tokens.Fill(-1);
        if (_next < requests.Length)
        {
            var row = Prefill(context, constants, arena, _next, requests[_next], ct);
            _next++;
            if (Advance(row, Logits(arena, 1), tokens, constants, ct)) _active[_count++] = row;
        }
        else
        {
            Span<int> ids = stackalloc int[_count];
            int offset = context.Cache.ValidTokenCount;
            for (int i = 0; i < _count; i++) ids[i] = _active[i].AppendAt(offset + i);
            Decode(context, constants, arena, _active.AsSpan(0, _count), ids, ct);
            var logits = Logits(arena, _count);
            int keep = 0;
            for (int i = 0; i < _count; i++)
            {
                var row = _active[i];
                if (Advance(row, logits.Slice(i * vocabulary, vocabulary), tokens, constants, ct))
                    _active[keep++] = row;
            }
            _count = keep;
        }
        _delta = tokens.Length == 2
            ? string.Create(CultureInfo.InvariantCulture, $"{tokens[0]},{tokens[1]}")
            : string.Create(CultureInfo.InvariantCulture, $"{tokens[0]},{tokens[1]},{tokens[2]}");
    }

    private bool Advance(BatchRow row, Span<float> logits, Span<int> tokens, TConstants constants, CancellationToken ct)
    {
        bool limit = row.History.Count - row.InputCount == maxTokens - 1;
        int next = SelectToken(row, logits, limit, ct);
        tokens[row.Index] = next;
        row.History.Add(next);
        if (!IsEnd(next)) return true;
        _results[row.Index] = Finish(row, constants, limit, ct);
        return false;
    }
}
