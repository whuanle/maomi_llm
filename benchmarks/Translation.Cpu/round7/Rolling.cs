using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading.Channels;
using Maomi.LLM.Runtime.Inference;

[assembly: InternalsVisibleTo("Round7")]
[assembly: InternalsVisibleTo("Round8")]

namespace Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

// Compiled only in an isolated benchmark build. A completed row owns its result.
// No completed row can be invalidated by a later failure or cancellation.
public sealed partial class IndexTranslateTranslationProgram
{
    internal sealed class Job(IndexTranslateTranslationRequest request, CancellationToken token = default)
    {
        internal readonly IndexTranslateTranslationRequest Request = request;
        internal readonly CancellationToken Token = token;
        internal readonly TaskCompletionSource<IndexTranslateTranslationResult> Reply =
            new(TaskCreationOptions.RunContinuationsAsynchronously);
        internal long Admitted;
        internal int Window, Neighbours;
        internal Action? AfterPrefill { get; init; }
        internal Action? AfterDecode { get; init; }
    }

    internal sealed class Rolling(IndexTranslateTranslationProgram program, int? exactCapacity = null)
        : InferenceProgram<ChannelReader<Job>, int>
    {
        public override int WorkspaceBytes => program.WorkspaceBytes;
        public override long OperationStateBytes => program.OperationStateBytes + (41L << 20);
        public override bool ReuseWorkspaceAcrossYields => true;
        // Three resident requests, each bounded to 65536 UTF-16 units at ingress.
        public override long GetInputBytes(ChannelReader<Job> input) => 512 << 10;
        internal int Windows, Steps, Refills;
        // Null preserves the original full-prompt reservation. A smaller physical
        // layout is useful for driving the exact-capacity boundary in tests.
        internal readonly bool Exact = exactCapacity.HasValue;
        internal readonly int Capacity = exactCapacity ?? 3 * program.CacheCapacity;
        public override InferenceOperation<int> CreateOperation(ChannelReader<Job> input)
            => new Window(program, this, input, ++Windows);
    }

    private sealed class Window(IndexTranslateTranslationProgram p, Rolling owner,
        ChannelReader<Job> queue, int id) : InferenceOperation<int>
    {
        private readonly ParallelAttention? _attention = p.CreateAttention();
        private readonly Bf16ParallelProjection? _projection = p.CreateProjection();
        private readonly IndexTranslateParallelHeads? _heads = p._projectionThreads > 1
            ? new(p._scheduler, p._projectionThreads, p._kernels) : null;
        private readonly BatchRow[] _active = new BatchRow[3];
        private readonly Job?[] _jobs = new Job?[3];
        private readonly IndexTranslateLinearState[] _states = new IndexTranslateLinearState[3];
        private int _count, _total;
        private bool _complete;
        private int _deferredTokens;

        private readonly ref struct Step(Window op, InferenceContext context, CancellationToken token, Span<byte> arena)
        {
            internal readonly Window Op = op;
            internal readonly InferenceContext Context = context;
            internal readonly CancellationToken Token = token;
            internal readonly Span<byte> Arena = arena;
        }

        public override InferenceStep<int> ExecuteStep(InferenceContext context, CancellationToken ct)
        {
            ct.ThrowIfCancellationRequested();
            if (context.ModelInstanceId != p._modelId || !ReferenceEquals(context.Profile, p._profile) ||
                !context.HasCache || p._profile.EncodingKind != TranslationEncoding.Bf16)
                throw new InvalidOperationException("Expected bound BF16 model and cache.");
            context.WithWorkspace(0, p.WorkspaceBytes, static (arena, step) =>
                step.Context.WithConstants(static (IndexTranslateConstants constants, Step s) =>
                    s.Op.Run(s.Context, constants, new(s.Arena), s.Token),
                    new Step(step.Op, step.Context, step.Token, arena)), new Step(this, context, ct, default));
            return _complete ? InferenceStep<int>.Complete(_total) : InferenceStep<int>.Yield();
        }

        private IndexTranslateEncodedInput Prepare(Job job, IndexTranslateConstants constants, CancellationToken ct)
        {
            var request = job.Request;
            p.GetInputBytes(request);
            return constants.Tokenizer.Prepare(request.Source, request.SourceLanguage, request.TargetLanguage, p._maxTokens, ct);
        }

        // This window is the sole reader. A deferred head stays in the FIFO so
        // it survives a reset. Keep only its length while other rows decode.
        private bool Fits(int free, IndexTranslateConstants constants, CancellationToken ct,
            out IndexTranslateEncodedInput? prepared)
        {
            prepared = null;
            if (free >= p.CacheCapacity) return true;
            if (!owner.Exact || !queue.TryPeek(out var head)) return false;
            if (head.Token.IsCancellationRequested) return true;
            if (_deferredTokens > 0) return free >= _deferredTokens;
            try { prepared = Prepare(head, constants, ct); }
            catch (Exception error) when (error is ArgumentException or EngineException)
            {
                // Consume and report the rejected request through the ordinary path.
                return true;
            }
            int required = prepared.PromptIds.Length + p._maxTokens - 1;
            if (required > owner.Capacity)
                throw new InvalidOperationException("Test cache is too small for one request.");
            if (required <= free) return true;
            _deferredTokens = required;
            prepared = null;
            return false;
        }

        private void Run(InferenceContext context, IndexTranslateConstants constants,
            IndexTranslateBuffers buffers, CancellationToken ct)
        {
            int keep = 0;
            for (int i = 0; i < _count; i++)
            {
                var row = _active[i];
                var job = _jobs[row.Index]!;
                if (!job.Token.IsCancellationRequested) _active[keep++] = row;
                else { job.Reply.TrySetCanceled(job.Token); Release(row.Index); }
            }
            _count = keep;
            // Cache writes are append-only. Reserve room for every remaining
            // decode input before admitting a new prompt.
            int start = context.Cache.ValidTokenCount;
            int remaining = 0;
            for (int i = 0; i < _count; i++)
            {
                var row = _active[i];
                remaining += p._maxTokens - (row.History.Count - row.InputCount);
            }
            if (_count < 3 && Fits(owner.Capacity - start - remaining, constants, ct, out var prepared) &&
                queue.TryRead(out var next))
            {
                _deferredTokens = 0;
                int slot = Array.IndexOf(_jobs, null);
                _jobs[slot] = next;
                next.Admitted = Stopwatch.GetTimestamp();
                next.Window = id;
                next.Neighbours = _count;
                if (_total++ >= 3 && _count != 0) owner.Refills++;
                if (next.Token.IsCancellationRequested)
                {
                    next.Reply.TrySetCanceled(next.Token);
                    Release(slot);
                    return;
                }
                IndexTranslateEncodedInput input;
                try { input = prepared ?? Prepare(next, constants, ct); }
                catch (Exception error) when (error is ArgumentException or EngineException)
                {
                    next.Reply.TrySetException(error);
                    Release(slot);
                    return;
                }
                var row = new BatchRow(slot, start, input.SourceIds.Length, input.PromptIds);
                _states[slot] = new(p._stateRetention > 0 ? constants.StatePool : null, p._stateRetention);
                var model = new IndexTranslateModel(context, p._kernels, p._weights, constants, buffers,
                    _states[slot], null, ct, _projection, _heads, _attention, null);
                model.Prefill(input, start);
                next.AfterPrefill?.Invoke();
                if (Advance(row, buffers.Logits, constants, ct)) _active[_count++] = row;
                return;
            }
            if (_count == 0) { _complete = true; return; }

            Span<int> ids = stackalloc int[_count];
            for (int i = 0; i < _count; i++) ids[i] = _active[i].AppendAt(start + i);
            var decoder = new IndexTranslateModel(context, p._kernels, p._weights, constants, buffers,
                _states[_active[0].Index], null, ct, _projection, _heads, _attention, null);
            decoder.Forward(ids, 0, cacheStart: start, batch: _active.AsSpan(0, _count), states: _states);
            owner.Steps++;
            var logits = buffers.BatchLogits(_count);
            keep = 0;
            int width = IndexTranslateProfile.VocabularySize;
            for (int i = 0; i < _count; i++)
            {
                var row = _active[i];
                _jobs[row.Index]!.AfterDecode?.Invoke();
                if (Advance(row, logits.Slice(i * width, width), constants, ct)) _active[keep++] = row;
            }
            _count = keep;
        }

        private bool Advance(BatchRow row, Span<float> logits, IndexTranslateConstants constants, CancellationToken ct)
        {
            var job = _jobs[row.Index]!;
            bool limit = row.History.Count - row.InputCount == p._maxTokens - 1;
            int token = limit ? 248044 : Select(logits, ct);
            row.History.Add(token);
            if (token is not (248044 or 248046)) return true;
            var tokenizer = constants.Tokenizer;
            var text = tokenizer.Cleanup(tokenizer.Decode(CollectionsMarshal.AsSpan(row.History)[row.InputCount..], true, ct), ct);
            ct.ThrowIfCancellationRequested();
            if (job.Token.IsCancellationRequested) job.Reply.TrySetCanceled(job.Token);
            else job.Reply.SetResult(new(text, row.History, row.SourceCount, row.InputCount, limit, row.History.Count - 1));
            Release(row.Index);
            return false;
        }

        private void Release(int slot)
        {
            _states[slot]?.Dispose();
            _states[slot] = null!;
            _jobs[slot] = null;
        }

        public override void Dispose()
        {
            for (int i = 0; i < 3; i++)
            {
                _jobs[i]?.Reply.TrySetException(new InvalidOperationException("Window aborted."));
                Release(i);
            }
        }
    }
}
