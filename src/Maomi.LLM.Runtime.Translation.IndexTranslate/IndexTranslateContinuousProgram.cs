using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Inference;
using static Maomi.LLM.Runtime.Models.Translation.IndexTranslate.IndexTranslateContinuousSession;
using static Maomi.LLM.Runtime.Models.Translation.IndexTranslate.IndexTranslateProfile;

namespace Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

public sealed partial class IndexTranslateTranslationProgram
{
    internal sealed class ContinuousProgram : InferenceProgram<Drain, bool>
    {
        private readonly IndexTranslateTranslationProgram _program;
        private readonly int _slots;
        internal ContinuousProgram(IndexTranslateTranslationProgram program, int slots)
        {
            if (program._profile.EncodingKind != TranslationEncoding.Bf16)
                throw new EngineException(EngineError.UnsupportedProfile, "Continuous IndexTranslate requires BF16.", "profile");
            _program = program;
            _slots = slots;
        }

        internal int Capacity => _slots * _program.CacheCapacity;
        public override int WorkspaceBytes => _program.WorkspaceBytes;
        public override bool ReuseWorkspaceAcrossYields => true;
        // As in the atomic batch, only one tokenizer runs at a time.
        public override long OperationStateBytes => _program.OperationStateBytes + (1L << 20) + (_slots - 1) * (20L << 20);
        // At most three bounded 65536-code-unit sources and their language tags.
        public override long GetInputBytes(Drain input) => 512 << 10;
        public override InferenceOperation<bool> CreateOperation(Drain input) => new ContinuousOperation(_program, input, Capacity);
    }

    private sealed class ContinuousOperation(IndexTranslateTranslationProgram program, Drain drain, int capacity)
        : InferenceOperation<bool>
    {
        private readonly ParallelAttention? _attention = program.CreateAttention();
        private readonly Bf16ParallelProjection? _projection = program.CreateProjection();
        private readonly IndexTranslateParallelHeads? _heads = program._projectionThreads > 1
            ? new(program._scheduler, program._projectionThreads, program._kernels) : null;
        private readonly BatchRow[] _active = new BatchRow[drain.Items.Length];
        private readonly IndexTranslateLinearState[] _states = new IndexTranslateLinearState[drain.Items.Length];
        private int _count, _prefills;
        private bool _complete;
        private IndexTranslateEncodedInput? _prepared;

#if NET9_0_OR_GREATER
        private readonly ref struct Step(ContinuousOperation operation, InferenceContext context, Span<byte> arena)
        {
            internal readonly ContinuousOperation Operation = operation;
            internal readonly InferenceContext Context = context;
            internal readonly Span<byte> Arena = arena;
        }
#endif

        public override InferenceStep<bool> ExecuteStep(InferenceContext context, CancellationToken ct)
        {
            ct.ThrowIfCancellationRequested();
            if (context.ModelInstanceId != program._modelId || !ReferenceEquals(context.Profile, program._profile) || !context.HasCache)
                throw new InvalidOperationException("Unexpected continuous translation model or KV layout.");
#if NET8_0
            using var hold = context.HoldConstants(out IndexTranslateConstants constants);
            Run(context, constants, new(context.BorrowWorkspace(0, program.WorkspaceBytes)), ct);
#else
            context.WithWorkspace(0, program.WorkspaceBytes, static (arena, step) =>
                step.Context.WithConstants(static (IndexTranslateConstants constants, Step s) =>
                    s.Operation.Run(s.Context, constants, new(s.Arena), s.Context.CancellationToken),
                    new Step(step.Operation, step.Context, arena)), new Step(this, context, default));
#endif
            return _complete ? InferenceStep<bool>.Complete(true) : InferenceStep<bool>.Yield();
        }

        private void Run(InferenceContext context, IndexTranslateConstants constants, IndexTranslateBuffers buffers, CancellationToken ct)
        {
            int keep = 0;
            int start = context.Cache.ValidTokenCount;
            int free = capacity - start;
            for (int i = 0; i < _count; i++)
            {
                var row = _active[i];
                if (Cancel(row.Index)) continue;
                _active[keep++] = row;
                // The preceding forward already generated the next decoder input.
                free -= program._maxTokens - (row.History.Count - row.InputCount);
            }
            _count = keep;
            if (_count == 0) _prefills = 0;
            // Repeated cancellations during prefill or single-token outputs cannot
            // postpone an older decoder row by more than one round of admissions.
            if (_count < _active.Length && _prefills < _active.Length && drain.Take() is { } item)
            {
                ct.ThrowIfCancellationRequested();
                if (Prepare(item, constants, ct) is { } input)
                {
                    // The last generated token (EOS) is never fed back into the decoder.
                    if (input.PromptIds.Length + program._maxTokens - 1 <= free)
                    {
                        int slot = Array.IndexOf(drain.Items, null);
                        drain.Items[slot] = item;
                        drain.Pending = null;
                        _prepared = null;
                        var row = new BatchRow(slot, start, input.SourceIds.Length, input.PromptIds);
                        _states[slot] = new(program._stateRetention > 0 ? constants.StatePool : null, program._stateRetention);
                        var model = new IndexTranslateModel(context, program._kernels, program._weights, constants, buffers,
                            _states[slot], null, ct, _projection, _heads, _attention, null);
                        model.Prefill(input, start);
                        _prefills++;
                        if (Advance(row, buffers.Logits, constants, ct)) _active[_count++] = row;
                        return;
                    }
                }
                else if (_count == 0) return; // Rejected head. Yield before polling again.
            }
            if (_count == 0) { _complete = true; return; }

            // Even a stream of rejected inputs must let admitted translations progress.
            _prefills = 0;
            Span<int> ids = stackalloc int[_count];
            for (int i = 0; i < _count; i++)
            {
                var row = _active[i];
                ids[i] = row.AppendAt(start + i);
                var itemAtSlot = drain.Items[row.Index]!;
                itemAtSlot.PeakBatchSize = Math.Max(itemAtSlot.PeakBatchSize, _count);
            }
            var decoder = new IndexTranslateModel(context, program._kernels, program._weights, constants, buffers,
                _states[_active[0].Index], null, ct, _projection, _heads, _attention, null);
            decoder.Forward(ids, 0, cacheStart: start, batch: _active.AsSpan(0, _count), states: _states);
            var logits = buffers.BatchLogits(_count);
            keep = 0;
            for (int i = 0; i < _count; i++)
            {
                var row = _active[i];
                if (Advance(row, logits.Slice(i * VocabularySize, VocabularySize), constants, ct)) _active[keep++] = row;
            }
            _count = keep;
        }

        private IndexTranslateEncodedInput? Prepare(IndexTranslateTranslationItem item, IndexTranslateConstants constants, CancellationToken ct)
        {
            if (item.Token.IsCancellationRequested) item.Reply.TrySetCanceled(item.Token);
            else
            {
                try
                {
                    if (_prepared != null) return _prepared;
                    var request = item.Request;
                    program.GetInputBytes(request);
                    return _prepared = constants.Tokenizer.Prepare(request.Source, request.SourceLanguage, request.TargetLanguage,
                        program._maxTokens, ct);
                }
                catch (Exception error) when (error is ArgumentException or EngineException)
                {
                    item.Reply.TrySetException(error);
                }
            }
            drain.Pending = null;
            _prepared = null;
            return null;
        }

        private bool Advance(BatchRow row, Span<float> logits, IndexTranslateConstants constants, CancellationToken ct)
        {
            ct.ThrowIfCancellationRequested();
            if (Cancel(row.Index)) return false;
            bool limit = row.History.Count - row.InputCount == program._maxTokens - 1;
            int token = Select(logits, ct);
            if (limit) token = 248044;
            row.History.Add(token);
            if (token is not (248044 or 248046)) return true;
            var tokenizer = constants.Tokenizer;
            var text = tokenizer.Cleanup(tokenizer.Decode(CollectionsMarshal.AsSpan(row.History)[row.InputCount..], true, ct), ct);
            ct.ThrowIfCancellationRequested();
            if (Cancel(row.Index)) return false;
            drain.Items[row.Index]!.Reply.SetResult(new(text, row.History, row.SourceCount, row.InputCount, limit, row.History.Count - 1));
            Release(row.Index);
            return false;
        }

        private bool Cancel(int slot)
        {
            var item = drain.Items[slot]!;
            if (!item.Token.IsCancellationRequested) return false;
            item.Reply.TrySetCanceled(item.Token);
            Release(slot);
            return true;
        }

        private void Release(int slot)
        {
            _states[slot].Dispose();
            _states[slot] = null!;
            drain.Items[slot] = null;
        }

        public override void Dispose()
        {
            foreach (var state in _states) state?.Dispose();
        }
    }
}
