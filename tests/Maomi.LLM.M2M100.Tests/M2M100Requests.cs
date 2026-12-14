using System.Collections.Concurrent;
using System.Globalization;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Translation.M2M100;
using TranslationTask = Maomi.LLM.Runtime.Inference.InferenceTask<Maomi.LLM.Runtime.Models.Translation.M2M100.M2M100TranslationResult>;

static partial class Suite
{
    private static async Task Requests(LoadedModel model, InferenceRuntimeOptions options, int[] ids, JsonElement predictions)
    {
        await using var runtime = model.CreateInferenceRuntime(options);
        var gateObserver = new Observer();
        var stages = new ConcurrentQueue<string>();
        var aObserver = new Observer { At = (p, i) => { if (p == M2M100Checkpoint.AfterDecoder) stages.Enqueue($"A-token-{i}"); gateObserver.At?.Invoke(p,i); } };
        var bObserver = new Observer { At = (p, _) => { if (p == M2M100Checkpoint.BeforeEncoder) stages.Enqueue("B-start"); } };
        await using var a = new M2M100TranslationInferenceSession(runtime, model, new(model,new(),aObserver), "chat-A");
        await using var b = new M2M100TranslationInferenceSession(runtime, model, new(model,new(),bObserver), "chat-B");
        var other = predictions.GetProperty("multilingual")[0];
        var foreign = new M2M100TranslationRequest(Text(other,"text"), Text(other,"source_language"), Text(other,"target_language"));
        using var gate = new Barrier();
        gate.Arm(gateObserver, M2M100Checkpoint.AfterDecoder,1);
        var ta = a.Submit(Hello, new() { Streaming = true, RequestId = "hello" });
        var eventsA = Events(ta);
        await gate.Entered;
        var tb = b.Submit(foreign, new() { Streaming = true, RequestId = "foreign" });
        var eventsB = Events(tb);
        gate.Release();
        var ra = await Success(ta);
        var rb = await Success(tb);
        string[] order = stages.ToArray();
        Check.Equal(true, Array.IndexOf(order,"A-token-1") >= 0 && Array.IndexOf(order,"A-token-1") < Array.IndexOf(order,"B-start") &&
            Array.IndexOf(order,"B-start") < Array.IndexOf(order,"A-token-2"), "single-worker FIFO yield between full decoder tokens");
        Check.Sequence(ids, ra.TokenIds, "A independent Hello");
        Check.Sequence(Ids(other,"output_ids"), rb.TokenIds, "B independent foreign");
        Check.Equal(Text(other,"output"), rb.Text, "B text");
        Check.Equal(true, ta.TaskId != tb.TaskId && ta.Snapshot.SessionId != tb.Snapshot.SessionId &&
            ta.Snapshot.SequenceId != tb.Snapshot.SequenceId, "distinct owners");
        await CheckStream(ta, eventsA, ra, a, model, "chat-A", "hello");
        await CheckStream(tb, eventsB, rb, b, model, "chat-B", "foreign");
        Console.WriteLine("PASS concurrent languages, event ownership/order/terminal, and single worker B encoder between A tokens one and two");

        var longRow = predictions.GetProperty("translations").EnumerateArray()
            .Where(r => r.GetProperty("input_ids").GetArrayLength() > 20).MinBy(r => r.GetProperty("output_ids").GetArrayLength());
        // Interleave a longer independent source with the short sentence, then reverse the order.
        foreach (var request in new[] { Hello, Hello, new(Text(longRow, "text")), Hello, new(Text(longRow, "text")) })
        {
            var prev = a.Snapshot;
            var current = await Success(a.Submit(request, new() { ExpectedRevision = prev.Revision }));
            Check.Sequence(request == Hello ? ids : Ids(longRow,"output_ids"), current.TokenIds, "independent source parity");
            Check.Equal(true, prev.SequenceId != a.Snapshot.SequenceId, "reset independent source");
        }
        var equalLength = new M2M100TranslationRequest("Hello, there!");
        Check.Equal(Hello.Source.Length, equalLength.Source.Length, "same UTF-16 input length");
        await using (var fresh = runtime.CreateM2M100TranslationSession(model))
        {
            var freshResult = await Success(fresh.Submit(equalLength));
            var original = await Success(a.Submit(Hello));
            var second = await Success(a.Submit(equalLength));
            Check.Equal(original.SourceTokenCount, second.SourceTokenCount, "same token length");
            Check.Sequence(freshResult.TokenIds, second.TokenIds, "different same-length source vs clean session");
            Check.Equal(freshResult.Text, second.Text, "fresh session text");
        }
        Check.Sequence(ids, ra.TokenIds, "early A output stable after unrelated submissions");
        Check.Sequence(Ids(other,"output_ids"), rb.TokenIds, "early B output stable");
        await using var slowRuntime = model.CreateInferenceRuntime(options with { StreamBufferCapacity = 1 });
        await using var slow = slowRuntime.CreateM2M100TranslationSession(model);
        var slowTask = slow.Submit(Hello, new() { Streaming = true, RequestId = "slow" });
        await Failure(slowTask, slow, InferenceTaskStatus.Failed, InferenceFailureReason.SlowConsumer);
        var buffered = await Events(slowTask);
        Check.Equal(2, buffered.Count, "retained one data event plus terminal");
        Check.Equal(ids[1].ToString(CultureInfo.InvariantCulture), buffered[0].Delta, "retained first sampled ID");
        Check.Equal(true, buffered[^1].IsTerminal && buffered[^1].Error?.Reason == InferenceFailureReason.SlowConsumer &&
            buffered[^1].Status == InferenceTaskStatus.Failed && buffered[^1].Delta is null, "slow terminal");
        for (int i = 0; i < buffered.Count; i++)
        {
            Check.Equal((long)i, buffered[i].EventIndex, "slow event index");
            Check.Equal(slowTask.TaskId, buffered[i].TaskId, "slow task owner");
            Check.Equal(slow.Snapshot.SequenceId, buffered[i].SequenceId, "slow sequence");
            Check.Equal(slow.Snapshot.SessionId, buffered[i].SessionId, "slow session");
        }
        await Retry(slow, ids);
        Console.WriteLine("PASS repeated/same-length/different/long-short-long source isolation; stalled reader SlowConsumer, owned terminal, rollback and clean retry");
    }

    private static async Task<List<InferenceEvent>> Events(TranslationTask task)
    {
        var events = new List<InferenceEvent>();
        using var timeout = new CancellationTokenSource(Deadline);
        await foreach (var item in task.Events.WithCancellation(timeout.Token)) events.Add(item);
        return events;
    }

    private static async Task CheckStream(TranslationTask task, Task<List<InferenceEvent>> reading, M2M100TranslationResult output,
        M2M100TranslationInferenceSession session, LoadedModel model, string conversation, string requestId)
    {
        var events = await reading;
        var identity = task.Snapshot;
        Check.Equal(model.InstanceId, identity.ModelInstanceId, "model ID");
        Check.Equal(session.Snapshot.SequenceId, identity.SequenceId, "sequence ID");
        Check.Equal(session.Snapshot.SessionId, identity.SessionId, "session ID");
        Check.Equal(conversation, identity.ConversationId, "conversation ID");
        Check.Equal(requestId, identity.RequestId, "request ID");
        Check.Equal(output.TokenIds.Count, events.Count, "sampled events plus terminal");
        for (int i = 0; i < events.Count; i++)
        {
            var item = events[i];
            Check.Equal(task.TaskId, item.TaskId, "stream task owner");
            Check.Equal(identity.SessionId, item.SessionId, "stream session owner");
            Check.Equal(identity.SequenceId, item.SequenceId, "stream sequence owner");
            Check.Equal((long)i, item.EventIndex, "contiguous event index");
            bool terminal = i == events.Count - 1;
            Check.Equal(terminal, item.IsTerminal, "single terminal after EOS");
            Check.Equal(terminal ? identity.Revision : identity.Revision - 1, item.Revision, "stream revision");
            Check.Equal(terminal ? null : output.GeneratedTokenIds[i].ToString(CultureInfo.InvariantCulture), item.Delta, "decimal sampled IDs including EOS");
            Check.Equal(terminal ? InferenceTaskStatus.Completed : InferenceTaskStatus.Running, item.Status, "event status");
        }
    }

    private static async Task CloseActive(LoadedModel model, InferenceRuntimeOptions options)
    {
        foreach (bool closeRuntime in new[] { false, true })
        {
            await using var runtime = model.CreateInferenceRuntime(options);
            var observer = new Observer();
            await using var session = new M2M100TranslationInferenceSession(runtime,model,new(model,new(),observer),null);
            using var gate = new Barrier();
            gate.Arm(observer, M2M100Checkpoint.DecoderLayer,1);
            var active = session.Submit(Hello);
            await gate.Entered;
            var closing = (closeRuntime ? runtime.DisposeAsync() : session.DisposeAsync()).AsTask();
            await Until(() => active.Snapshot.CancellationRequested);
            Check.Equal(false, closing.IsCompleted || active.Completion.IsCompleted, "active owner close joins");
            gate.Release();
            await closing.WaitAsync(Deadline);
            await Failure(active, session, InferenceTaskStatus.Cancelled, InferenceFailureReason.Cancelled);
            Check.Equal(0, runtime.ActiveTaskCount, "drained tasks");
            Check.Equal(0, runtime.SessionCount, "drained sessions");
            Check.Equal(0L, runtime.RetainedInputBytes, "drained input");
        }
        using (var sync = model.CreateM2M100TranslationSession())
        {
            model.CpuScheduler.Execute(_ =>
            {
                Check.Throws<InvalidOperationException>(() => sync.Run(Hello), "nested synchronous Run");
                Check.Throws<InvalidOperationException>(sync.Dispose, "nested synchronous Dispose");
            });
        }
        Console.WriteLine("PASS active session/runtime close signals and joins, idle close, nested Run/Dispose guards");
    }

    private static async Task<M2M100TranslationResult> CloseModel(LoadedModel model, InferenceRuntimeOptions options, int[] ids)
    {
        await using var runtime = model.CreateInferenceRuntime(options);
        await using var survivor = runtime.CreateM2M100TranslationSession(model);
        model.Dispose();
        Check.ThrowsEngine(EngineError.ModelClosing, () => runtime.CreateM2M100TranslationSession(model), "model closing refuses new lease");
        var output = await Success(survivor.Submit(Hello));
        Check.Sequence(ids, output.TokenIds, "already-held lease still usable after owner close");
        Console.WriteLine("PASS owner close → existing lease translates; new lease refused");
        return output;
    }
}
