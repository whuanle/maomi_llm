using System.Buffers;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;

// This assembly has no friend permissions. Every production call below is a public API.
internal static class OcrInferenceConsumer
{
    internal static async Task Run(string modelPath, string fixtures)
    {
        var loader = new ModelLoader(new() { MaxControlledBytes = 256 * 1024 * 1024, MaxCpuConcurrency = 2 },
            adapters: new ModelAdapterRegistry(PpOcrV4Runtime.Adapter));
        try
        {
            using (var model = loader.Load(modelPath))
            await using (var runtime = new InferenceRuntime(loader.Budget, new() { WorkerCount = 2, MaxSessions = 4, MaxQueuedTasks = 4, MaxTerminalRecords = 4 }))
            {
                var a = runtime.CreatePpOcrV4RecSession(model, new() { ConversationId = "public-a" });
                var b = runtime.CreatePpOcrV4RecSession(model, new() { ConversationId = "public-b" });
                using var manifest = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(fixtures, "manifest.json")));
                var cases = manifest.RootElement.GetProperty("cases").EnumerateArray().Where(e => e.GetProperty("key").GetString() == "line-0").ToArray();
                Check(cases.Length == 2, "Expected Gray8 and RGB24 public cases.");
                PpOcrV4ImageSnapshot? saved = null;
                OcrRecResult? retained = null;
                foreach (var item in cases)
                {
                    byte[] pixels = File.ReadAllBytes(Path.Combine(fixtures, item.GetProperty("path").GetString()!));
                    int width = item.GetProperty("width").GetInt32(), height = item.GetProperty("height").GetInt32();
                    int stride = item.GetProperty("stride_bytes").GetInt32();
                    var format = item.GetProperty("pixel_format").GetString() == "Gray8" ? ImagePixelFormat.Gray8 : ImagePixelFormat.Rgb24;
                    PpOcrV4ImageSnapshot snapshot;
                    // The source is pooled memory with padding and a large unrelated tail. Snapshot creation
                    // must not retain its owner, ReadOnlyMemory, padding, or trailing bytes.
                    using (var owner = MemoryPool<byte>.Shared.Rent(pixels.Length + 1024 * 1024))
                    {
                        pixels.CopyTo(owner.Memory.Span);
                        var view = new ImageView(owner.Memory.Span, width, height, stride, format);
                        snapshot = PpOcrV4ImageSnapshot.CopyFrom(in view);
                        Check(snapshot.PixelBytes == checked(width * height * (int)format), "Snapshot copied non-pixel bytes.");
                        owner.Memory.Span.Clear();
                    }
                    var x = a.Submit(snapshot, new() { ExpectedRevision = a.Snapshot.Revision, RequestId = format.ToString() });
                    var y = b.Submit(snapshot);
                    var results = await Task.WhenAll(x.Completion, y.Completion);
                    Check(results.All(r => r.Status == InferenceTaskStatus.Completed && r.Output!.Text == "猫咪智能助手"), "Source mutation/disposal changed inference.");
                    Check(x.TaskId != y.TaskId && x.Snapshot.SessionId == a.SessionId && y.Snapshot.SessionId == b.SessionId && x.Snapshot.ModelInstanceId == model.InstanceId, "Public task/result ownership changed.");
                    Check(results[0].Output!.CharacterIds.SequenceEqual(results[1].Output!.CharacterIds) && results[0].Output!.Probabilities.SequenceEqual(results[1].Output!.Probabilities), "Independent task snapshots differ.");
                    saved = snapshot; retained = results[0].Output;
                }
                var distinctCase = manifest.RootElement.GetProperty("cases").EnumerateArray().Single(e =>
                    e.GetProperty("key").GetString() == "line-1" && e.GetProperty("pixel_format").GetString() == "Gray8");
                PpOcrV4ImageSnapshot distinct;
                {
                    byte[] pixels = File.ReadAllBytes(Path.Combine(fixtures, distinctCase.GetProperty("path").GetString()!));
                    var view = new ImageView(pixels, distinctCase.GetProperty("width").GetInt32(), distinctCase.GetProperty("height").GetInt32(),
                        distinctCase.GetProperty("stride_bytes").GetInt32(), ImagePixelFormat.Gray8);
                    distinct = PpOcrV4ImageSnapshot.CopyFrom(in view);
                }
                var firstLine = a.Submit(saved!);
                var secondLine = b.Submit(distinct);
                var distinctResults = await Task.WhenAll(firstLine.Completion, secondLine.Completion);
                Check(distinctResults[0].Status == InferenceTaskStatus.Completed && distinctResults[0].Output!.Text == "猫咪智能助手" &&
                    distinctResults[1].Status == InferenceTaskStatus.Completed && distinctResults[1].Output!.Text == "中文文字识别" &&
                    firstLine.Snapshot.SessionId == a.SessionId && secondLine.Snapshot.SessionId == b.SessionId,
                    "Concurrent distinct inputs crossed session/result ownership.");
                Check(a.Snapshot.CachedTokenCount == 0 && b.Snapshot.CachedTokenCount == 0, "OCR allocated KV.");
                var gateProgram = new GateProgram();
                var blocked = runtime.CreateSession(model, PpOcrV4Runtime.Adapter, gateProgram);
                var work = blocked.Submit(saved!);
                try
                {
                    Check(gateProgram.Entered.Wait(TimeSpan.FromSeconds(60)), "Public gate did not enter.");
                    ExpectCode(() => blocked.Submit(saved!), EngineError.SessionBusy);
                    work.Cancel();
                    Check(!work.Completion.IsCompleted && blocked.Snapshot.Busy, "Cancellation completed before step returned.");
                }
                finally { gateProgram.Release.Set(); }
                var cancelled = await work.Completion;
                Check(cancelled.Status == InferenceTaskStatus.Cancelled && cancelled.Output is null && blocked.Snapshot.Revision == 0, "Cancelled public task published output.");
                model.Dispose();
                ExpectCode(() => runtime.CreatePpOcrV4RecSession(model), EngineError.ModelClosing);
                Check((await a.Submit(saved!).Completion).Output!.Text == retained!.Text, "Closing owner invalidated public Core lease.");
                Check(retained.CharacterIds.Count == 6 && retained.Text == "猫咪智能助手", "Published result changed after later tasks.");
                gateProgram.Dispose();
            }
            Check(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0 && loader.CpuScheduler.ActiveCompute == 0, "Public Core OCR cleanup leaked.");
            Console.WriteLine($"PASS public inference Gray8 RGB24 padding snapshot_mutation disposed_source multi_session identities busy cancellation model_lease final_resources=0 DynamicCode={System.Runtime.CompilerServices.RuntimeFeature.IsDynamicCodeSupported}");
        }
        finally { loader.CpuScheduler.Dispose(); }
    }

    private static void Check(bool value, string message) { if (!value) throw new InvalidDataException(message); }
    private static void ExpectCode(Action action, EngineError expected)
    {
        try { action(); }
        catch (EngineException error) when (error.Code == expected) { return; }
        throw new InvalidDataException($"Expected {expected}.");
    }
    private sealed class GateProgram : InferenceProgram<PpOcrV4ImageSnapshot, OcrRecResult>, IDisposable
    {
        private readonly PpOcrV4RecProgram _inner = new();
        internal readonly ManualResetEventSlim Entered = new(), Release = new();
        public override int WorkspaceBytes => _inner.WorkspaceBytes;
        public override long OperationStateBytes => _inner.OperationStateBytes + 256;
        public override long GetInputBytes(PpOcrV4ImageSnapshot input) => _inner.GetInputBytes(input);
        public override InferenceOperation<OcrRecResult> CreateOperation(PpOcrV4ImageSnapshot input) => new GateOperation(this, _inner.CreateOperation(input));
        private sealed class GateOperation(GateProgram owner, InferenceOperation<OcrRecResult> inner) : InferenceOperation<OcrRecResult>
        {
            public override InferenceStep<OcrRecResult> ExecuteStep(InferenceContext context, CancellationToken cancellationToken)
            {
                owner.Entered.Set(); Check(owner.Release.Wait(TimeSpan.FromSeconds(60)), "Public gate timeout.");
                return inner.ExecuteStep(context, cancellationToken);
            }
            public override void Dispose() => inner.Dispose();
        }
        public void Dispose() { Entered.Dispose(); Release.Dispose(); }
    }
}
