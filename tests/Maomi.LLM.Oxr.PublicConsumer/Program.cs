using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.Oxr;

try { return await Validation.Run(args); }
catch (Exception error) { Console.Error.WriteLine(error); return 1; }

internal static partial class Validation
{
    internal static void Check(bool value, string message) { if (!value) throw new InvalidDataException(message); }
    internal static string Hash(string path) { using var file = File.OpenRead(path); return Convert.ToHexStringLower(SHA256.HashData(file)); }
    internal static async Task<int> Run(string[] args)
    {
        var parameters = new Dictionary<string, string>();
        for (int i = 0; i < args.Length; i += 2) parameters.Add(args[i], args[i + 1]);
        string assets = Path.GetFullPath(parameters["--references"]), modelPath = Path.GetFullPath(parameters["--model"]);
        string cases = parameters.GetValueOrDefault("--cases", "tiny32,window192x256,line-0,line-1,line-2,line-3,line-4,line-5,page-0-max262144,page-1-max262144");
        bool lifecycle = parameters.GetValueOrDefault("--lifecycle", "true") == "true";
        bool traceEnabled = parameters.GetValueOrDefault("--trace", "true") == "true";
        Check(new FileInfo(modelPath).Length == 3068857520 && Hash(modelPath) == OxrRuntime.ModelSha256, "Exact OXR file hash.");
        var loader = new ModelLoader(new() { MaxControlledBytes = 8L << 30, MaxCpuConcurrency = 2 }, adapters: new ModelAdapterRegistry(OxrRuntime.Adapter));
        var watch = Stopwatch.StartNew(); double loadMs; long high;
        var limits = new OxrSessionOptions();
        try
        {
            using (var model = loader.Load(modelPath))
            {
                loadMs = watch.Elapsed.TotalMilliseconds;
                await using (var runtime = new InferenceRuntime(loader.Budget, new() { WorkerCount = 2, MaxSessions = 8, MaxQueuedTasks = 8,
                    MaxTerminalRecords = 2, MaxWorkspaceBytes = OxrRuntime.WorkspaceBytes(limits), MaxOperationStateBytes = OxrRuntime.OperationStateBytes(limits) }))
                {
                    var trace = new Trace(); await using var session = runtime.CreateOxrSession(model, limits, observer: trace);
                    OxrRequest? lastRequest = null;
                    foreach (string key in cases.Split(',', StringSplitOptions.RemoveEmptyEntries))
                    {
                        string directory = Path.Combine(assets, key); using var reference = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(directory, "reference.json")));
                        trace.Set(traceEnabled ? directory : null);
                        var request = Request(directory, reference.RootElement, poison: true);
                        lastRequest = request;
                        long before = GC.GetTotalAllocatedBytes(true); watch.Restart();
                        var task = session.Submit(request, new() { RequestId = key }); var done = await task.Completion;
                        double milliseconds = watch.Elapsed.TotalMilliseconds; long allocation = GC.GetTotalAllocatedBytes(true) - before;
                        Check(done.Status == InferenceTaskStatus.Completed && done.Output is not null, $"{key}: {done.Status} {done.Error}");
                        var result = done.Output!; var expected = reference.RootElement.GetProperty("generated_ids").EnumerateArray().Select(v => v.GetInt32()).ToArray();
                        int eosIndex = Array.FindIndex(expected, id => id is 151643 or 151645); if (eosIndex >= 0) expected = expected[..(eosIndex + 1)];
                        Check(result.GeneratedTokenIds.SequenceEqual(expected), $"{key} generated IDs mismatch [{string.Join(',', result.GeneratedTokenIds)}].");
                        Check(result.Content == reference.RootElement.GetProperty("generated_text").GetString(), $"{key} raw content mismatch: [{result.Content}]");
                        Check(task.Snapshot.SessionId == session.SessionId && task.Snapshot.ModelInstanceId == model.InstanceId && session.Snapshot.CachedTokenCount == result.ComputedTokenCount, "Identity/cache result ownership.");
                        Console.WriteLine($"PASS {key} elapsed_ms={milliseconds:F2} alloc_bytes={allocation} tensors={trace.Tensors} values={trace.Values} max_abs={trace.MaxAbs:R} tokens={result.GeneratedTokenIds.Count} text=[{result.Content}]");
                        session.ResetSession();
                    }
                    trace.Set(null);
                    int warm = int.Parse(parameters.GetValueOrDefault("--warm", "0")); Check(warm is >= 0 and <= 20, "Warm iteration bound.");
                    if (warm > 0 && lastRequest is not null)
                    {
                        for (int i = 0; i < warm; i++)
                        {
                            long before = GC.GetTotalAllocatedBytes(true); watch.Restart();
                            var done = await session.Submit(lastRequest).Completion;
                            double ms = watch.Elapsed.TotalMilliseconds; long allocated = GC.GetTotalAllocatedBytes(true) - before;
                            Check(done.Status == InferenceTaskStatus.Completed, "Warm task failed."); session.ResetSession();
                            Console.WriteLine($"WARM iteration={i} elapsed_ms={ms:F2} alloc_bytes={allocated}");
                        }
                    }
                    if (lifecycle) await Lifecycle(loader, model, runtime, assets);
                    if (lifecycle) await ModelLease(loader, model, runtime, assets);
                    runtime.TrimIdleResources(); Check(runtime.ActiveTaskCount == 0 && runtime.RetainedInputBytes == 0 && loader.CpuScheduler.ActiveCompute == 0, "Task/input/CPU release.");
                }
                Check(loader.Budget.ActiveSessions == 0, "Session release."); high = loader.Budget.HighWaterBytes;
            }
            Check(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0 && loader.CpuScheduler.ActiveCompute == 0, "Final controlled resources zero.");
            Console.WriteLine($"PASS OXR native DynamicCode={System.Runtime.CompilerServices.RuntimeFeature.IsDynamicCodeSupported} kernels={loader.Kernels.Mode} load_ms={loadMs:F2} high_water={high} final_resources=0 shared_CPU_load=true");
            return 0;
        }
        finally { loader.CpuScheduler.Dispose(); }
    }
    internal static OxrRequest Request(string directory, JsonElement reference, bool poison, bool padded = true, bool gray = false)
    {
        int width = reference.GetProperty("input_size")[0].GetInt32(), height = reference.GetProperty("input_size")[1].GetInt32();
        byte[] raw = File.ReadAllBytes(Path.Combine(directory, "input.rgb24"));
        // Existing reference exporter records PIL input_size as width,height.
        Check(raw.Length == width * height * 3, "Input RGB byte extent.");
        int channels = gray ? 1 : 3, stride = width * channels + (padded ? 17 : 0);
        byte[] source = new byte[stride * height + 4096]; Array.Fill(source, (byte)233);
        for (int y = 0; y < height; y++) for (int x = 0; x < width; x++)
            if (gray) source[y * stride + x] = raw[(y * width + x) * 3];
            else raw.AsSpan((y * width + x) * 3, 3).CopyTo(source.AsSpan(y * stride + x * 3, 3));
        var image = new ImageView(source, width, height, stride, gray ? ImagePixelFormat.Gray8 : ImagePixelFormat.Rgb24);
        OxrTask kind = reference.GetProperty("source").GetProperty("prompt").GetString()!.Contains("whole page", StringComparison.Ordinal) ? OxrTask.WholePage : OxrTask.Text;
        var request = OxrRequest.CopyFrom(image, kind, 128, reference.GetProperty("min_pixels").GetInt32(), reference.GetProperty("max_pixels").GetInt32());
        Check(request.PixelBytes == width * height * channels, "Snapshot copies padding/tail."); if (poison) Array.Fill(source, (byte)17);
        return request;
    }
    private sealed class Trace : OxrObserver
    {
        private string? _directory;
        private JsonDocument? _manifest;
        public long Values; public int Tensors; public double MaxAbs;
        internal void Set(string? directory)
        { _directory = directory; _manifest?.Dispose(); _manifest = directory is null ? null : JsonDocument.Parse(File.ReadAllBytes(Path.Combine(directory, "reference.json"))); Values = Tensors = 0; MaxAbs = 0; }
        private void Compare(string key, ReadOnlySpan<float> actual, double absolute = 0.002, double relative = 0.0003)
        {
            if (_directory is null) return;
            if (!_manifest!.RootElement.GetProperty("arrays").TryGetProperty(key, out var entry)) return;
            byte[] bytes = File.ReadAllBytes(Path.Combine(_directory, entry.GetProperty("file").GetString()!));
            Check(Convert.ToHexStringLower(SHA256.HashData(bytes)) == entry.GetProperty("sha256").GetString(), "Oracle hash: " + key);
            var expected = MemoryMarshal.Cast<byte, float>(bytes); Check(expected.Length == actual.Length, $"{key} shape {actual.Length} != {expected.Length}.");
            double max = 0;
            for (int i = 0; i < actual.Length; i++)
            {
                double error = Math.Abs((double)actual[i] - expected[i]); max = Math.Max(max, error);
                if (!float.IsFinite(actual[i]) || error > absolute + relative * Math.Abs(expected[i]))
                    throw new InvalidDataException($"{key}[{i}] actual={actual[i]:R} expected={expected[i]:R} abs={error:R} gate={absolute}+{relative}*abs(ref).");
            }
            MaxAbs = Math.Max(MaxAbs, max); Values += actual.Length; Tensors++;
            Console.WriteLine($"TRACE {key} n={actual.Length} max_abs={max:R}");
        }
        public override void Patches(ReadOnlySpan<float> values, int gridHeight, int gridWidth) => Compare("pixel_values", values, 0, 0);
        public override void VisionProjection(ReadOnlySpan<float> values) => Compare("patch_projection", values);
        public override void VisionPosition(ReadOnlySpan<float> values) => Compare("patch_embedding_plus_position", values);
        public override void InputTokenIds(ReadOnlySpan<int> values)
        {
            if (_manifest is null) return;
            int[] expected = _manifest.RootElement.GetProperty("input_ids")[0].EnumerateArray().Select(v => v.GetInt32()).ToArray();
            Check(values.SequenceEqual(expected), "Exact input tokens.");
        }
        public override void VisionHidden(int layer, ReadOnlySpan<float> values) => Compare($"vision_layer_{layer:00}", values);
        public override void VisualProbabilities(ReadOnlySpan<float> values) => Compare("visual_probabilities", values, 0.00002, 0.001);
        public override void VisualEmbeddings(ReadOnlySpan<float> values) => Compare("visual_fused_embedding", values);
        public override void MultimodalEmbeddings(ReadOnlySpan<float> values) => Compare("multimodal_embeddings", values);
        public override void TextHidden(int step, int layer, ReadOnlySpan<float> values) => Compare(step == 0 ? $"text_prefill_hidden_{layer:00}" : $"text_decode_{step}_hidden_{layer:00}", values);
        public override void Logits(int step, ReadOnlySpan<float> values) => Compare(step == 0 ? "text_prefill_logits" : $"text_decode_{step}_logits", values, 0.005, 0.0005);
    }
}
