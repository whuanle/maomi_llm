using System.Threading.Channels;
using Maomi.LLM.Models;
using Maomi.LLM.Runtime;

namespace Maomi.LLM.Web;

internal sealed partial class ModelService : BackgroundService
{
    private sealed class Slot(ModelInfo info, Adapter adapter, string root, int parallelism) : IProgress<ModelDownloadProgress>
    {
        public readonly ModelInfo Info = info;
        public readonly Adapter Adapter = adapter;
        public readonly string Marker = Path.Combine(root, "enabled", info.Id);
        public readonly int Parallelism = parallelism;
        public readonly SemaphoreSlim Gate = new(parallelism, parallelism);
        public volatile ModelStatus Status = new(info.Id, adapter.Task, Path.GetExtension(info.Entry)[1..],
            info.TotalBytes, "missing");
        public object? Handle;
        // A fresh generation on each enable prevents queued requests from
        // being forwarded to a newly loaded model after a disable.
        public CancellationTokenSource? Waiting;
        public bool HasFiles(string directory) => Info.Files.All(f =>
            new FileInfo(Path.Combine(directory, Info.Id, f.Path)) is { Exists: true } file && file.Length == f.Bytes);

        public void Report(ModelDownloadProgress progress) => Status = Status with { Received = progress.DownloadedBytes };

        public async ValueTask Unload()
        {
            lock (this)
            {
                Waiting?.Cancel();
                Waiting?.Dispose();
                Waiting = null;
            }
            // The lifecycle caller holds one permit. All pending requests were
            // cancelled above. Drain in-flight leases before releasing the model.
            for (int i = 1; i < Parallelism; i++) await Gate.WaitAsync();
            try
            {
                var handle = Handle;
                Handle = null;
                if (handle is IAsyncDisposable asyncOwner) await asyncOwner.DisposeAsync();
                else if (handle is IDisposable owner) owner.Dispose();
            }
            finally
            {
                if (Parallelism > 1) Gate.Release(Parallelism - 1);
            }
        }
    }

    private readonly Dictionary<string, Slot> _slots = new(StringComparer.Ordinal);
    // At most one pending operation per catalog entry, even when a client repeats a request.
    private readonly Channel<(Slot Slot, string Action)> _queue =
        Channel.CreateUnbounded<(Slot, string)>(new() { SingleReader = true });
    private readonly string _models;
    private readonly OcrDispatcher _ocr;
    private readonly ILogger<ModelService> _log;

    private readonly DecisionDispatcher _decisions;
    private readonly EmbeddingDispatcher _embeddings;

    public ModelService(IConfiguration config, ILogger<ModelService> log, DecisionDispatcher decisions,
        EmbeddingDispatcher embeddings)
    {
        _embeddings = embeddings;
        _decisions = decisions;
        _log = log;
        _ocr = new(config);
        _translationCapacity = ReadLimit(config, "MAOMI_TRANSLATION_QUEUE", 32, 0, 256);
        _translationTimeout = ReadLimit(config, "MAOMI_TRANSLATION_QUEUE_MS", 30000, 1, 600000);
        _translationBatchSize = ReadLimit(config, "MAOMI_TRANSLATION_BATCH", 3, 1, 3);
        int continuousSize = ReadLimit(config, "MAOMI_INDEX_TRANSLATE_CONTINUOUS", 0, 0, 1) == 1
            ? _translationBatchSize : 0;
        var root = Path.GetFullPath(config["MAOMI_DATA"] ?? Path.Combine(AppContext.BaseDirectory, "data"));
        Directory.CreateDirectory(Path.Combine(root, "enabled"));
        _models = Path.Combine(root, "models");
        foreach (var info in ModelCatalog.All.OrderBy(m => m.TotalBytes))
        {
            if (info.Kind != ModelKind.Ready || (decisions.Find(info.Id) ?? embeddings.Find(info.Id) ?? Adapter.Find(info.Id, continuousSize)) is not { } adapter) continue;
            var parallelism = info.Id switch
            {
                "pp-ocrv6-tiny-det-onnx" => _ocr.TinySessions,
                "qingyi-mt-140m" or "small100" => _translationCores,
                _ when adapter.Task == "embeddings" => embeddings.Workers,
                _ => 1
            };
            var slot = new Slot(info, adapter, root, parallelism);
            _slots.Add(info.Id, slot);
            bool enabled = File.Exists(slot.Marker);
            bool present = slot.HasFiles(_models);
            slot.Status = slot.Status with { AutoStart = enabled, State = present ? "local" : "missing",
                Received = present ? info.TotalBytes : 0 };
            if (enabled) Enqueue(info.Id, "enable");
        }
    }

    public ModelStatus[] List(bool activeOnly) => _slots.Values.Select(s => s.Status)
        .Where(s => !activeOnly || s.State == "active").ToArray();

    public IResult Enqueue(string id, string action)
    {
        if (!_slots.TryGetValue(id, out var slot) || action is not ("download" or "enable" or "disable"))
            return Results.NotFound();
        lock (slot)
        {
            var state = slot.Status;
            if (state.State is "queued" or "loading" or "downloading" or "unloading" ||
                (state.State == "active" && action != "disable") ||
                (action == "disable" && !state.AutoStart) || (action == "download" && state.AutoStart))
                return Results.Conflict();
            // A queued download can take minutes. Persist the revocation before acknowledging it.
            if (action == "disable")
            {
                File.Delete(slot.Marker);
                slot.Waiting?.Cancel();
            }
            slot.Status = state with { State = action == "disable" ? "unloading" : "queued", Error = null,
                AutoStart = action != "disable" && state.AutoStart };
            if (!_queue.Writer.TryWrite((slot, action))) return Results.StatusCode(503);
            return Results.StatusCode(StatusCodes.Status202Accepted);
        }
    }

    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        using var downloader = new ModelDownloader();
        await foreach (var (slot, action) in _queue.Reader.ReadAllAsync(stoppingToken))
        {
            await slot.Gate.WaitAsync(stoppingToken);
            try
            {
                if (action == "disable")
                {
                    await slot.Unload();
                    slot.Status = slot.Status with { State = slot.HasFiles(_models) ? "local" : "missing" };
                    continue;
                }

                slot.Status = slot.Status with { State = "downloading", Received = 0 };
                var file = await downloader.DownloadAsync(slot.Info.Id, _models, slot, stoppingToken);
                if (action == "download")
                {
                    slot.Status = slot.Status with { State = "local" };
                    continue;
                }

                slot.Status = slot.Status with { State = "loading" };
                slot.Handle = slot.Info.Id == "pp-ocrv6-tiny-det-onnx" && (slot.Parallelism > 1 || _ocr.ReuseTinyRgb)
                    ? new TinyDetectors(file.EntryPath, slot.Parallelism, _ocr.ReuseTinyRgb, stoppingToken)
                    : slot.Adapter.Load(file.EntryPath, stoppingToken);
                if (!File.Exists(slot.Marker)) File.WriteAllText(slot.Marker, slot.Info.Revision);
                lock (slot)
                {
                    if (slot.Handle is LoadedModel or EmbeddingHost || slot.Adapter.Task == "translations" || slot.Info.Id.StartsWith("pp-ocr", StringComparison.Ordinal))
                        slot.Waiting = new();
                    slot.Status = slot.Status with { State = "active", AutoStart = true };
                }
            }
            catch (OperationCanceledException) when (stoppingToken.IsCancellationRequested) { return; }
            catch (Exception ex)
            {
                await slot.Unload();
                _log.LogError(ex, "Model {Id}: {Action} failed", slot.Info.Id, action);
                var message = ex switch
                {
                    HttpRequestException => $"下载失败，请检查模型源连接和 HTTPS_PROXY 设置。{ex.GetBaseException().Message}",
                    OperationCanceledException => "下载超时，重试时会继续下载。",
                    _ => ex.Message
                };
                slot.Status = slot.Status with { State = "failed", Error = message, AutoStart = File.Exists(slot.Marker) };
            }
            finally { slot.Gate.Release(); }
        }
    }

    public Task<IResult> RunOcr<T>(string id, string task, HttpContext context, Func<object, bool, T> run)
    {
        if (string.IsNullOrWhiteSpace(id) || !id.StartsWith("pp-ocr", StringComparison.Ordinal))
            return Run(id, task, context.RequestAborted, m => run(m, false));
        if (!_slots.TryGetValue(id, out var slot)) return Task.FromResult(Results.NotFound());
        if (!slot.Adapter.Supports(task)) return Task.FromResult(Results.BadRequest());
        CancellationToken unloaded;
        lock (slot)
        {
            if (slot.Status.State != "active" || slot.Waiting is null) return Task.FromResult(Results.Conflict());
            unloaded = slot.Waiting.Token;
        }
        return _ocr.Run(context, slot.Gate, unloaded, task == "ocr/detect" && slot.Parallelism == 1,
            () => Execute(slot.Parallelism > 1), slot.Parallelism > 1 ? () => Execute(false) : null);

        IResult Execute(bool singleThread)
        {
            if (slot.Status.State != "active" || slot.Handle is null) return Results.Conflict();
            try { return Results.Ok(slot.Handle is TinyDetectors pool ? pool.Run(run, singleThread) : run(slot.Handle, false)); }
            catch (Exception ex) when (InvalidInput(ex)) { return BadInput(); }
        }
    }

    private static bool InvalidInput(Exception ex) => ex is ArgumentException or InvalidDataException or
        FormatException or EngineException { Code: EngineError.InputLimitExceeded or EngineError.LimitExceeded };

    private static IResult BadInput() => Results.BadRequest(new ApiError("请检查输入内容、长度和模型支持的参数。"));

    public async Task<IResult> Embed(EmbedRequest request, HttpContext context, bool valid)
    {
        if (string.IsNullOrWhiteSpace(request.Model)) return Results.BadRequest();
        if (!_slots.TryGetValue(request.Model, out var slot)) return Results.NotFound();
        if (!slot.Adapter.Supports("embeddings")) return Results.BadRequest();
        CancellationToken generation;
        EmbeddingHost host;
        lock (slot)
        {
            if (slot.Status.State != "active" || slot.Handle is not EmbeddingHost active || slot.Waiting is null)
                return Results.Conflict();
            if (!valid) return BadInput();
            generation = slot.Waiting.Token;
            host = active;
        }

        try { return await _embeddings.Run(request, context, generation, slot.Gate, host.BatchTokens, host.Execute); }
        catch (Exception ex) when (InvalidInput(ex)) { return BadInput(); }
    }

    public async Task<IResult> RunDecision<T>(string id, string task, HttpContext context, bool valid,
        Func<DecisionDispatcher, LoadedModel, Task<T>> run)
    {
        if (string.IsNullOrWhiteSpace(id)) return Results.BadRequest();
        if (!_slots.TryGetValue(id, out var slot)) return Results.NotFound();
        if (!slot.Adapter.Supports(task)) return Results.BadRequest();
        if (!valid) return BadInput();
        LoadedModel model;
        CancellationToken unloaded;
        lock (slot)
        {
            if (slot.Status.State != "active" || slot.Handle is not LoadedModel loaded || slot.Waiting is null)
                return Results.Conflict();
            model = loaded;
            unloaded = slot.Waiting.Token;
        }
        // Waiting holds no session. Once admitted, the runtime lease keeps this
        // exact mapping alive through completion even if disable races with it.
        try { return await _decisions.Run(context, unloaded, () => run(_decisions, model)); }
        catch (Exception ex) when (InvalidInput(ex)) { return BadInput(); }
    }

    public Task<IResult> Run<T>(string id, string task, CancellationToken token, Func<object, T> run) =>
        RunAsync(id, task, token, model => ValueTask.FromResult(run(model)));

    public async Task<IResult> RunAsync<T>(string id, string task, CancellationToken token, Func<object, ValueTask<T>> run)
    {
        if (string.IsNullOrWhiteSpace(id)) return Results.BadRequest();
        if (!_slots.TryGetValue(id, out var slot)) return Results.NotFound();
        if (!slot.Adapter.Supports(task)) return Results.BadRequest();
        if (slot.Status.State != "active") return Results.Conflict();
        if (!await slot.Gate.WaitAsync(0, token)) return Results.StatusCode(429);
        try
        {
            if (slot.Status.State != "active" || slot.Handle is null) return Results.Conflict();
            return Results.Ok(await run(slot.Handle));
        }
        catch (Exception ex) when (InvalidInput(ex)) { return BadInput(); }
        finally { slot.Gate.Release(); }
    }

    public override async Task StopAsync(CancellationToken cancellationToken)
    {
        _queue.Writer.TryComplete();
        foreach (var slot in _slots.Values)
            lock (slot) slot.Waiting?.Cancel();
        await base.StopAsync(cancellationToken);
        foreach (var slot in _slots.Values)
        {
            await slot.Gate.WaitAsync(cancellationToken);
            try { await slot.Unload(); }
            finally { slot.Gate.Release(); }
        }
    }

    public override void Dispose()
    {
        _ocr.Dispose();
        base.Dispose();
    }
}
