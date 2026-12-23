using System.Threading.Channels;
using Maomi.LLM.Models;
using Maomi.LLM.Runtime;

namespace Maomi.LLM.Web;

internal sealed class ModelService : BackgroundService
{
    private sealed class Slot(ModelInfo info, Adapter adapter, string root) : IProgress<ModelDownloadProgress>
    {
        public readonly ModelInfo Info = info;
        public readonly Adapter Adapter = adapter;
        public readonly string Marker = Path.Combine(root, "enabled", info.Id);
        public readonly SemaphoreSlim Gate = new(1, 1);
        public volatile ModelStatus Status = new(info.Id, adapter.Task, Path.GetExtension(info.Entry)[1..],
            info.TotalBytes, "missing");
        public object? Handle;
        public CancellationTokenSource? QueueStop;
        public bool HasFiles(string directory) => Info.Files.All(f =>
            new FileInfo(Path.Combine(directory, Info.Id, f.Path)) is { Exists: true } file && file.Length == f.Bytes);

        public void Report(ModelDownloadProgress progress) => Status = Status with { Received = progress.DownloadedBytes };

        public async ValueTask Unload()
        {
            object? handle;
            lock (this)
            {
                QueueStop?.Cancel();
                QueueStop?.Dispose();
                QueueStop = null;
                handle = Handle;
                Handle = null;
            }
            if (handle is IAsyncDisposable asyncOwner) await asyncOwner.DisposeAsync();
            else if (handle is IDisposable owner) owner.Dispose();
        }
    }

    private readonly Dictionary<string, Slot> _slots = new(StringComparer.Ordinal);
    // At most one pending operation per catalog entry, even when a client repeats a request.
    private readonly Channel<(Slot Slot, string Action)> _queue =
        Channel.CreateUnbounded<(Slot, string)>(new() { SingleReader = true });
    private readonly string _models;
    private readonly ILogger<ModelService> _log;

    private readonly DecisionDispatcher _decisions;

    public ModelService(IConfiguration config, ILogger<ModelService> log, DecisionDispatcher decisions)
    {
        _decisions = decisions;
        _log = log;
        var root = Path.GetFullPath(config["MAOMI_DATA"] ?? Path.Combine(AppContext.BaseDirectory, "data"));
        Directory.CreateDirectory(Path.Combine(root, "enabled"));
        _models = Path.Combine(root, "models");
        foreach (var info in ModelCatalog.All.OrderBy(m => m.TotalBytes))
        {
            if (info.Kind != ModelKind.Ready || (decisions.Find(info.Id) ?? Adapter.Find(info.Id)) is not { } adapter) continue;
            var slot = new Slot(info, adapter, root);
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
                slot.QueueStop?.Cancel();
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
                slot.Handle = slot.Adapter.Load(file.EntryPath, stoppingToken);
                if (!File.Exists(slot.Marker)) File.WriteAllText(slot.Marker, slot.Info.Revision);
                lock (slot)
                {
                    if (slot.Handle is LoadedModel) slot.QueueStop = new();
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

    private static IResult InvalidInput() => Results.BadRequest(new ApiError("请检查输入内容、长度和模型支持的参数。"));

    public async Task<IResult> RunDecision<T>(string id, string task, HttpContext context, bool valid,
        Func<DecisionDispatcher, LoadedModel, Task<T>> run)
    {
        if (string.IsNullOrWhiteSpace(id)) return Results.BadRequest();
        if (!_slots.TryGetValue(id, out var slot)) return Results.NotFound();
        if (!slot.Adapter.Supports(task)) return Results.BadRequest();
        if (!valid) return InvalidInput();
        LoadedModel model;
        CancellationToken unloaded;
        lock (slot)
        {
            if (slot.Status.State != "active" || slot.Handle is not LoadedModel loaded || slot.QueueStop is null)
                return Results.Conflict();
            model = loaded;
            unloaded = slot.QueueStop.Token;
        }
        // Waiting holds no session. Once admitted, the runtime lease keeps this
        // exact mapping alive through completion even if disable races with it.
        try { return await _decisions.Run(context, unloaded, () => run(_decisions, model)); }
        catch (Exception ex) when (ex is ArgumentException or InvalidDataException or FormatException or
            EngineException { Code: EngineError.InputLimitExceeded or EngineError.LimitExceeded })
        {
            return InvalidInput();
        }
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
        catch (Exception ex) when (ex is ArgumentException or InvalidDataException or FormatException or
            EngineException { Code: EngineError.InputLimitExceeded or EngineError.LimitExceeded })
        {
            return InvalidInput();
        }
        finally { slot.Gate.Release(); }
    }

    public override async Task StopAsync(CancellationToken cancellationToken)
    {
        _queue.Writer.TryComplete();
        await base.StopAsync(cancellationToken);
        foreach (var slot in _slots.Values)
        {
            await slot.Gate.WaitAsync(cancellationToken);
            try { await slot.Unload(); }
            finally { slot.Gate.Release(); }
        }
    }
}
