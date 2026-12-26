using System.Collections.Concurrent;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Models.Embedding.Bert;
using Maomi.LLM.Runtime.Models.Embedding.Bge;
using Maomi.LLM.Runtime.Models.Embedding.E5;
using Maomi.LLM.Runtime.Models.Embedding.Granite;
using Maomi.LLM.Runtime.Models.Embedding.Gte;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;
using Maomi.LLM.Runtime.Models.Embedding.MiniLM;
using Maomi.LLM.Runtime.Models.Embedding.MpNet;
using Maomi.LLM.Runtime.Models.Embedding.MultilingualE5;
using Maomi.LLM.Runtime.Models.Embedding.MultilingualMiniLM;
using Maomi.LLM.Runtime.Models.Embedding.Nomic;

namespace Maomi.LLM.Web;

internal sealed partial class EmbeddingDispatcher
{
    // A loader only accepts its own family. All loaders use the same CPU and byte limits.
    public Adapter? Find(string id) => id switch
    {
        "bge-small-en-v1.5" or "bge-small-zh-v1.5" =>
            Bind(id, _packed ? BgeEmbeddingRuntime.PackedAdapter : BgeEmbeddingRuntime.Adapter, 512),
        "e5-small-v2" => Bind(id, _packed ? E5EmbeddingRuntime.PackedAdapter : E5EmbeddingRuntime.Adapter, 512),
        "gte-small" => Bind(id, _packed ? GteEmbeddingRuntime.PackedAdapter : GteEmbeddingRuntime.Adapter, 512),
        "minilm-l6-v2" => Bind(id, _packed ? MiniLmEmbeddingRuntime.PackedAdapter : MiniLmEmbeddingRuntime.Adapter, 256),
        "all-mpnet-base-v2" => Bind(id, MpNetEmbeddingRuntime.Adapter),
        "granite-embedding-small-english-r2" => Bind(id, GraniteEmbeddingRuntime.Adapter),
        "multilingual-e5-small" => Bind(id, MultilingualE5EmbeddingRuntime.Adapter),
        "nomic-embed-text-v1.5" => Bind(id, NomicEmbeddingRuntime.Adapter),
        "paraphrase-multilingual-MiniLM-L12-v2" => Bind(id, MultilingualMiniLMEmbeddingRuntime.Adapter),
        "jevembed-kalm-mini" => Bind(id, JevEmbedRuntime.Qwen2Adapter, _jevBatchTokens),
        "jevembed-qwen3-0.6b" => Bind(id, JevEmbedRuntime.Qwen3Adapter, _jevBatchTokens),
        _ => null
    };

    private Adapter Bind(string id, ModelAdapter adapter, int batchTokens = 0)
    {
        var loader = new ModelLoader(new()
        {
            MaxControlledBytes = _budget.CapacityBytes,
            MaxSessions = _budget.SessionCapacity,
            MaxCpuConcurrency = _budget.CpuScheduler.MaxConcurrency,
            CpuKernels = new() { AllowFp32Accumulation = _packed }
        }, _budget, new ModelAdapterRegistry(adapter));
        return new("embeddings", (path, token) =>
            new EmbeddingHost(id, loader.Load(path, token), Workers, batchTokens, _projectionThreads));
    }
}

// One mapping per generation. Core sessions hold lightweight leases and rent
// exclusive runtime scratch. JevEmbed owns its arena, so pool its sessions.
internal sealed class EmbeddingHost(string id, LoadedModel model, int workers, int batchTokens, int projectionThreads)
    : IAsyncDisposable
{
    private InferenceRuntime? _runtime;
    private readonly object _start = new();
    private InferenceRuntime Runtime
    {
        get
        {
            // Memory pressure during first use must leave initialization retryable.
            lock (_start)
                return _runtime ??= model.CreateInferenceRuntime(new()
                {
                    WorkerCount = workers, MaxSessions = workers, MaxQueuedTasks = 0, MaxTerminalRecords = 0,
                    UseDedicatedWorkers = true, MaxWorkspaceBytes = 128 << 20
                });
        }
    }

    private readonly ConcurrentStack<JevEmbedSession> _jev = new();
    private readonly BertEmbeddingOptions _bert = new() { MaxProjectionThreads = projectionThreads };
    internal int BatchTokens => batchTokens;

    internal async Task<IReadOnlyList<EmbeddingResult>> Execute(string[] inputs, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        if (IsJevEmbed(id))
        {
            if (!_jev.TryPop(out var worker)) worker = model.CreateJevEmbedSession();
            try { return inputs.Length == 1 ? [worker.Run(inputs[0], ct)] : worker.RunBatch(inputs, ct); }
            finally { _jev.Push(worker); }
        }

        var runtime = Runtime;
        if (inputs.Length == 1)
        {
            await using var session = id switch
            {
                "bge-small-en-v1.5" or "bge-small-zh-v1.5" => runtime.CreateBgeEmbeddingSession(model, _bert),
                "e5-small-v2" => runtime.CreateE5EmbeddingSession(model, _bert),
                "gte-small" => runtime.CreateGteEmbeddingSession(model, _bert),
                "minilm-l6-v2" => runtime.CreateMiniLmEmbeddingSession(model),
                "all-mpnet-base-v2" => runtime.CreateMpNetEmbeddingSession(model),
                "granite-embedding-small-english-r2" => runtime.CreateGraniteEmbeddingSession(model),
                "multilingual-e5-small" => runtime.CreateMultilingualE5EmbeddingSession(model),
                "nomic-embed-text-v1.5" => runtime.CreateNomicEmbeddingSession(model),
                "paraphrase-multilingual-MiniLM-L12-v2" => runtime.CreateMultilingualMiniLMEmbeddingSession(model),
                _ => throw new InvalidOperationException("Unregistered embedding model.")
            };
            return [await Complete(session.Submit(inputs[0], cancellationToken: ct), ct)];
        }

        if (id == "minilm-l6-v2")
        {
            await using var session = runtime.CreateMiniLmBatchSession(model);
            return await Complete(session.Submit(new MiniLmBatch(inputs), cancellationToken: ct), ct);
        }

        await using var batch = id switch
        {
            "bge-small-en-v1.5" or "bge-small-zh-v1.5" => runtime.CreateBgeBatchSession(model, _bert),
            "e5-small-v2" => runtime.CreateE5BatchSession(model, _bert),
            "gte-small" => runtime.CreateGteBatchSession(model, _bert),
            _ => throw new InvalidOperationException("This embedding model does not support batching.")
        };
        return await Complete(batch.Submit(new BertBatch(inputs), cancellationToken: ct), ct);
    }

    internal static bool IsJevEmbed(string modelId) => modelId is "jevembed-kalm-mini" or "jevembed-qwen3-0.6b";

    private static async Task<T> Complete<T>(InferenceTask<T> task, CancellationToken ct)
    {
        var result = await task.Completion;
        ct.ThrowIfCancellationRequested();
        if (result.Status == InferenceTaskStatus.Completed && result.Output is not null) return result.Output;
        if (result.Error?.Reason == InferenceFailureReason.ResourceLimit)
            throw new EngineException(EngineError.BudgetExceeded, result.Error.Message, "inference");
        throw InferenceCompatibility.CreateException(result.Error);
    }

    public async ValueTask DisposeAsync()
    {
        // ModelService drains all slot permits before calling this.
        try
        {
            while (_jev.TryPop(out var worker)) worker.Dispose();
            if (_runtime != null) await _runtime.DisposeAsync();
        }
        finally { model.Dispose(); }
    }
}
