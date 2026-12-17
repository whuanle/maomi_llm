using Maomi.LLM.Runtime.Memory;

namespace Maomi.LLM.Runtime.Models.Translation.QingYi;

public sealed record QingYiTranslationOptions
{
    public int BeamSize { get; init; } = 2;
    public int MaxNewTokens { get; init; } = Weights.MaxTarget;
}

/// <summary>Source tokens include the direction and EOS. Generated tokens exclude BOS and EOS.</summary>
public sealed record QingYiTranslationResult(string Text, int SourceTokenCount, int GeneratedTokenCount, bool ReachedTokenLimit);

public static class QingYiTranslationRuntime
{
    public static QingYiTranslator Load(string path, CancellationToken cancellationToken = default) =>
        LoadWithBudget(path, new MemoryBudget(256L << 20, 1), cancellationToken);

    public static QingYiTranslator LoadWithBudget(string path, MemoryBudget budget, CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        ArgumentNullException.ThrowIfNull(budget);
        cancellationToken.ThrowIfCancellationRequested();
        string file = Directory.Exists(path) ? Path.Combine(path, "model.bin") : path;
        // 136 MiB INT8 file, tokenizer and model metadata, bounded reusable activations and two KV histories.
        var reservation = budget.ReserveSession(208L << 20);
        try
        {
            var weights = new Weights(file, cancellationToken);
            cancellationToken.ThrowIfCancellationRequested();
            return new(weights, budget, reservation);
        }
        catch
        {
            reservation.Dispose();
            throw;
        }
    }
}

/// <summary>One reusable CPU workspace. Concurrent calls are serialized. The shared budget belongs to the caller.</summary>
public sealed class QingYiTranslator : IDisposable
{
    private readonly object _gate = new();
    private readonly MemoryBudget _budget;
    private readonly MemoryReservation _reservation;
    private Search? _search;
    private Tokenizer? _tokenizer;

    internal QingYiTranslator(Weights weights, MemoryBudget budget, MemoryReservation reservation)
    {
        _budget = budget;
        _reservation = reservation;
        _search = new Search(weights);
        _tokenizer = weights.Tokenizer;
    }

    public string Translate(string text, string sourceLanguage, string targetLanguage, CancellationToken cancellationToken = default)
    {
        var result = Run(text, sourceLanguage, targetLanguage, cancellationToken: cancellationToken);
        if (result.ReachedTokenLimit)
            throw new EngineException(EngineError.LimitExceeded, "Translation did not finish. Split the input.", "maxNewTokens");
        return result.Text;
    }

    public QingYiTranslationResult Run(string text, string sourceLanguage, string targetLanguage,
        QingYiTranslationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        options ??= new();
        if (options.BeamSize is not (1 or 2)) throw new ArgumentOutOfRangeException(nameof(options.BeamSize));
        if (options.MaxNewTokens is < 1 or > Weights.MaxTarget) throw new ArgumentOutOfRangeException(nameof(options.MaxNewTokens));
        bool toChinese = (sourceLanguage, targetLanguage) switch
        {
            ("en", "zh" or "zh-hans") => true,
            ("zh" or "zh-hans", "en") => false,
            _ => throw new ArgumentException("Expected en to zh or zh to en.")
        };
        QingYiTranslationResult? result = null;
        _budget.CpuScheduler.Execute(ct =>
        {
            lock (_gate)
            {
                ObjectDisposedException.ThrowIf(_search is null, this);
                ct.ThrowIfCancellationRequested();
                var source = _tokenizer!.Encode(text, toChinese, ct);
                result = _search.Run(source, options, ct);
            }
        }, cancellationToken);
        return result!;
    }

    public void Dispose()
    {
        lock (_gate)
        {
            _search = null;
            _tokenizer = null;
            _reservation.Dispose();
        }
    }
}
