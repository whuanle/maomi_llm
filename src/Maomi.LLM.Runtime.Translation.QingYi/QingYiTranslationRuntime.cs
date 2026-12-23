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
        LoadWithBudget(path, new MemoryBudget(404L << 20, 8, Math.Min(4, Environment.ProcessorCount)), cancellationToken);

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

/// <summary>Shares immutable weights across four workers. Each batch worker may use a second decoder lane.</summary>
public sealed class QingYiTranslator : IDisposable
{
    private readonly object _gate = new();
    private readonly MemoryBudget _budget;
    private readonly MemoryReservation _reservation;
    private readonly Stack<Search> _idle = new(4);
    private readonly List<MemoryReservation> _extra = new(7);
    private Weights? _weights;
    private int _active, _counting;

    internal QingYiTranslator(Weights weights, MemoryBudget budget, MemoryReservation reservation)
    {
        _budget = budget;
        _reservation = reservation;
        _weights = weights;
        _idle.Push(new Search(weights, new Linear.Workers(budget.CpuScheduler)));
    }

    public string Translate(string text, string sourceLanguage, string targetLanguage, CancellationToken cancellationToken = default)
    {
        var result = Run(text, sourceLanguage, targetLanguage, cancellationToken: cancellationToken);
        if (result.ReachedTokenLimit)
            throw new EngineException(EngineError.LimitExceeded, "Translation did not finish. Split the input.", "maxNewTokens");
        return result.Text;
    }

    /// <summary>Counts source tokens including the direction and EOS, using the loaded model's tokenizer.
    /// Throws InputLimitExceeded for sources outside the model's input budget.</summary>
    public int CountInputTokens(string text, string sourceLanguage, string targetLanguage,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        bool toChinese = ToChinese(sourceLanguage, targetLanguage);
        int count = 0;
        _budget.CpuScheduler.Execute(ct =>
        {
            Tokenizer tokenizer;
            lock (_gate)
            {
                ObjectDisposedException.ThrowIf(_weights is null, this);
                tokenizer = _weights.Tokenizer;
                _counting++;
            }
            try { count = tokenizer.Encode(text, toChinese, ct).Length; }
            finally
            {
                lock (_gate)
                {
                    _counting--;
                    Monitor.PulseAll(_gate);
                }
            }
        }, cancellationToken);
        return count;
    }

    private static bool ToChinese(string sourceLanguage, string targetLanguage) =>
        (sourceLanguage, targetLanguage) switch
        {
            ("en", "zh" or "zh-hans") => true,
            ("zh" or "zh-hans", "en") => false,
            _ => throw new ArgumentException("Expected en to zh or zh to en.")
        };

    public QingYiTranslationResult Run(string text, string sourceLanguage, string targetLanguage,
        QingYiTranslationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        options = Validate(options);
        bool toChinese = ToChinese(sourceLanguage, targetLanguage);
        QingYiTranslationResult? result = null;
        _budget.CpuScheduler.Execute(ct =>
        {
            var search = Rent(ct);
            try
            {
                var source = search.Tokenizer.Encode(text, toChinese, ct);
                result = search.Run(source, options, ct);
            }
            finally { Return(search); }
        }, cancellationToken);
        return result!;
    }

    /// <summary>Translates sentences in order with two independent decoder lanes. Replaces each
    /// finished sentence immediately. A tight memory budget falls back to one lane.</summary>
    public IReadOnlyList<QingYiTranslationResult> RunBatch(IReadOnlyList<string> inputs,
        string sourceLanguage, string targetLanguage, QingYiTranslationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(inputs);
        cancellationToken.ThrowIfCancellationRequested();
        bool toChinese = ToChinese(sourceLanguage, targetLanguage);
        options = Validate(options);
        string[] texts = inputs.ToArray();
        if (texts.Length == 0) throw new ArgumentException("At least one sentence is required.", nameof(inputs));
        foreach (var text in texts) ArgumentException.ThrowIfNullOrWhiteSpace(text, nameof(inputs));
        var output = new QingYiTranslationResult[texts.Length];
        _budget.CpuScheduler.Execute(ct =>
        {
            var search = Rent(ct);
            try
            {
                if (texts.Length > 1 && search.Batch is null) TryEnableBatch(search);
                if (search.Batch is { } batch)
                    batch.Run(texts, toChinese, options, output, ct);
                else
                    for (int i = 0; i < texts.Length; i++)
                        output[i] = search.Run(search.Tokenizer.Encode(texts[i], toChinese, ct), options, ct);
            }
            finally { Return(search); }
        }, cancellationToken);
        return output;
    }

    private static QingYiTranslationOptions Validate(QingYiTranslationOptions? options)
    {
        options ??= new();
        if (options.BeamSize is not (1 or 2)) throw new ArgumentOutOfRangeException(nameof(options.BeamSize));
        if (options.MaxNewTokens is < 1 or > Weights.MaxTarget) throw new ArgumentOutOfRangeException(nameof(options.MaxNewTokens));
        return options;
    }

    private void TryEnableBatch(Search search)
    {
        MemoryReservation slot;
        try { slot = _budget.ReserveSession(28L << 20); }
        catch (EngineException ex) when (ex.Code == EngineError.BudgetExceeded) { return; }
        try
        {
            search.EnableBatch();
            lock (_gate) _extra.Add(slot);
        }
        catch { slot.Dispose(); throw; }
    }

    private void Return(Search search)
    {
        lock (_gate)
        {
            if (_weights is not null) _idle.Push(search);
            _active--;
            Monitor.PulseAll(_gate);
        }
    }

    private Search Rent(CancellationToken ct)
    {
        using var wake = ct.UnsafeRegister(static state =>
        {
            var gate = (object)state!;
            lock (gate) Monitor.PulseAll(gate);
        }, _gate);
        lock (_gate)
        {
            while (true)
            {
                ObjectDisposedException.ThrowIf(_weights is null, this);
                ct.ThrowIfCancellationRequested();
                if (_idle.TryPop(out var ready))
                {
                    _active++;
                    return ready;
                }
                if (_active < 4)
                {
                    // A private encoder arena, decoder KV, both beams and tokenization scratch.
                    // A tight caller budget retains serialized execution on the existing arena.
                    MemoryReservation? slot = null;
                    try { slot = _budget.ReserveSession(28L << 20); }
                    catch (EngineException ex) when (ex.Code == EngineError.BudgetExceeded) { }
                    if (slot is not null)
                    {
                        try
                        {
                            var search = new Search(_weights, new Linear.Workers(_budget.CpuScheduler));
                            _extra.Add(slot);
                            _active++;
                            return search;
                        }
                        catch { slot.Dispose(); throw; }
                    }
                }
                Monitor.Wait(_gate);
            }
        }
    }

    public void Dispose()
    {
        lock (_gate)
        {
            _weights = null;
            _idle.Clear();
            Monitor.PulseAll(_gate);
            while (_active != 0 || _counting != 0) Monitor.Wait(_gate);
            foreach (var slot in _extra) slot.Dispose();
            _extra.Clear();
            _reservation.Dispose();
        }
    }
}
