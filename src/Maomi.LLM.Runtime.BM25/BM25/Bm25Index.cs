using System.Buffers;
using System.Text;

namespace Maomi.LLM.Runtime.BM25;

/// <summary>
/// Thread-safe in-memory BM25 over original text chunks. No model, network or database dependency.
/// Resource limits bound input quantities, not exact managed-heap usage.
/// </summary>
public sealed partial class Bm25Index
{
    // Custom tokenizer callbacks can inspect the index. Stage them outside the index lock.
    // The reader/writer lock blocks new readers once a writer has queued. No callbacks run under it.
    private readonly object _customStagingGate = new();
    private readonly ReaderWriterLockSlim _gate = new();
    // Bound concurrent scoring (and dense scratch) before acquiring read locks.
    // Leaving CPU time for writers and tokenization reduces mixed-load tail latency.
    private readonly SemaphoreSlim _searchSlots = new((Environment.ProcessorCount + 1) / 2);
    private readonly List<Chunk?> _slots = new();
    private readonly Stack<int> _freeSlots = new();
    private readonly Dictionary<string, Entry> _documents = new(StringComparer.Ordinal);
    private readonly Dictionary<string, Dictionary<int, Occurrence>> _postings = new(StringComparer.Ordinal);
    private long _tokenCount;
    private int _chunkCount;
    private int _totalChars;
    private readonly IBm25Tokenizer _tokenizer;
    public string TokenizerConfigurationId { get; }
    public Bm25Options Options { get; }
    public int DocumentCount { get { using var read = new IndexLock(_gate); return _documents.Count; } }
    public int ChunkCount { get { using var read = new IndexLock(_gate); return _chunkCount; } }

    public Bm25Index(Bm25Options? options = null, IBm25Tokenizer? tokenizer = null)
    {
        Options = options ?? new();
        Options.Validate();
        _tokenizer = tokenizer ?? Bm25MultilingualTokenizer.Default;
        TokenizerConfigurationId = _tokenizer.ConfigurationId;
        if (string.IsNullOrWhiteSpace(TokenizerConfigurationId) || TokenizerConfigurationId.Length > 256)
            throw new ArgumentException("Tokenizer configuration ID must contain 1..256 characters.", nameof(tokenizer));
        ValidateUnicode(TokenizerConfigurationId);
    }

    public void AddText(string id, string text, string? source = null, CancellationToken cancellationToken = default) =>
        AddOrUpdate(new(id, text, source), cancellationToken);

    /// <summary>Replace one entire document. Validation/limit/cancellation failures preserve its old version.</summary>
    public void AddOrUpdate(Bm25Document document, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(document);
        ValidateMetadata(document.Id, document.Source);
        ArgumentNullException.ThrowIfNull(document.Text);
        Limit(document.Text.Length > Options.MaxDocumentChars || document.Text.Length > Options.MaxTotalChars, "Document text exceeds the character limit.");
        ValidateUnicode(document.Text);
        cancellationToken.ThrowIfCancellationRequested();
        // Built-in tokenizers are sealed and have no callbacks. Queue writers directly on
        // the index lock so a burst of updates only has to drain the active readers once.
        if (_tokenizer is Bm25RuleTokenizer or Bm25ChineseTokenizer or Bm25MultilingualTokenizer)
        {
            using var write = new IndexLock(_gate, write: true, cancellationToken);
            int available = CheckCapacity(document, out Entry? old);
            var chunks = MakeChunks(document, available, cancellationToken);
            cancellationToken.ThrowIfCancellationRequested();
            Publish(document, old, chunks);
            return;
        }

        // Serialize large staging allocations. A callback may re-enter the index or
        // another thread may remove a document, so recheck limits before publishing.
        lock (_customStagingGate)
        {
            RequireTokenizerConfiguration();
            int available;
            using (new IndexLock(_gate, cancellationToken: cancellationToken))
                available = CheckCapacity(document, out _);
            var chunks = MakeChunks(document, available, cancellationToken);
            using var write = new IndexLock(_gate, write: true, cancellationToken);
            Limit(chunks.Count > CheckCapacity(document, out Entry? old), "Chunk count limit exceeded.");
            cancellationToken.ThrowIfCancellationRequested();
            Publish(document, old, chunks);
        }
    }

    private void Publish(Bm25Document document, Entry? old, List<Chunk> chunks)
    {
        if (old is not null) RemoveCore(old);
        _documents.Add(document.Id, new(document, chunks));
        _totalChars += document.Text.Length;
        foreach (Chunk chunk in chunks)
        {
            _chunkCount++; _tokenCount += chunk.TokenCount;
            if (!_freeSlots.TryPop(out int slot))
            {
                slot = _slots.Count;
                _slots.Add(chunk);
            }
            else _slots[slot] = chunk;
            chunk.Slot = slot;
            foreach (var (term, tf) in chunk.Terms)
            {
                if (!_postings.TryGetValue(term, out var posting)) _postings.Add(term, posting = new());
                posting.Add(slot, new(tf, chunk.TokenCount));
            }
        }
    }

    private int CheckCapacity(Bm25Document document, out Entry? old)
    {
        _documents.TryGetValue(document.Id, out old);
        Limit(old is null && _documents.Count >= Options.MaxDocuments, "Document count limit exceeded.");
        Limit((long)_totalChars - (old?.Document.Text.Length ?? 0) + document.Text.Length > Options.MaxTotalChars, "Total source character limit exceeded.");
        return Options.MaxChunks - _chunkCount + (old?.Chunks.Count ?? 0);
    }

    /// <summary>Imports in enumeration order; successfully imported earlier documents remain on failure.</summary>
    public void AddDocuments(IEnumerable<Bm25Document> documents, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(documents);
        foreach (Bm25Document document in documents)
        {
            cancellationToken.ThrowIfCancellationRequested();
            AddOrUpdate(document, cancellationToken);
        }
    }

    /// <summary>Read UTF-8 plain text (optional UTF-8 BOM). Format extraction belongs to the caller.</summary>
    public void AddFile(string path, string? id = null, CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        string fullPath = Path.GetFullPath(path);
        ValidateMetadata(id ?? fullPath, fullPath);
        cancellationToken.ThrowIfCancellationRequested();
        using var stream = new FileStream(fullPath, FileMode.Open, FileAccess.Read, FileShare.Read);
        Limit(stream.Length > (long)Options.MaxDocumentChars * 4 + 3, "Text file exceeds the byte limit.");
        // Disable BOM-based UTF-16/32 detection: this contract is strict UTF-8.
        using var reader = new StreamReader(stream, new UTF8Encoding(false, true), detectEncodingFromByteOrderMarks: false);
        AddText(id ?? fullPath, ReadText(reader, true, cancellationToken), fullPath, cancellationToken);
    }

    /// <summary>Import caller-extracted text without taking ownership of the reader.</summary>
    public void AddReader(string id, TextReader reader, string? source = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(reader);
        ValidateMetadata(id, source);
        AddText(id, ReadText(reader, false, cancellationToken), source, cancellationToken);
    }

    private string ReadText(TextReader reader, bool stripBom, CancellationToken ct)
    {
        var text = new StringBuilder();
        char[] buffer = new char[4096];
        bool first = true;
        int maxChars = Math.Min(Options.MaxDocumentChars, Options.MaxTotalChars);
        while (true)
        {
            ct.ThrowIfCancellationRequested();
            int read = reader.Read(buffer, 0, (int)Math.Min(buffer.Length, (long)maxChars - text.Length + 1));
            if (read == 0) break;
            int start = first && stripBom && buffer[0] == '\uFEFF' ? 1 : 0;
            first = false;
            Limit((long)text.Length + read - start > maxChars, "Text input exceeds the character limit.");
            text.Append(buffer, start, read - start);
        }
        return text.ToString();
    }

    public bool Remove(string id)
    {
        ArgumentNullException.ThrowIfNull(id);
        using var write = new IndexLock(_gate, write: true);
        if (!_documents.TryGetValue(id, out Entry? entry)) return false;
        RemoveCore(entry);
        return true;
    }

    public void Clear()
    {
        using var write = new IndexLock(_gate, write: true);
        _documents.Clear(); _postings.Clear(); _slots.Clear(); _freeSlots.Clear();
        _tokenCount = 0; _chunkCount = 0; _totalChars = 0;
    }

    /// <summary>OR over distinct query terms. Scores use chunk-level statistics; ties use ordinal ID then offset.</summary>
    public IReadOnlyList<Bm25SearchResult> Search(string query, int topK = 5, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(query);
        if (topK <= 0 || topK > Options.MaxResults) throw new ArgumentOutOfRangeException(nameof(topK));
        Limit(query.Length > Options.MaxQueryChars, "Query exceeds the character limit.");
        ValidateUnicode(query);
        cancellationToken.ThrowIfCancellationRequested();
        var terms = TokenFrequencies(query, cancellationToken);
        _searchSlots.Wait(cancellationToken);
        try { return SearchCore(terms, topK, cancellationToken); }
        finally { _searchSlots.Release(); }
    }

    private IReadOnlyList<Bm25SearchResult> SearchCore(Dictionary<string, int> terms, int topK, CancellationToken cancellationToken)
    {
        using var read = new IndexLock(_gate, cancellationToken: cancellationToken);
        if (_chunkCount == 0 || terms.Count == 0) return Array.Empty<Bm25SearchResult>();

        // Estimate work before renting scratch. Missing and sparse queries must stay cheap
        // even after the index has grown to a large high-water mark.
        long visits = 0;
        int matches = 0;
        foreach (string term in terms.Keys)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (!_postings.TryGetValue(term, out var posting)) continue;
            visits += posting.Count;
            matches++;
        }
        if (matches == 0) return Array.Empty<Bm25SearchResult>();
        var best = new PriorityQueue<byte, Candidate>(WorstFirst);
        double averageLength = (double)_tokenCount / _chunkCount;
        double k1 = Options.K1, b = Options.B;
        Dictionary<int, double>? sparse = matches > 1 && visits < _slots.Count / 1024 ? new((int)visits) : null;
        double[]? scores = matches > 1 && sparse is null ? ArrayPool<double>.Shared.Rent(_slots.Count) : null;
        try
        {
            if (scores is not null) Array.Clear(scores, 0, _slots.Count);
            // Preserve the exact per-chunk summation order across query permutations.
            foreach (string term in terms.Keys.Order(StringComparer.Ordinal))
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (!_postings.TryGetValue(term, out var posting)) continue;
                double idf = Math.Log(1 + (_chunkCount - posting.Count + .5) / (posting.Count + .5));
                foreach (var (slot, occurrence) in posting)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    int tf = occurrence.Frequency;
                    double score = idf * tf * (k1 + 1) /
                        (tf + k1 * (1 - b + b * occurrence.TokenCount / averageLength));
                    if (scores is not null) scores[slot] += score;
                    else if (sparse is not null) sparse[slot] = sparse.GetValueOrDefault(slot) + score;
                    else Offer(slot, score);
                }
            }

            if (scores is not null)
            {
                for (int i = 0; i < _slots.Count; i++)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    if (scores[i] > 0) Offer(i, scores[i]);
                }
            }
            else if (sparse is not null)
            {
                foreach (var (slot, score) in sparse)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    Offer(slot, score);
                }
            }
        }
        finally
        {
            if (scores is not null) ArrayPool<double>.Shared.Return(scores);
        }

        var hits = new Bm25SearchResult[best.Count];
        for (int i = hits.Length - 1; i >= 0; i--)
        {
            cancellationToken.ThrowIfCancellationRequested();
            best.TryDequeue(out _, out var candidate);
            Chunk chunk = candidate.Chunk;
            var doc = chunk.Document;
            hits[i] = new(doc.Id, doc.Source, chunk.Ordinal, chunk.Start, chunk.Length,
                doc.Text.Substring(chunk.Start, chunk.Length), candidate.Score);
        }
        cancellationToken.ThrowIfCancellationRequested();
        return Array.AsReadOnly(hits);

        void Offer(int slot, double score)
        {
            if (best.Count < topK) best.Enqueue(0, new(_slots[slot]!, score));
            else if (best.TryPeek(out _, out var worst) && score >= worst.Score)
                best.EnqueueDequeue(0, new(_slots[slot]!, score));
        }
    }

    private readonly record struct Occurrence(int Frequency, int TokenCount);
    private readonly record struct Candidate(Chunk Chunk, double Score);
    private static readonly IComparer<Candidate> WorstFirst = Comparer<Candidate>.Create(static (x, y) =>
    {
        int order = x.Score.CompareTo(y.Score);
        if (order != 0) return order;
        order = string.CompareOrdinal(y.Chunk.Document.Id, x.Chunk.Document.Id);
        return order != 0 ? order : y.Chunk.Start.CompareTo(x.Chunk.Start);
    });

    private readonly ref struct IndexLock
    {
        private readonly ReaderWriterLockSlim _gate;
        private readonly bool _write;

        internal IndexLock(ReaderWriterLockSlim gate, bool write = false, CancellationToken cancellationToken = default)
        {
            _gate = gate;
            _write = write;
            cancellationToken.ThrowIfCancellationRequested();
            int wait = cancellationToken.CanBeCanceled ? 50 : Timeout.Infinite;
            while (!(write ? gate.TryEnterWriteLock(wait) : gate.TryEnterReadLock(wait)))
                cancellationToken.ThrowIfCancellationRequested();
        }

        public void Dispose()
        {
            if (_write) _gate.ExitWriteLock();
            else _gate.ExitReadLock();
        }
    }

    private List<Chunk> MakeChunks(Bm25Document document, int available, CancellationToken ct)
    {
        var chunks = new List<Chunk>();
        for (int start = 0; start < document.Text.Length;)
        {
            ct.ThrowIfCancellationRequested();
            Limit(chunks.Count >= available, "Chunk count limit exceeded.");
            int end = (int)Math.Min(document.Text.Length, (long)start + Options.ChunkSize);
            if (end < document.Text.Length && char.IsHighSurrogate(document.Text[end - 1])) end--;
            var terms = TokenFrequencies(document.Text[start..end], ct);
            chunks.Add(new(document, chunks.Count, start, end - start, terms));
            if (end == document.Text.Length) break;
            int next = Math.Max(start + 1, end - Options.ChunkOverlap);
            if (char.IsLowSurrogate(document.Text[next])) next++;
            start = next;
        }
        return chunks;
    }

    private void RemoveCore(Entry entry)
    {
        foreach (Chunk chunk in entry.Chunks)
        {
            foreach (var (term, _) in chunk.Terms)
            {
                var posting = _postings[term];
                posting.Remove(chunk.Slot);
                if (posting.Count == 0) _postings.Remove(term);
            }
            _slots[chunk.Slot] = null;
            _freeSlots.Push(chunk.Slot);
            _tokenCount -= chunk.TokenCount; _chunkCount--;
        }
        _totalChars -= entry.Document.Text.Length;
        _documents.Remove(entry.Document.Id);
    }

    private static void ValidateMetadata(string id, string? source)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(id);
        Limit(id.Length > 1024 || (source?.Length ?? 0) > 8192, "Document ID/source exceeds the metadata limit.");
        ValidateUnicode(id);
        if (source is not null) ValidateUnicode(source);
    }

    private static void ValidateUnicode(string text)
    {
        for (int i = 0; i < text.Length; i++)
        {
            if (!char.IsSurrogate(text[i])) continue;
            if (!char.IsHighSurrogate(text[i]) || i + 1 == text.Length || !char.IsLowSurrogate(text[++i]))
                throw new ArgumentException("Text must contain valid Unicode scalar values.", nameof(text));
        }
    }

    private static void Limit(bool exceeded, string message)
    {
        if (exceeded) throw new EngineException(EngineError.InputLimitExceeded, message);
    }

    private Dictionary<string, int> TokenFrequencies(string text, CancellationToken ct)
    {
        RequireTokenizerConfiguration();
        IReadOnlyList<string> tokens = _tokenizer.Tokenize(text, ct)
            ?? throw new ArgumentException("Tokenizer returned null terms.");
        Limit(tokens.Count > Math.Min(2_000_000L, (long)text.Length * 64 + 64), "Tokenizer produced too many terms.");
        var terms = new Dictionary<string, int>(StringComparer.Ordinal);
        for (int i = 0; i < tokens.Count; i++)
        {
            if ((i & 255) == 0) ct.ThrowIfCancellationRequested();
            string token = tokens[i];
            if (string.IsNullOrEmpty(token)) throw new ArgumentException("Tokenizer returned a null/empty term.");
            Limit(token.Length > (long)text.Length * 18 + 64, "Tokenizer produced an excessive term length.");
            ValidateUnicode(token);
            terms[token] = terms.GetValueOrDefault(token) + 1;
        }
        RequireTokenizerConfiguration();
        return terms;
    }

    private void RequireTokenizerConfiguration()
    {
        if (_tokenizer.ConfigurationId != TokenizerConfigurationId)
            throw new InvalidOperationException("Tokenizer configuration changed; build a new BM25 index.");
    }

    private sealed record Entry(Bm25Document Document, List<Chunk> Chunks);
    // Identity is per source chunk, never structural equality over term dictionaries.
    private sealed class Chunk(Bm25Document document, int ordinal, int start, int length, Dictionary<string, int> terms)
    {
        internal Bm25Document Document { get; } = document;
        internal int Ordinal { get; } = ordinal;
        internal int Start { get; } = start;
        internal int Length { get; } = length;
        // Only sequential add/remove passes need the terms after tokenization.
        internal KeyValuePair<string, int>[] Terms { get; } = terms.ToArray();
        internal int TokenCount { get; } = terms.Values.Sum();
        internal int Slot { get; set; }
    }
}
