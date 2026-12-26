using System.Buffers;

namespace Maomi.LLM.Runtime.BM25;

public sealed partial class Bm25Index
{
    /// <summary>
    /// Capture the current documents for concurrent search. Updates to this index are not reflected
    /// in the snapshot. Build a new snapshot to refresh it. The tokenizer is shared and must be immutable.
    /// </summary>
    public SearchSnapshot CreateSearchSnapshot(CancellationToken cancellationToken = default) =>
        new(this, cancellationToken);

    /// <summary>An immutable point-in-time search index with precomputed BM25 contributions.</summary>
    public sealed class SearchSnapshot
    {
        // A fresh analyzer reuses validation and tokenizer behavior without retaining the live index.
        private readonly Bm25Index _analyzer;
        private readonly Dictionary<string, Posting> _postings = new(StringComparer.Ordinal);
        private readonly Location[] _chunks;
        public int DocumentCount { get; }
        public int ChunkCount => _chunks.Length;

        internal SearchSnapshot(Bm25Index source, CancellationToken ct)
        {
            ct.ThrowIfCancellationRequested();
            source.RequireTokenizerConfiguration();
            _analyzer = new(source.Options, source._tokenizer);
            Entry[] entries;
            int count;
            long tokens;
            lock (source._gate)
            {
                ct.ThrowIfCancellationRequested();
                // Replacement and removal never edit an existing entry's terms or source.
                // Mutable scratch fields (Score/Next) are never accessed here.
                entries = source._documents.Values.ToArray();
                count = source._chunkCount;
                tokens = source._tokenCount;
            }

            DocumentCount = entries.Length;
            _chunks = new Location[count];
            Array.Sort(entries, static (x, y) => string.CompareOrdinal(x.Document.Id, y.Document.Id));
            foreach (var entry in entries)
            {
                ct.ThrowIfCancellationRequested();
                foreach (var chunk in entry.Chunks)
                {
                    foreach (string term in chunk.Terms.Keys)
                    {
                        ct.ThrowIfCancellationRequested();
                        if (!_postings.TryGetValue(term, out var posting))
                            _postings.Add(term, posting = new());
                        posting.Count++;
                    }
                }
            }
            foreach (var posting in _postings.Values)
            {
                ct.ThrowIfCancellationRequested();
                int df = posting.Count;
                posting.Idf = Math.Log(1 + (count - df + .5) / (df + .5));
                posting.Slots = new int[df];
                posting.Scores = new double[df];
                posting.Count = 0;
            }

            double average = count == 0 ? 0 : (double)tokens / count;
            double k1 = source.Options.K1, b = source.Options.B;
            int slot = 0;
            foreach (var entry in entries)
            {
                ct.ThrowIfCancellationRequested();
                foreach (var chunk in entry.Chunks)
                {
                    _chunks[slot] = new(entry.Document, chunk.Ordinal, chunk.Start, chunk.Length);
                    foreach (var (term, tf) in chunk.Terms)
                    {
                        ct.ThrowIfCancellationRequested();
                        Posting p = _postings[term];
                        int i = p.Count++;
                        p.Slots[i] = slot;
                        p.Scores[i] = p.Idf * tf * (k1 + 1) /
                            (tf + k1 * (1 - b + b * chunk.TokenCount / average));
                    }
                    slot++;
                }
            }
            source.RequireTokenizerConfiguration();
            ct.ThrowIfCancellationRequested();
        }

        /// <summary>Search this version using the same query, ranking and result ownership rules as Bm25Index.Search.</summary>
        public IReadOnlyList<Bm25SearchResult> Search(string query, int topK = 5, CancellationToken cancellationToken = default)
        {
            ArgumentNullException.ThrowIfNull(query);
            if (topK <= 0 || topK > _analyzer.Options.MaxResults) throw new ArgumentOutOfRangeException(nameof(topK));
            Limit(query.Length > _analyzer.Options.MaxQueryChars, "Query exceeds the character limit.");
            ValidateUnicode(query);
            cancellationToken.ThrowIfCancellationRequested();
            var terms = _analyzer.TokenFrequencies(query, cancellationToken);
            var matches = new List<Posting>();
            foreach (string term in terms.Keys.Order(StringComparer.Ordinal))
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (_postings.TryGetValue(term, out var posting)) matches.Add(posting);
            }
            cancellationToken.ThrowIfCancellationRequested();
            if (matches.Count == 0) return Array.Empty<Bm25SearchResult>();

            var best = new PriorityQueue<int, (double Score, int ReverseSlot)>();
            double cutoff = 0;
            // Slots follow ordinal document ID then offset. Visit each matched slot once,
            // in increasing order, so an equal score can never displace a previous hit.
            if (matches.Count == 1)
            {
                var p = matches[0];
                for (int i = 0; i < p.Count; i++)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    if (p.Scores[i] > cutoff) Offer(p.Slots[i], p.Scores[i]);
                }
            }
            else if (matches.Count == 2)
            {
                Posting a = matches[0], b = matches[1];
                int i = 0, j = 0;
                while (i < a.Count || j < b.Count)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    int x = i < a.Count ? a.Slots[i] : int.MaxValue;
                    int y = j < b.Count ? b.Slots[j] : int.MaxValue;
                    int slot = Math.Min(x, y);
                    double score = x == slot ? a.Scores[i++] : 0;
                    if (y == slot) score += b.Scores[j++];
                    if (score > cutoff) Offer(slot, score);
                }
            }
            else if (IsSparse(matches))
            {
                // A rare multi-term lookup should not scan the entire corpus. Accumulate
                // in term order and rank in slot order to preserve both sums and ties.
                var scores = new Dictionary<int, double>();
                foreach (Posting p in matches)
                {
                    for (int i = 0; i < p.Count; i++)
                    {
                        cancellationToken.ThrowIfCancellationRequested();
                        int slot = p.Slots[i];
                        scores[slot] = scores.GetValueOrDefault(slot) + p.Scores[i];
                    }
                }
                foreach (int slot in scores.Keys.Order())
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    if (scores[slot] > cutoff) Offer(slot, scores[slot]);
                }
            }
            else
            {
                double[] scores = ArrayPool<double>.Shared.Rent(ChunkCount);
                try
                {
                    Array.Clear(scores, 0, ChunkCount);
                    foreach (Posting p in matches)
                    {
                        for (int i = 0; i < p.Count; i++)
                        {
                            cancellationToken.ThrowIfCancellationRequested();
                            scores[p.Slots[i]] += p.Scores[i];
                        }
                    }
                    for (int slot = 0; slot < ChunkCount; slot++)
                    {
                        cancellationToken.ThrowIfCancellationRequested();
                        if (scores[slot] > cutoff) Offer(slot, scores[slot]);
                    }
                }
                finally { ArrayPool<double>.Shared.Return(scores); }
            }

            var hits = new Bm25SearchResult[best.Count];
            for (int i = hits.Length - 1; i >= 0; i--)
            {
                cancellationToken.ThrowIfCancellationRequested();
                best.TryDequeue(out int slot, out var priority);
                var c = _chunks[slot];
                var d = c.Document;
                hits[i] = new(d.Id, d.Source, c.Ordinal, c.Start, c.Length,
                    d.Text.Substring(c.Start, c.Length), priority.Score);
            }
            cancellationToken.ThrowIfCancellationRequested();
            return Array.AsReadOnly(hits);

            void Offer(int slot, double score)
            {
                if (best.Count < topK) best.Enqueue(slot, (score, -slot));
                else best.DequeueEnqueue(slot, (score, -slot));
                if (best.Count == topK && best.TryPeek(out _, out var worst)) cutoff = worst.Score;
            }
        }

        private bool IsSparse(List<Posting> matches)
        {
            int remaining = ChunkCount / 1024;
            foreach (Posting p in matches)
            {
                remaining -= p.Count;
                if (remaining < 0) return false;
            }
            return true;
        }

        private readonly record struct Location(Bm25Document Document, int Ordinal, int Start, int Length);

        private sealed class Posting
        {
            internal int Count;
            internal double Idf;
            internal int[] Slots = [];
            internal double[] Scores = [];
        }
    }
}
