using System.Text;

namespace Maomi.LLM.Runtime.BM25;

public sealed partial class Bm25Index
{
    private static readonly byte[] SnapshotMagic = "MAOMIBM1"u8.ToArray();
    private static readonly UTF8Encoding StrictUtf8 = new(false, true);

    /// <summary>
    /// Save a consistent versioned source snapshot. Leaves the stream open; failure may leave partial output.
    /// Callers needing atomic file replacement should save to a temporary file and replace on success.
    /// </summary>
    public void Save(Stream destination, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(destination);
        if (!destination.CanWrite) throw new ArgumentException("A writable stream is required.", nameof(destination));
        cancellationToken.ThrowIfCancellationRequested();
        RequireTokenizerConfiguration();
        // Documents are immutable. Keep the read lock only for the consistent capture,
        // so slow streams and user callbacks cannot block writers or re-enter the lock.
        Bm25Document[] documents;
        using (new IndexLock(_gate, cancellationToken: cancellationToken))
            documents = _documents.Values.Select(entry => entry.Document).ToArray();
        cancellationToken.ThrowIfCancellationRequested();
        int tokenizerKind = _tokenizer switch { Bm25RuleTokenizer => 1, Bm25ChineseTokenizer => 2, Bm25MultilingualTokenizer => 4, _ => 3 };
        using var writer = new BinaryWriter(destination, StrictUtf8, leaveOpen: true);
        writer.Write(SnapshotMagic);
        writer.Write(tokenizerKind == 4 ? 3 : 2); writer.Write(tokenizerKind);
        writer.Write(Options.K1); writer.Write(Options.B);
        writer.Write(Options.ChunkSize); writer.Write(Options.ChunkOverlap);
        WriteTokenizer(writer, cancellationToken);
        writer.Write(documents.Length);
        foreach (Bm25Document document in documents.OrderBy(x => x.Id, StringComparer.Ordinal))
        {
            cancellationToken.ThrowIfCancellationRequested();
            WriteString(writer, document.Id, cancellationToken);
            writer.Write(document.Source is not null);
            if (document.Source is not null) WriteString(writer, document.Source, cancellationToken);
            WriteString(writer, document.Text, cancellationToken);
        }
        cancellationToken.ThrowIfCancellationRequested();
        RequireTokenizerConfiguration();
    }

    /// <summary>
    /// Load a finite source snapshot and rebuild postings. The supplied limits (or defaults) bound input;
    /// scoring/chunking parameters are restored from the snapshot. Leaves the stream open.
    /// </summary>
    public static Bm25Index Load(Stream source, Bm25Options? limits = null, CancellationToken cancellationToken = default,
        IBm25Tokenizer? tokenizer = null)
    {
        ArgumentNullException.ThrowIfNull(source);
        if (!source.CanRead) throw new ArgumentException("A readable stream is required.", nameof(source));
        limits ??= new();
        limits.Validate();
        cancellationToken.ThrowIfCancellationRequested();
        try
        {
            using var reader = new BinaryReader(source, StrictUtf8, leaveOpen: true);
            if (!reader.ReadBytes(SnapshotMagic.Length).SequenceEqual(SnapshotMagic)) throw new InvalidDataException("Invalid BM25 snapshot magic.");
            int version = reader.ReadInt32();
            int tokenizerKind = reader.ReadInt32();
            if (version is not (1 or 2 or 3) || tokenizerKind is < 1 or > 4 ||
                (version == 1 && tokenizerKind != Bm25Tokenizer.Version) || (version == 2 && tokenizerKind > 3) ||
                (version == 3 && tokenizerKind != 4))
                throw new InvalidDataException("Unsupported BM25 snapshot or tokenizer version.");
            Bm25Options options = limits with
            {
                K1 = reader.ReadDouble(), B = reader.ReadDouble(),
                ChunkSize = reader.ReadInt32(), ChunkOverlap = reader.ReadInt32()
            };
            try { options.Validate(); }
            catch (ArgumentException e) { throw new InvalidDataException("Invalid BM25 snapshot options.", e); }
            IBm25Tokenizer restoredTokenizer = ReadTokenizer(reader, tokenizerKind, tokenizer, cancellationToken);
            int count = reader.ReadInt32();
            if (count < 0) throw new InvalidDataException("Negative BM25 document count.");
            Limit(count > options.MaxDocuments, "Snapshot document count limit exceeded.");
            var index = new Bm25Index(options, restoredTokenizer);
            for (int i = 0; i < count; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                string id = ReadString(reader, 1024, cancellationToken);
                int hasSource = reader.ReadByte();
                if (hasSource is not (0 or 1)) throw new InvalidDataException("Invalid BM25 source marker.");
                string? location = hasSource == 1 ? ReadString(reader, 8192, cancellationToken) : null;
                if (index._documents.ContainsKey(id)) throw new InvalidDataException("Duplicate BM25 document ID.");
                int remaining = Math.Min(options.MaxDocumentChars, options.MaxTotalChars - index._totalChars);
                string text = ReadString(reader, remaining, cancellationToken);
                try { index.AddText(id, text, location, cancellationToken); }
                catch (ArgumentException e) { throw new InvalidDataException("Invalid BM25 source document.", e); }
            }
            cancellationToken.ThrowIfCancellationRequested();
            if (source.ReadByte() != -1) throw new InvalidDataException("Trailing bytes after BM25 snapshot.");
            return index;
        }
        catch (EndOfStreamException e) { throw new InvalidDataException("Truncated BM25 snapshot.", e); }
        catch (DecoderFallbackException e) { throw new InvalidDataException("Invalid UTF-8 in BM25 snapshot.", e); }
    }

    private static void WriteString(BinaryWriter writer, string text, CancellationToken ct)
    {
        writer.Write(StrictUtf8.GetByteCount(text));
        // Encode bounded blocks, never split a surrogate pair.
        byte[] buffer = new byte[8192];
        for (int start = 0; start < text.Length;)
        {
            ct.ThrowIfCancellationRequested();
            int end = Math.Min(text.Length, start + 2048);
            if (end < text.Length && char.IsHighSurrogate(text[end - 1])) end--;
            int bytes = StrictUtf8.GetBytes(text.AsSpan(start, end - start), buffer);
            writer.Write(buffer, 0, bytes);
            start = end;
        }
    }

    private static string ReadString(BinaryReader reader, int maxChars, CancellationToken ct)
    {
        int count = reader.ReadInt32();
        if (count < 0) throw new InvalidDataException("Negative BM25 string length.");
        Limit(count > (long)maxChars * 4, "Snapshot string byte limit exceeded.");
        // Stream-decode into a bounded character buffer; do not allocate from an untrusted byte count.
        var decoder = StrictUtf8.GetDecoder();
        byte[] bytes = new byte[4096];
        // A pending four-byte scalar can emit two UTF-16 units before the rest of this block.
        char[] chars = new char[4098];
        var text = new StringBuilder();
        int remaining = count;
        while (remaining > 0)
        {
            ct.ThrowIfCancellationRequested();
            int length = Math.Min(bytes.Length, remaining);
            reader.BaseStream.ReadExactly(bytes.AsSpan(0, length));
            remaining -= length;
            int written = decoder.GetChars(bytes.AsSpan(0, length), chars, flush: remaining == 0);
            Limit((long)text.Length + written > maxChars, "Snapshot string character limit exceeded.");
            text.Append(chars, 0, written);
        }
        return text.ToString();
    }
}
