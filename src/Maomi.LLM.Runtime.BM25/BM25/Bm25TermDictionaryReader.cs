using System.Text;

namespace Maomi.LLM.Runtime.BM25;

public sealed partial class Bm25MultilingualTokenizer
{
    /// <summary>Read TSV rows: canonical TAB alias TAB alias. Whitespace within terms is preserved.</summary>
    public static Bm25MultilingualTokenizer FromTermDictionary(TextReader reader, IEnumerable<Bm25Word>? userWords = null,
        IEnumerable<string>? stopWords = null, Bm25MultilingualTokenizerOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(reader);
        var terms = new List<Bm25Term>(); var line = new StringBuilder();
        int total = 0, aliasCount = 0;
        while (true)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int value = reader.Read();
            if (value >= 0 && ++total > 2_000_000) throw new EngineException(EngineError.InputLimitExceeded, "Term dictionary text limit exceeded.");
            if (value < 0 || value == '\n')
            {
                string record = line.ToString().TrimEnd('\r').TrimStart('\uFEFF'); line.Clear();
                if (!string.IsNullOrWhiteSpace(record) && !record.StartsWith('#'))
                {
                    string[] fields = record.Split('\t');
                    aliasCount += fields.Length;
                    if (terms.Count >= Bm25TermMatcher.MaxTerms || fields.Length > 33 || aliasCount > Bm25TermMatcher.MaxAliases)
                        throw new EngineException(EngineError.InputLimitExceeded, "Term dictionary record/alias limit exceeded.");
                    terms.Add(new(fields[0], fields[1..]));
                }
                if (value < 0) break;
            }
            else
            {
                if (line.Length >= 8192) throw new EngineException(EngineError.InputLimitExceeded, "Term dictionary line limit exceeded.");
                line.Append((char)value);
            }
        }
        cancellationToken.ThrowIfCancellationRequested();
        return new(userWords, terms, stopWords, options);
    }
}
