using System.Text;
using System.Text.Json;

namespace Maomi.LLM.Runtime.Models.Translation.M2M100;

internal sealed class M2M100Tokenizer
{
    private const int VocabularyEntries = 128004, LanguageCount = 100;
    private const string VocabularyName = "maomi.tokenizer.vocab_json", SpecialsName = "maomi.tokenizer.specials_json";
    private readonly M2M100SentencePiece _sentencePiece;
    private readonly Dictionary<string, int> _ids, _languages, _specialIds;
    private readonly string[] _piecesById;
    private readonly int _longestSpecial;
    private readonly bool _encoderUsesTargetLanguage;

    internal M2M100Tokenizer(M2M100Profile profile, ReadOnlySpan<byte> sentencePiece, ReadOnlySpan<byte> vocabulary,
        ReadOnlyMemory<byte> specials, CancellationToken ct)
    {
        _sentencePiece = new(sentencePiece, ct);
        (_ids, _piecesById) = ReadVocabulary(vocabulary, ct);
        (_languages, _specialIds) = ReadSpecials(profile, specials, ct);
        _longestSpecial = _specialIds.Keys.Max(piece => piece.Length);
        _encoderUsesTargetLanguage = profile.EncoderUsesTargetLanguage;
    }

    internal int GetLanguageId(string language)
    {
        ArgumentNullException.ThrowIfNull(language);
        return _languages.TryGetValue(language, out int id)
            ? id
            : throw new ArgumentException("Unsupported M2M100 language code.", nameof(language));
    }

    internal string Normalize(string input, CancellationToken ct = default)
    {
        M2M100SentencePiece.ValidateInput(input, ct);
        return _sentencePiece.Normalize(input.AsSpan(), M2M100SentencePiece.MaximumNormalizedBytes, ct, out _);
    }

    internal List<string> SentencePiecePieces(string input, CancellationToken ct = default)
    {
        string normalized = Normalize(input, ct);
        List<string> result = [];
        _sentencePiece.AppendPieces(normalized, result, ct, int.MaxValue);
        return result;
    }

    internal List<string> Pieces(string input, CancellationToken ct = default) =>
        SplitAndTokenize(input, int.MaxValue, ct);

    internal int[] Encode(string input, string sourceLanguage, string targetLanguage, CancellationToken ct = default)
    {
        int source = GetLanguageId(sourceLanguage), target = GetLanguageId(targetLanguage);
        List<string> pieces = SplitAndTokenize(input, M2M100Profile.MaximumSourceTokens - 2, ct);
        var result = new int[pieces.Count + 2];
        result[0] = _encoderUsesTargetLanguage ? target : source;
        for (int i = 0; i < pieces.Count; i++)
        {
            ct.ThrowIfCancellationRequested();
            string piece = pieces[i];
            if (!_specialIds.TryGetValue(piece, out int id))
                id = _ids.GetValueOrDefault(piece, M2M100Profile.UnknownId);
            result[i + 1] = id;
        }
        result[^1] = M2M100Profile.EndId;
        return result;
    }

    private List<string> SplitAndTokenize(string input, int maximumPieces, CancellationToken ct)
    {
        M2M100SentencePiece.ValidateInput(input, ct);
        List<string> result = [];
        int segmentStart = 0, remainingBytes = M2M100SentencePiece.MaximumNormalizedBytes;
#if NET8_0
        var specials = _specialIds.StringKeysFor();
#else
        var specials = _specialIds.GetAlternateLookup<ReadOnlySpan<char>>();
#endif
        for (int index = 0; index < input.Length;)
        {
            ct.ThrowIfCancellationRequested();
            if (input[index] is not ('<' or '_') || !FindSpecial(index, out string? token))
            {
                index += char.IsHighSurrogate(input[index]) ? 2 : 1;
                continue;
            }
            AppendSegment(segmentStart, index);
            if (token!.Length > remainingBytes) throw M2M100SentencePiece.NormalizedTooLong();
            if (result.Count >= maximumPieces) throw M2M100SentencePiece.SourceTooLong();
            remainingBytes -= token.Length; // All exported special spellings are ASCII.
            result.Add(token);
            index += token.Length;
            segmentStart = index;
        }
        AppendSegment(segmentStart, input.Length);
        return result;

        bool FindSpecial(int start, out string? token)
        {
            int longest = Math.Min(_longestSpecial, input.Length - start);
            for (int length = longest; length >= 3; length--)
            {
                if (specials.TryGetValue(input.AsSpan(start, length), out token, out _)) return true;
            }
            token = null;
            return false;
        }

        void AppendSegment(int start, int end)
        {
            string normalized = _sentencePiece.Normalize(input.AsSpan(start, end - start), remainingBytes, ct, out int bytes);
            remainingBytes -= bytes;
            _sentencePiece.AppendPieces(normalized, result, ct, maximumPieces);
        }
    }

    internal string Decode(ReadOnlySpan<int> ids, CancellationToken ct = default)
    {
        ct.ThrowIfCancellationRequested();
        StringBuilder decoded = new();
        foreach (int id in ids)
        {
            ct.ThrowIfCancellationRequested();
            if ((uint)id >= M2M100Profile.VocabularySize) throw new ArgumentOutOfRangeException(nameof(ids));
            if (id <= M2M100Profile.UnknownId || id >= VocabularyEntries) continue;
            _sentencePiece.AppendDecodedPiece(_piecesById[id], decoded);
        }
        string text = decoded.ToString();
        // The stock M2M100 tokenizer trims its SentencePiece output; SMALL-100
        // returns the SentencePiece output verbatim.
        return _encoderUsesTargetLanguage ? text : TrimPythonWhitespace(text);
    }

    private static string TrimPythonWhitespace(string text)
    {
        int start = 0, end = text.Length;
        while (start < end && IsWhitespace(text[start])) start++;
        while (end > start && IsWhitespace(text[end - 1])) end--;
        return text[start..end];

        static bool IsWhitespace(char value) => char.IsWhiteSpace(value) || value is >= (char)0x1c and <= (char)0x1f;
    }

    private static (Dictionary<string, int>, string[]) ReadVocabulary(ReadOnlySpan<byte> data, CancellationToken ct)
    {
        try
        {
            var ids = new Dictionary<string, int>(VocabularyEntries, StringComparer.Ordinal);
            var pieces = new string[VocabularyEntries];
            var json = new Utf8JsonReader(data, new JsonReaderOptions { MaxDepth = 2 });
            if (!json.Read() || json.TokenType != JsonTokenType.StartObject)
                throw M2M100Profile.SchemaError(VocabularyName, "Expected an M2M100 JSON vocabulary object.");
            while (json.Read() && json.TokenType == JsonTokenType.PropertyName)
            {
                ct.ThrowIfCancellationRequested();
                if (json.ValueSpan.Length is 0 or > 256) throw M2M100Profile.SchemaError(VocabularyName, "Invalid M2M100 vocabulary piece length.");
                string piece = json.GetString()!;
                if (!json.Read() || json.TokenType != JsonTokenType.Number || !json.TryGetInt32(out int id) ||
                    (uint)id >= VocabularyEntries || pieces[id] is not null || !ids.TryAdd(piece, id))
                    throw M2M100Profile.SchemaError(VocabularyName, "Invalid or duplicate M2M100 vocabulary entry.");
                pieces[id] = piece;
            }

            if (json.TokenType != JsonTokenType.EndObject || json.Read() || ids.Count != VocabularyEntries ||
                pieces[M2M100Profile.BeginningId] != "<s>" || pieces[M2M100Profile.PaddingId] != "<pad>" ||
                pieces[M2M100Profile.EndId] != "</s>" || pieces[M2M100Profile.UnknownId] != "<unk>")
                throw M2M100Profile.SchemaError(VocabularyName, "M2M100 vocabulary size or special IDs do not match the profile.");
            return (ids, pieces);
        }
        catch (Exception error) when (error is JsonException or InvalidOperationException)
        {
            throw new EngineException(EngineError.InvalidModelSchema, "Invalid M2M100 vocabulary JSON.", VocabularyName, innerException: error);
        }
    }

    private static (Dictionary<string, int>, Dictionary<string, int>) ReadSpecials(M2M100Profile profile, ReadOnlyMemory<byte> data,
        CancellationToken ct)
    {
        try
        {
            using var document = JsonDocument.Parse(data, new JsonDocumentOptions { MaxDepth = 4 });
            JsonElement root = document.RootElement;
            HashSet<string> fields = new(StringComparer.Ordinal);
            foreach (JsonProperty field in root.EnumerateObject())
                if (!fields.Add(field.Name)) throw InvalidSpecials();
            if (fields.Count != 12 || root.GetProperty("version").GetInt32() != 1 ||
                root.GetProperty("profile").GetString() != profile.ProfileName ||
                root.GetProperty("encoder_language").GetString() != (profile.EncoderUsesTargetLanguage ? "target" : "source") ||
                root.GetProperty("force_decoder_language").GetBoolean() != profile.ForceDecoderLanguage ||
                root.GetProperty("bos_id").GetInt32() != M2M100Profile.BeginningId ||
                root.GetProperty("pad_id").GetInt32() != M2M100Profile.PaddingId ||
                root.GetProperty("eos_id").GetInt32() != M2M100Profile.EndId ||
                root.GetProperty("unk_id").GetInt32() != M2M100Profile.UnknownId ||
                root.GetProperty("decoder_start_id").GetInt32() != M2M100Profile.DecoderStartId ||
                root.GetProperty("vocab_size").GetInt32() != M2M100Profile.VocabularySize)
                throw InvalidSpecials();

            var languages = ReadIdMap(root.GetProperty("language_ids"), LanguageCount, ct);
            var specialIds = ReadIdMap(root.GetProperty("special_token_ids"), LanguageCount + 4, ct);
            var languageIds = new HashSet<int>();
            foreach (var (code, id) in languages)
            {
                if (code.Length is < 2 or > 3 || code.Any(c => c is < 'a' or > 'z') ||
                    id < VocabularyEntries || id >= VocabularyEntries + LanguageCount || !languageIds.Add(id) ||
                    specialIds.GetValueOrDefault("__" + code + "__", -1) != id)
                    throw InvalidSpecials();
            }
            if (specialIds.GetValueOrDefault("<s>", -1) != M2M100Profile.BeginningId ||
                specialIds.GetValueOrDefault("<pad>", -1) != M2M100Profile.PaddingId ||
                specialIds.GetValueOrDefault("</s>", -1) != M2M100Profile.EndId ||
                specialIds.GetValueOrDefault("<unk>", -1) != (profile.EncoderUsesTargetLanguage ? 128111 : M2M100Profile.UnknownId))
                throw InvalidSpecials();
            return (languages, specialIds);
        }
        catch (Exception error) when (error is JsonException or KeyNotFoundException or InvalidOperationException or FormatException)
        {
            throw new EngineException(EngineError.InvalidModelSchema, "Invalid M2M100 special token JSON.", SpecialsName, innerException: error);
        }
    }

    private static Dictionary<string, int> ReadIdMap(JsonElement objectValue, int count, CancellationToken ct)
    {
        var map = new Dictionary<string, int>(count, StringComparer.Ordinal);
        foreach (JsonProperty item in objectValue.EnumerateObject())
        {
            ct.ThrowIfCancellationRequested();
            if (map.Count >= count || !map.TryAdd(item.Name, item.Value.GetInt32()))
                throw InvalidSpecials();
        }
        return map.Count == count ? map : throw InvalidSpecials();
    }

    private static EngineException InvalidSpecials() =>
        M2M100Profile.SchemaError(SpecialsName, "M2M100 special token metadata does not match the export profile.");
}
