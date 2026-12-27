using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using Maomi.LLM.Runtime.Extensibility;

namespace Maomi.LLM.Runtime.Models.Translation.Marian;

internal sealed class MarianConstants : LoadedModelConstants
{
    private MarianTokenizer? _tokenizer;
    internal MarianTokenizer Tokenizer => _tokenizer ?? throw new ObjectDisposedException(nameof(MarianConstants));
    internal ushort[]?[]? Packed { get; private set; }
    internal DecoderBatch? Decoder { get; private set; }
    internal MarianVocabularyBatch? Vocabulary { get; private set; }
    internal MarianConstants(ModelLoadContext context, CancellationToken ct, MarianProfile profile)
    {
        byte[][] blobs = new byte[13][];
        foreach (int slot in new[] { 0, 1, 2, 3, 4, 5, 6, 12 })
        {
            ct.ThrowIfCancellationRequested();
            int length = slot switch { 0 => 561765, 1 => 260008, 2 => 280627, 3 => 128004, 4 or 6 => 128000, 5 => 32000, _ => 237538 };
            byte[] data = new byte[length]; context.WithTensorBytes(slot, 0, length, static (s, d) => s.CopyTo(d), data); blobs[slot] = data;
        }
        _tokenizer = new(blobs, ct);
        if (profile.PackDecoder) Packed = MarianPackedWeights.Pack(profile, context, ct);
        if (profile.BatchVocabulary)
        {
            Vocabulary = new MarianVocabularyBatch();
            if (profile.FilterVocabulary) Vocabulary.PrepareFilter(context, 14, 13, center: false, ct);
            Decoder = new DecoderBatch();
        }
    }
    public override void Dispose()
    {
        _tokenizer = null;
        Packed = null;
        Decoder = null;
        Vocabulary = null;
    }
}

internal sealed partial class MarianTokenizer
{
    private static readonly UTF8Encoding Utf8 = new(false, true);
    private readonly string[] _vocabulary;
    private readonly Dictionary<string, int> _ids = new(StringComparer.Ordinal);
    private readonly int[] _first, _next, _target;
    private readonly char[] _labels;
    private readonly float[] _pieceScores;
    private readonly uint[] _units;
    private readonly byte[] _outputs;
    private readonly float _unknown;

    internal MarianTokenizer(byte[][] data, CancellationToken ct)
    {
        static string[] Strings(byte[] blob, byte[] offsets)
        {
            var indices = MemoryMarshal.Cast<byte, int>(offsets); string[] result = new string[indices.Length - 1];
            for (int i = 0; i < result.Length; i++) result[i] = Utf8.GetString(blob.AsSpan(indices[i], indices[i + 1] - indices[i]));
            return result;
        }
        _vocabulary = Strings(data[0], data[1]);
        for (int i = 0; i < _vocabulary.Length; i++) { ct.ThrowIfCancellationRequested(); _ids.Add(_vocabulary[i], i); }
        string[] source = Strings(data[2], data[3]); var scores = MemoryMarshal.Cast<byte, float>(data[4]);
        // A compact immutable prefix trie. Temporary edge lookup is discarded after load.
        Dictionary<long, int> edges = []; List<int> first = [-1], next = [], target = []; List<char> labels = []; List<float> terminal = [float.NaN];
        float minimum = float.PositiveInfinity;
        for (int i = 0; i < source.Length; i++)
        {
            ct.ThrowIfCancellationRequested(); if (data[5][i] != 1) continue;
            int node = 0;
            foreach (char c in source[i])
            {
                long key = ((long)node << 16) | c;
                if (!edges.TryGetValue(key, out int child))
                {
                    child = first.Count; edges.Add(key, child); first.Add(-1); terminal.Add(float.NaN);
                    int edge = labels.Count; labels.Add(c); target.Add(child); next.Add(first[node]); first[node] = edge;
                }
                node = child;
            }
            if (!float.IsNaN(terminal[node])) throw new InvalidDataException("Duplicate Marian unigram piece.");
            terminal[node] = scores[i]; minimum = Math.Min(minimum, scores[i]);
            int expected = _ids.GetValueOrDefault(source[i], 1);
            if (BinaryPrimitives.ReadInt32LittleEndian(data[6].AsSpan(i * 4)) != expected) throw new InvalidDataException("Invalid Marian joint token mapping.");
        }
        _unknown = minimum - 10f;
        _first = first.ToArray(); _next = next.ToArray(); _target = target.ToArray(); _labels = labels.ToArray(); _pieceScores = terminal.ToArray();
        int size = BinaryPrimitives.ReadInt32LittleEndian(data[12]);
        _units = MemoryMarshal.Cast<byte, uint>(data[12].AsSpan(4, size)).ToArray(); _outputs = data[12].AsSpan(4 + size).ToArray();
    }
    internal string Normalize(string input, CancellationToken ct = default)
    {
        // Encode checks the user's 64KiB bound before adding its fixed 13-byte
        // language wrapper. Ordinary split segments can retain that separator.
        if (Utf8.GetByteCount(input) > 65536 + 13) throw new EngineException(EngineError.InputLimitExceeded, "Translation tokenizer segment exceeds its bounded wrapper allowance.", "input");
        byte[] data = Utf8.GetBytes(input); StringBuilder result = new(); bool previousSpace = true, started = false;
        static uint Offset(uint u) => (u >> 10) << (int)((u & 0x200) >> 6);
        for (int i = 0; i < data.Length;)
        {
            ct.ThrowIfCancellationRequested(); uint node = Offset(_units[0]); int j = i, bestEnd = -1, value = 0;
            while (j < data.Length)
            {
                node ^= data[j]; if (node >= _units.Length) break;
                uint u = _units[node]; if ((u & 0x800000ff) != data[j]) break;
                node ^= Offset(u); j++;
                if ((u & 0x100) != 0) { bestEnd = j; value = (int)(_units[node] & 0x7fffffff); }
            }
            string segment;
            if (bestEnd >= 0) { int end = Array.IndexOf(_outputs, (byte)0, value); segment = Utf8.GetString(_outputs, value, end - value); i = bestEnd; }
            else { int n = data[i] < 128 ? 1 : data[i] < 224 ? 2 : data[i] < 240 ? 3 : 4; segment = Utf8.GetString(data, i, n); i += n; }
            if (!started && segment == " ") continue;
            if (!started) { result.Append('▁'); started = true; }
            if (previousSpace) segment = segment.TrimStart(' ');
            if (segment.Length == 0) continue;
            result.Append(segment.Replace(' ', '▁')); previousSpace = segment.EndsWith(' ');
            if (result.Length > 262144) throw new EngineException(EngineError.InputLimitExceeded, "Normalized translation input exceeds the tokenizer bound.", "input");
        }
        string normalized = result.ToString().TrimEnd('▁');
        if (Utf8.GetByteCount(normalized) > 262144) throw new EngineException(EngineError.InputLimitExceeded, "Normalized translation input exceeds 262144 UTF8 bytes.", "input");
        return normalized;
    }
    internal List<string> Pieces(string input, CancellationToken ct = default)
    {
        string normalized = Normalize(input, ct); int n = normalized.Length;
        float[] scores = new float[n + 1]; Array.Fill(scores, float.NegativeInfinity); scores[0] = 0;
        int[] previous = new int[n + 1]; bool[] unknown = new bool[n + 1];
        for (int start = 0; start < n; start++)
        {
            ct.ThrowIfCancellationRequested(); if (float.IsNegativeInfinity(scores[start])) continue;
            int singleEnd = start + (char.IsHighSurrogate(normalized[start]) ? 2 : 1); bool single = false;
            int node = 0;
            for (int end = start + 1; end <= n; end++)
            {
                int edge = _first[node];
                while (edge >= 0 && _labels[edge] != normalized[end - 1]) edge = _next[edge];
                if (edge < 0) break;
                node = _target[edge]; float score = _pieceScores[node];
                if (float.IsNaN(score) || end < n && char.IsLowSurrogate(normalized[end])) continue;
                float candidate = scores[start] + score;
                if (candidate > scores[end]) { scores[end] = candidate; previous[end] = start; unknown[end] = false; }
                if (end == singleEnd) single = true;
            }
            if (!single && scores[start] + _unknown > scores[singleEnd]) { scores[singleEnd] = scores[start] + _unknown; previous[singleEnd] = start; unknown[singleEnd] = true; }
        }
        List<(int Start, int End, bool Unknown)> reverse = [];
        for (int end = n; end > 0; end = previous[end]) reverse.Add((previous[end], end, unknown[end]));
        reverse.Reverse();
        List<string> result = [];
        for (int i = 0; i < reverse.Count; i++)
        {
            int start = reverse[i].Start, end = reverse[i].End;
            if (reverse[i].Unknown) while (i + 1 < reverse.Count && reverse[i + 1].Unknown) end = reverse[++i].End;
            result.Add(normalized[start..end]);
            if (result.Count > 512) throw new EngineException(EngineError.InputLimitExceeded, "Translation source exceeds 512 pieces.", "input");
        }
        return result;
    }
    internal int[] Encode(string input, CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(input);
        if (Utf8.GetByteCount(input) > 65536) throw new EngineException(EngineError.InputLimitExceeded, "Translation input exceeds 65536 UTF8 bytes.", "input");
        // Match MarianTokenizer's special splitting and greedy language markup, per ordinary segment.
        List<int> ids = [];
        foreach (string segment in Special().Split(">>cmn_Hans<< " + input))
        {
            ct.ThrowIfCancellationRequested(); if (segment.Length == 0) continue;
            if (segment is "</s>" or "<unk>" or "<pad>") { ids.Add(_ids[segment]); continue; }
            var language = Language().Match(segment);
            if (language.Success && language.Index == 0) ids.Add(_ids.GetValueOrDefault(language.Value, 1));
            foreach (string piece in Pieces(Language().Replace(segment, ""), ct)) ids.Add(_ids.GetValueOrDefault(piece, 1));
        }
        ids.Add(0);
        if (ids.Count > 512) throw new EngineException(EngineError.InputLimitExceeded, "Translation source exceeds 512 tokens; truncation is not supported.", "input");
        return ids.ToArray();
    }
    internal string Decode(ReadOnlySpan<int> ids)
    {
        StringBuilder text = new();
        foreach (int id in ids)
        { if ((uint)id >= (uint)_vocabulary.Length) throw new ArgumentOutOfRangeException(nameof(ids)); if (id is not (0 or 1 or 65000)) text.Append(_vocabulary[id]); }
        string decoded = text.ToString().Replace('▁', ' '); return decoded.StartsWith(' ') ? decoded[1..] : decoded;
    }
    [GeneratedRegex("(</s>|<unk>|<pad>)", RegexOptions.CultureInvariant)] private static partial Regex Special();
    [GeneratedRegex(">>.+<<", RegexOptions.CultureInvariant)] private static partial Regex Language();
}
