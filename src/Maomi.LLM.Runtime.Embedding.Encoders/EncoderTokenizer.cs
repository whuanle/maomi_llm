using System.Buffers;
using System.Buffers.Binary;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace Maomi.LLM.Runtime.Models.Embedding.Encoders;

internal sealed partial class EncoderTokenizer : IDisposable
{
    private readonly EncoderDefinition _definition;
    private readonly Dictionary<string,int> _vocab=new(StringComparer.Ordinal);
    private readonly Added[] _added;
    private readonly SearchValues<char> _specialStarts;
    private readonly string _kind;
    private readonly int _cls, _sep, _unk;
    private readonly uint[] _units=[];
    private readonly byte[] _outputs=[];
    private readonly int[] _first=[], _next=[], _target=[], _terminal=[];
    private readonly char[] _labels=[];
    // Unigram starts a trie walk at every possible character. The root and
    // the SentencePiece metaspace node have thousands of outgoing edges.
    private readonly int[] _root=[], _metaspace=[];
    private readonly int _metaspaceNode;
    private readonly double[] _scores=[];
    private readonly double _unknownScore;
    private readonly Dictionary<long,(int Rank,int Output)> _merges=[];
    private readonly int[] _byteIds=[];
    private bool _disposed;
    private sealed record Added(string Text,int Id,bool Left,bool Right,bool Normalized);
    internal EncoderTokenizer(ReadOnlyMemory<byte> json,EncoderDefinition definition,CancellationToken ct)
    {
        _definition=definition;
        using var doc=JsonDocument.Parse(json);var root=doc.RootElement;var model=root.GetProperty("model");_kind=model.GetProperty("type").GetString()!;
        var vocab=model.GetProperty("vocab");
        if(_kind=="Unigram")
        {
            _vocab.EnsureCapacity(vocab.GetArrayLength());
            _scores = new double[vocab.GetArrayLength()];
            int id=0;
            foreach(var pair in vocab.EnumerateArray()) { ct.ThrowIfCancellationRequested(); _vocab.Add(pair[0].GetString()!,id);_scores[id++]=pair[1].GetDouble(); }
            _unknownScore=_scores.Min()-10;_unk=3;_cls=0;_sep=2;
            var normal=root.GetProperty("normalizer");
            if(normal.GetProperty("type").GetString()=="Sequence") normal=normal.GetProperty("normalizers")[0];
            byte[] blob=Convert.FromBase64String(normal.GetProperty("precompiled_charsmap").GetString()!);
            int bytes=BinaryPrimitives.ReadInt32LittleEndian(blob);_units=MemoryMarshal.Cast<byte,uint>(blob.AsSpan(4,bytes)).ToArray();_outputs=blob.AsSpan(4+bytes).ToArray();
            int capacity=checked(_vocab.Count * 2);
            Dictionary<long,int> edges=new(capacity);
            List<int> first=new(capacity){-1}, next=new(capacity), target=new(capacity), terminal=new(capacity){-1};
            List<char> labels=new(capacity);
            foreach(var (word,index) in _vocab)
            {
                ct.ThrowIfCancellationRequested();int node=0;
                foreach(char c in word)
                {
                    long key=((long)node<<16)|c;
                    if(!edges.TryGetValue(key,out int child))
                    {child=first.Count;edges.Add(key,child);first.Add(-1);terminal.Add(-1);int e=labels.Count;labels.Add(c);target.Add(child);next.Add(first[node]);first[node]=e;}
                    node=child;
                }
                terminal[node]=index;
            }
            _root = DirectChildren(0);
            _metaspaceNode = _root['▁'];
            _metaspace = DirectChildren(_metaspaceNode);
            int[] DirectChildren(int parent)
            {
                int[] children = new int[char.MaxValue + 1];
                for (int e = first[parent]; e >= 0; e = next[e])
                    children[labels[e]] = target[e];
                return children; // zero is the root, never a child
            }
            _first=first.ToArray();_next=next.ToArray();_target=target.ToArray();_terminal=terminal.ToArray();_labels=labels.ToArray();
        }
        else
        {
            _vocab.EnsureCapacity(vocab.GetPropertyCount());
            foreach(var pair in vocab.EnumerateObject()) { ct.ThrowIfCancellationRequested(); _vocab.Add(pair.Name,pair.Value.GetInt32()); }
            _cls=definition.Family=="mpnet"?0:definition.Family=="granite"?50281:101;
            _sep=definition.Family=="mpnet"?2:definition.Family=="granite"?50282:102;
            _unk=_vocab.GetValueOrDefault("[UNK]",3);
            if(_kind=="BPE")
            {
                _merges.EnsureCapacity(model.GetProperty("merges").GetArrayLength());
                int rank=0;
                foreach(var merge in model.GetProperty("merges").EnumerateArray())
                {
                    ct.ThrowIfCancellationRequested();string[] pair=merge.ValueKind==JsonValueKind.Array ? [merge[0].GetString()!,merge[1].GetString()!] : merge.GetString()!.Split(' ');
                    int left=_vocab[pair[0]],right=_vocab[pair[1]];_merges.Add(((long)left<<32)|(uint)right,(rank++,_vocab[pair[0]+pair[1]]));
                }
                List<int> codes=[];for(int b=33;b<=126;b++)codes.Add(b);for(int b=161;b<=172;b++)codes.Add(b);for(int b=174;b<=255;b++)codes.Add(b);
                var initial=codes.ToHashSet();int extra=0;_byteIds=new int[256];
                // The pinned Granite vocabulary omits invalid UTF8 leading bytes (C0/C1/F5..FF).
                // ValidateInput guarantees these never occur in an encoded Unicode string.
                for(int b=0;b<256;b++)_byteIds[b]=_vocab.GetValueOrDefault(((char)(initial.Contains(b)?b:256+extra++)).ToString(),-1);
            }
        }
        _added=root.GetProperty("added_tokens").EnumerateArray().Select(a=>new Added(a.GetProperty("content").GetString()!,a.GetProperty("id").GetInt32(),a.GetProperty("lstrip").GetBoolean(),a.GetProperty("rstrip").GetBoolean(),a.GetProperty("normalized").GetBoolean())).OrderByDescending(a=>a.Text.Length).ToArray();
        _specialStarts = SearchValues.Create(_added.Select(a => a.Text[0]).Distinct().ToArray());
        ct.ThrowIfCancellationRequested();
    }
    internal int Encode(string input,Span<int> ids,bool reject,out bool truncated,CancellationToken ct)
    {
        ObjectDisposedException.ThrowIf(_disposed,this);ValidateInput(input,ct);
        List<int> content=[];Split(input,false,content,ct);
        truncated=content.Count>_definition.MaxTokens-2;
        if(truncated&&reject)throw new EngineException(EngineError.InputLimitExceeded,"Input exceeds this encoder's qualified token bound.","text");
        int count=Math.Min(content.Count,_definition.MaxTokens-2);ids[0]=_cls;
        for(int i=0;i<count;i++)ids[i+1]=content[i];ids[count+1]=_sep;return count+2;
    }
    private void Split(string text,bool normalized,List<int> ids,CancellationToken ct)
    {
        int segment=0,index=0;
        while(index<text.Length)
        {
            ct.ThrowIfCancellationRequested();
            int delta = text.AsSpan(index).IndexOfAny(_specialStarts);
            if (delta < 0) break;
            index += delta;
            Added? found=null;
            foreach(var a in _added)if(a.Normalized==normalized && text.AsSpan(index).StartsWith(a.Text,StringComparison.Ordinal)){found=a;break;}
            if(found is null){index++;continue;}
            int end=index;if(found.Left)while(end>segment&&char.IsWhiteSpace(text[end-1]))end--;
            Ordinary(text[segment..end],normalized,ids,ct);ids.Add(found.Id);index+=found.Text.Length;
            if(found.Right)while(index<text.Length&&char.IsWhiteSpace(text[index]))index++;
            segment=index;
        }
        Ordinary(text[segment..],normalized,ids,ct);
    }
    private void Ordinary(string text,bool normalized,List<int> ids,CancellationToken ct)
    {
        if(text.Length==0)return;
        if(!normalized)
        {
            text=_kind=="Unigram"?Precompile(text,ct):_kind=="BPE"?text.Normalize(NormalizationForm.FormC):BertNormalize(text);
            if(Encoding.UTF8.GetByteCount(text)>262144)throw new EngineException(EngineError.InputLimitExceeded,"Normalized input exceeds 262144 UTF8 bytes.","text");
            Split(text,true,ids,ct);return;
        }
        if(_kind=="WordPiece")
        {
            int start=0;
            for(int i=0;i<text.Length;)
            {
                Rune.DecodeFromUtf16(text.AsSpan(i),out var rune,out int used);bool punct=Punctuation(rune);
                if(Rune.IsWhiteSpace(rune)||punct){if(i>start)Word(text.AsSpan(start,i-start),ids,ct);if(punct)Word(text.AsSpan(i,used),ids,ct);start=i+used;}i+=used;
            }
            if(start<text.Length)Word(text.AsSpan(start),ids,ct);
        }
        else if(_kind=="Unigram")
        {
            // Metaspace splits at each replacement; the MiniLM source also splits Unicode whitespace.
            if(_definition.Family=="multilingualminilm")
                foreach (var word in WhitespaceWords().EnumerateMatches(text))
                    Unigram(string.Concat("▁", text.AsSpan(word.Index, word.Length)), ids, ct);
            else
            {
                text=Spaces().Replace(text," ").Replace(' ','▁');if(!text.StartsWith('▁'))text="▁"+text;
                int start=0;for(int i=1;i<text.Length;i++)if(text[i]=='▁'){Unigram(text.AsSpan(start,i-start),ids,ct);start=i;}Unigram(text.AsSpan(start),ids,ct);
            }
        }
        else
        {
            // Queue lifetime ends with this normalized segment. Each piece drains it fully.
            var queue = new PriorityQueue<MergePair,(int Rank,int Position)>();
            foreach (var part in ByteWords().EnumerateMatches(text))
                Bpe(text.AsSpan(part.Index, part.Length), ids, queue, ct);
        }
    }
    private string Precompile(string text,CancellationToken ct)
    {
        // Match tokenizers' SentencePiece precompiled normalizer: transform an entire
        // grapheme only when its UTF8 length is <6, otherwise transform individual runes.
        // Longest-prefix normalization across grapheme boundaries changes combining/ZWJ text.
        StringBuilder output = new(text.Length);
        Span<byte> encoded = stackalloc byte[8];
        Span<char> chars = stackalloc char[2];
        for (int start = 0; start < text.Length;)
        {
            ct.ThrowIfCancellationRequested();
            var element = text.AsSpan(start, StringInfo.GetNextTextElementLength(text, start));
            start += element.Length;
            int length=Encoding.UTF8.GetByteCount(element);
            if(length<6&&Transform(Encoding.UTF8.GetBytes(element,encoded),encoded,out string? transformed))output.Append(transformed);
            else foreach(var rune in element.EnumerateRunes())
            {
                int n = rune.EncodeToUtf8(encoded);
                if (Transform(n, encoded, out transformed)) output.Append(transformed);
                else output.Append(chars[..rune.EncodeToUtf16(chars)]);
            }
            if(output.Length>262144)throw new EngineException(EngineError.InputLimitExceeded,"Normalizer exceeds bounded expansion.","text");
        }
        return output.ToString();
    }
    private bool Transform(int length,ReadOnlySpan<byte> data,out string? result)
    {
        static uint Offset(uint u)=>(u>>10)<<(int)((u&0x200)>>6);
        uint node=Offset(_units[0]);result=null;
        for(int j=0;j<length;j++)
        {
            node^=data[j];if(node>=_units.Length)return false;uint u=_units[node];if((u&0x800000ff)!=data[j])return false;node^=Offset(u);
            // spm_precompiled::transform takes the first mapped prefix of this grapheme.
            if((u&0x100)!=0){int value=(int)(_units[node]&0x7fffffff),end=Array.IndexOf(_outputs,(byte)0,value);result=Encoding.UTF8.GetString(_outputs,value,end-value);return true;}
        }
        return false;
    }
    private void Unigram(ReadOnlySpan<char> text,List<int> ids,CancellationToken ct)
    {
        int n=text.Length;if(n==0)return;
        // At most 2 KiB on the stack. The normalizer already bounds longer inputs.
        Span<double> scores = n < 128 ? stackalloc double[n+1] : new double[n+1];
        Span<int> previous = n < 128 ? stackalloc int[n+1] : new int[n+1];
        Span<int> pieces = n < 128 ? stackalloc int[n+1] : new int[n+1];
        scores.Fill(double.NegativeInfinity);
        scores[0] = 0;
        pieces.Fill(-1);
        for(int start=0;start<n;start++)
        {
            ct.ThrowIfCancellationRequested();if(double.IsNegativeInfinity(scores[start]))continue;
            int singleEnd=start+(char.IsHighSurrogate(text[start])?2:1),node=0;bool single=false;
            for(int end=start+1;end<=n;end++)
            {
                char c = text[end - 1];
                if (node == 0 || node == _metaspaceNode)
                {
                    node = (node == 0 ? _root : _metaspace)[c];
                    if (node == 0) break;
                }
                else
                {
                    int edge = _first[node];
                    while (edge >= 0 && _labels[edge] != c) edge = _next[edge];
                    if (edge < 0) break;
                    node = _target[edge];
                }
                int id = _terminal[node];
                if(id<0||end<n&&char.IsLowSurrogate(text[end]))continue;
                double candidate=scores[start]+_scores[id];if(candidate>scores[end]){scores[end]=candidate;previous[end]=start;pieces[end]=id;}if(end==singleEnd)single=true;
            }
            if(!single&&scores[start]+_unknownScore>scores[singleEnd]){scores[singleEnd]=scores[start]+_unknownScore;previous[singleEnd]=start;pieces[singleEnd]=-1;}
        }
        int first = ids.Count;bool unknown=false;
        for(int end=n;end>0;end=previous[end]){bool now=pieces[end]<0;if(!now||!unknown)ids.Add(now?_unk:pieces[end]);unknown=now;}
        ids.Reverse(first, ids.Count - first);
    }
    private void Word(ReadOnlySpan<char> word,List<int> ids,CancellationToken ct)
    {
        int count = 0;
        foreach (var _ in word.EnumerateRunes())
            if (++count > 100) { ids.Add(_unk); return; }
        // Up to 100 supplementary scalars and the two continuation markers.
        Span<char> candidate = stackalloc char[202];
        candidate[0] = candidate[1] = '#';
#if NET8_0
        var vocabulary = _vocab.StringKeysFor();
#else
        var vocabulary = _vocab.GetAlternateLookup<ReadOnlySpan<char>>();
#endif
        int first = ids.Count;
        for(int start=0;start<word.Length;)
        {
            ct.ThrowIfCancellationRequested();int found=-1,end=word.Length;
            if (start > 0) word[start..].CopyTo(candidate[2..]);
            for (; end > start; end--)
            {
                if (end < word.Length && char.IsLowSurrogate(word[end])) continue;
                var key = start == 0 ? word[..end] : candidate[..(end - start + 2)];
                if (vocabulary.TryGetValue(key, out found)) break;
                found = -1;
            }
            if(found<0)
            {
                ids.RemoveRange(first, ids.Count - first);
                ids.Add(_unk);
                return;
            }
            ids.Add(found);
            start=end;
        }
    }
    private readonly record struct MergePair(int Left, int Right, int L, int R, int Output);
    private void Bpe(ReadOnlySpan<char> text, List<int> ids,
        PriorityQueue<MergePair,(int Rank,int Position)> queue, CancellationToken ct)
    {
        int n = Encoding.UTF8.GetByteCount(text);
        if (n == 0) return;
        Span<byte> bytes = n <= 128 ? stackalloc byte[n] : new byte[n];
        Encoding.UTF8.GetBytes(text, bytes);
        Span<int> scratch = n <= 128 ? stackalloc int[3*n] : new int[3*n];
        var tokens = scratch[..n];
        var next = scratch.Slice(n, n);
        var previous = scratch[(2*n)..];
        for (int i = 0; i < n; i++)
        {
            tokens[i] = _byteIds[bytes[i]];
            if (tokens[i] < 0) throw new InvalidDataException("Source vocabulary does not encode this UTF8 byte.");
            next[i] = i+1 < n ? i+1 : -1;
            previous[i] = i-1;
        }
        for (int i = 0; i < n-1; i++) Add(i, next, tokens);
        while (queue.TryDequeue(out var pair, out _))
        {
            ct.ThrowIfCancellationRequested();
            int l = pair.Left, r = pair.Right;
            if (tokens[l] != pair.L || tokens[r] != pair.R || next[l] != r) continue;
            tokens[l] = pair.Output;
            tokens[r] = -1;
            next[l] = next[r];
            if (next[r] >= 0) previous[next[r]] = l;
            Add(previous[l], next, tokens);
            Add(l, next, tokens);
        }
        for (int i = 0; i >= 0; i = next[i]) ids.Add(tokens[i]);

        void Add(int left, ReadOnlySpan<int> links, ReadOnlySpan<int> values)
        {
            if (left < 0) return;
            int right = links[left];
            if (right >= 0 && _merges.TryGetValue(((long)values[left] << 32) | (uint)values[right], out var m))
                queue.Enqueue(new(left, right, values[left], values[right], m.Output), (m.Rank, left));
        }
    }
    private static string BertNormalize(string text)
    {
        StringBuilder clean = new(text.Length);
        Span<char> chars = stackalloc char[2];
        foreach(var rune in text.EnumerateRunes())
        {
            var category=Rune.GetUnicodeCategory(rune);if(rune.Value is 0 or 0xfffd||category is UnicodeCategory.Control or UnicodeCategory.Format&&rune.Value is not(9 or 10 or 13))continue;
            if(Rune.IsWhiteSpace(rune)){clean.Append(' ');continue;}
            bool chinese = Chinese(rune.Value);
            if (chinese) clean.Append(' ');
            Rune lower = rune.Value == 0x130 ? new Rune('i') : Rune.ToLowerInvariant(rune);
            clean.Append(chars[..lower.EncodeToUtf16(chars)]);
            if (chinese) clean.Append(' ');
        }
        string decomposed = clean.ToString().Normalize(NormalizationForm.FormD);
        clean.Clear();
        foreach (var rune in decomposed.EnumerateRunes())
            if (Rune.GetUnicodeCategory(rune) != UnicodeCategory.NonSpacingMark)
                clean.Append(chars[..rune.EncodeToUtf16(chars)]);
        return clean.ToString();
    }
    internal static void ValidateInput(string input,CancellationToken ct)
    {
        ArgumentNullException.ThrowIfNull(input);int bytes=0;
        for(int i=0;i<input.Length;){if((i&511)==0)ct.ThrowIfCancellationRequested();if(Rune.DecodeFromUtf16(input.AsSpan(i),out var rune,out int n)!=OperationStatus.Done)throw new ArgumentException("Invalid Unicode surrogate.",nameof(input));bytes+=rune.Utf8SequenceLength;if(bytes>65536)throw new EngineException(EngineError.InputLimitExceeded,"Input exceeds 65536 UTF8 bytes.","text");i+=n;}ct.ThrowIfCancellationRequested();
    }
    private static bool Chinese(int c)=>c is >=0x4e00 and <=0x9fff or >=0x3400 and <=0x4dbf or >=0x20000 and <=0x2a6df or >=0x2a700 and <=0x2b73f or >=0x2b740 and <=0x2b81f or >=0x2b820 and <=0x2ceaf or >=0xf900 and <=0xfaff or >=0x2f800 and <=0x2fa1f;
    private static bool Punctuation(Rune r)=>r.Value is >=33 and <=47 or >=58 and <=64 or >=91 and <=96 or >=123 and <=126||Rune.GetUnicodeCategory(r) is UnicodeCategory.ConnectorPunctuation or UnicodeCategory.DashPunctuation or UnicodeCategory.OpenPunctuation or UnicodeCategory.ClosePunctuation or UnicodeCategory.InitialQuotePunctuation or UnicodeCategory.FinalQuotePunctuation or UnicodeCategory.OtherPunctuation;
    [GeneratedRegex(@"\S+",RegexOptions.CultureInvariant,1000)]private static partial Regex WhitespaceWords();
    [GeneratedRegex(@" {2,}",RegexOptions.CultureInvariant,1000)]private static partial Regex Spaces();
    [GeneratedRegex(@"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+",RegexOptions.CultureInvariant,1000)]private static partial Regex ByteWords();
    public void Dispose(){_disposed=true;_vocab.Clear();_merges.Clear();}
}
