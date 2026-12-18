using System.Buffers;
using System.Globalization;
using System.Text;
using System.Text.Json;

namespace Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

/// <summary>Frozen NFC + effective Qwen2 Split + ByteLevel + rank BPE. All tables belong to one loaded model.</summary>
internal sealed partial class IndexTranslateTokenizer
{
    private readonly string[] _tokens=new string[IndexTranslateProfile.EffectiveSpellings];
    private readonly byte[]?[] _decodeBytes=new byte[IndexTranslateProfile.VocabularySize][];
    private readonly bool[] _special=new bool[IndexTranslateProfile.VocabularySize];
    private readonly int[] _byteIds=new int[256];
    private readonly char[] _byteCharacters=new char[256];
    private readonly Dictionary<char,byte> _characterBytes=new(256);
    private readonly Dictionary<ulong,Merge> _merges=new(247587);
    private readonly Dictionary<string,(int Start,int End)[]> _categories=new(StringComparer.Ordinal);
    private readonly Dictionary<char,int[]> _contraction=new();
    private readonly AddedNode _addedRoot=new();
    private readonly IndexTranslateNfc _nfc;
    private readonly record struct Merge(int Rank,int Output);
    private sealed class AddedNode { internal readonly Dictionary<char,AddedNode> Children=new(); internal int Id=-1; }
    internal IndexTranslateTokenizer(Dictionary<string,byte[]> auxiliary,CancellationToken ct, JsonElement? addedDecoder = null)
    {
        ct.ThrowIfCancellationRequested();
        using var backend=JsonDocument.Parse(auxiliary["maomi.tokenizer.effective_tokenizer_json"],new JsonDocumentOptions{MaxDepth=16});
        using var categories=JsonDocument.Parse(auxiliary["maomi.tokenizer.scalar_categories_json"]);
        using var caseMaps=JsonDocument.Parse(auxiliary["maomi.tokenizer.scalar_case_maps_json"]);
        _nfc=new(auxiliary["maomi.tokenizer.nfc_tables_json"],ct);
        var vocabulary=new Dictionary<string,int>(248044,StringComparer.Ordinal);
        var model=backend.RootElement.GetProperty("model");
        foreach(var entry in model.GetProperty("vocab").EnumerateObject())
        { ct.ThrowIfCancellationRequested(); int id=entry.Value.GetInt32(); vocabulary.Add(entry.Name,id); _tokens[id]=entry.Name; }
        int next=256;
        for(int value=0;value<256;value++)
        {
            bool visible=value is >=33 and <=126 or >=161 and <=172 or >=174 and <=255;
            char c=(char)(visible?value:next++); _byteCharacters[value]=c; _characterBytes.Add(c,(byte)value);
            _byteIds[value]=vocabulary[c.ToString()];
        }
        var outputs=new HashSet<int>(); int rank=0;
        foreach(var pair in model.GetProperty("merges").EnumerateArray())
        {
            ct.ThrowIfCancellationRequested();
            string left, right;
            if (pair.ValueKind == JsonValueKind.String)
            {
                string text = pair.GetString()!;
                int split = text.IndexOf(' ');
                left = text[..split];
                right = text[(split + 1)..];
            }
            else { left = pair[0].GetString()!; right = pair[1].GetString()!; }
            int output=vocabulary[left+right];
            if(!outputs.Add(output)) throw IndexTranslateProfile.Error("merges","Repeated merge output.");
            _merges.Add(Pair(vocabulary[left],vocabulary[right]),new(rank++,output));
        }
        if(rank!=247587 || vocabulary.Count!=248044 || vocabulary.Count-outputs.Count!=457) throw IndexTranslateProfile.Error("BPE","Invalid BPE inventory.");
        // Upstream tokenizer.json has only 22 added tokens. The companion defines all 33.
        if (addedDecoder is { } decoder)
        {
            foreach (var item in decoder.EnumerateObject())
                AddToken(int.Parse(item.Name, CultureInfo.InvariantCulture), item.Value);
        }
        else
        {
            foreach (var item in backend.RootElement.GetProperty("added_tokens").EnumerateArray())
                AddToken(item.GetProperty("id").GetInt32(), item);
        }
        void AddToken(int id, JsonElement entry)
        {
            ct.ThrowIfCancellationRequested();
            string content=entry.GetProperty("content").GetString()!;
            _tokens[id]=content; _special[id]=entry.GetProperty("special").GetBoolean();
            AddedNode node=_addedRoot;
            foreach(char c in content) { if(!node.Children.TryGetValue(c,out var child)) node.Children.Add(c,child=new()); node=child; }
            node.Id=id;
        }
        foreach(var entry in categories.RootElement.GetProperty("patterns").EnumerateObject())
        { ct.ThrowIfCancellationRequested(); _categories.Add(entry.Name,entry.Value.GetProperty("ranges").EnumerateArray().Select(x=>(x[0].GetInt32(),x[1].GetInt32())).ToArray()); }
        foreach(var entry in caseMaps.RootElement.GetProperty("contractionRegexClasses").EnumerateObject())
        { ct.ThrowIfCancellationRequested(); _contraction.Add(entry.Name[0],entry.Value.EnumerateArray().Select(x=>x.GetInt32()).ToArray()); }
        InitializePrompt(auxiliary,caseMaps.RootElement,ct);
        ct.ThrowIfCancellationRequested();
    }
    internal int ByteId(int value)=>_byteIds[value];
    internal int MergeCount=>_merges.Count;
    private static ulong Pair(int a,int b)=>((ulong)(uint)a<<32)|(uint)b;
    internal string Normalize(string text,CancellationToken ct=default)
    {
        CheckUnicodeAndBytes(text,IndexTranslateProfile.MaximumRawBytes,ct);
        string normalized=_nfc.Normalize(text,ct);
        CheckUnicodeAndBytes(normalized,IndexTranslateProfile.MaximumNormalizedBytes,ct);
        return normalized;
    }
    internal int[] Encode(string text,CancellationToken ct=default)
    { CheckUnicodeAndBytes(text,IndexTranslateProfile.MaximumRawBytes,ct); return EncodeCore(text,ct); }
    private int[] EncodeCore(string text,CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested(); var result=new List<int>(); int start=0;
        for(int i=0;i<text.Length;)
        {
            ct.ThrowIfCancellationRequested(); AddedNode node=_addedRoot; int match=-1,end=i;
            for(int j=i;j<text.Length && node.Children.TryGetValue(text[j],out node!);j++) if(node.Id>=0){match=node.Id;end=j+1;}
            if(match>=0)
            {
                if(i>start) AppendOrdinary(text[start..i],result,ct);
                result.Add(match); i=start=end;
            }
            else i+=Rune.GetRuneAt(text,i).Utf16SequenceLength;
        }
        if(start<text.Length) AppendOrdinary(text[start..],result,ct);
        ct.ThrowIfCancellationRequested(); return result.ToArray();
    }
    private void AppendOrdinary(string text,List<int> result,CancellationToken ct)
    {
        foreach(string word in PreTokenizeNormalized(_nfc.Normalize(text,ct),ct)) AppendBpe(word,result,ct);
    }
    internal string[] PreTokenize(string text,CancellationToken ct=default)
    { return PreTokenizeNormalized(Normalize(text,ct),ct).Select(word=>Encoding.UTF8.GetString(TokenBytes(word))).ToArray(); }
    private string[] PreTokenizeNormalized(string text,CancellationToken ct)
    {
        int[] scalars=text.EnumerateRunes().Select(x=>x.Value).ToArray(); var words=new List<string>();
        Span<byte> bytes=stackalloc byte[4];
        for(int start=0;start<scalars.Length;)
        {
            ct.ThrowIfCancellationRequested(); int end=Match(scalars,start);
            if(end<=start) throw new InvalidOperationException("Qwen2 Split failed to cover a scalar.");
            var word=new StringBuilder(end-start);
            for(int j=start;j<end;j++) { ct.ThrowIfCancellationRequested(); int count=new Rune(scalars[j]).EncodeToUtf8(bytes); for(int k=0;k<count;k++) word.Append(_byteCharacters[bytes[k]]); }
            words.Add(word.ToString());start=end;
        }
        ct.ThrowIfCancellationRequested(); return words.ToArray();
    }
    private bool Category(int scalar,string name)
    {
        var ranges=_categories[name];int low=0,high=ranges.Length-1;
        while(low<=high) { int mid=(low+high)>>>1;if(scalar<ranges[mid].Start) high=mid-1;else if(scalar>ranges[mid].End) low=mid+1;else return true; }
        return false;
    }
    private bool IsCase(int value,char letter)=>Array.IndexOf(_contraction[letter],value)>=0;
    private int Match(int[] text,int start)
    {
        int end=text.Length,current=text[start],at;
        // Ordered contractions use frozen Rust simple-case equivalence, not Python lower.
        if(current==39 && start+1<end)
        {
            int c=text[start+1];
            foreach(char letter in "stmd") if(IsCase(c,letter)) return start+2;
            if(start+2<end && ((IsCase(c,'r')&&IsCase(text[start+2],'e')) || (IsCase(c,'v')&&IsCase(text[start+2],'e')) || (IsCase(c,'l')&&IsCase(text[start+2],'l')))) return start+3;
        }
        at=start;
        if(current is not 10 and not 13 && !Category(current,"L") && !Category(current,"N")) at++;
        int letters=at;
        while(at<end && Category(text[at],"L")) at++;
        if(at>letters) return at;
        if(Category(current,"N")) return start+1;
        at=start+(current==32?1:0); int punctuation=at;
        while(at<end && !Category(text[at],"Whitespace") && !Category(text[at],"L") && !Category(text[at],"N")) at++;
        if(at>punctuation){while(at<end && text[at] is 10 or 13)at++;return at;}
        at=start;int lastNewline=start;
        while(at<end && Category(text[at],"Whitespace")){if(text[at] is 10 or 13)lastNewline=at+1;at++;}
        if(lastNewline>start)return lastNewline;
        if(at==end || at-start<=1)return at;
        return at-1;
    }
    private byte[] TokenBytes(string text)
    {
        var bytes=new List<byte>(text.Length); Span<byte> buffer=stackalloc byte[4];
        foreach(var rune in text.EnumerateRunes())
        {
            if(rune.IsBmp && _characterBytes.TryGetValue((char)rune.Value,out byte value)) bytes.Add(value);
            else {int count=rune.EncodeToUtf8(buffer);for(int i=0;i<count;i++)bytes.Add(buffer[i]);}
        }
        return bytes.ToArray();
    }
    internal string Decode(ReadOnlySpan<int> ids,bool skipSpecial=true,CancellationToken ct=default)
    {
        ct.ThrowIfCancellationRequested(); var bytes=new List<byte>();
        foreach(int id in ids){ct.ThrowIfCancellationRequested();if((uint)id>=IndexTranslateProfile.VocabularySize)throw new ArgumentOutOfRangeException(nameof(ids));if(!skipSpecial||!_special[id])bytes.AddRange(DecodeBytes(id));}
        ct.ThrowIfCancellationRequested();string result=Encoding.UTF8.GetString(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(bytes));ct.ThrowIfCancellationRequested();return result;
    }
    private byte[] DecodeBytes(int id)
    {
        byte[]? bytes=Volatile.Read(ref _decodeBytes[id]);
        if(bytes is not null) return bytes;
        string? token=id<_tokens.Length?_tokens[id]:null;
        byte[] created=token is null?[]:TokenBytes(token);
        return Interlocked.CompareExchange(ref _decodeBytes[id],created,null)??created;
    }
    internal static void CheckUnicodeAndBytes(string text,int maximum,CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();ArgumentNullException.ThrowIfNull(text);
        if(text.Length>maximum)throw new EngineException(EngineError.InputLimitExceeded,"UTF8 input bound exceeded.","source");
        int bytes=0;
        for(int offset=0;offset<text.Length;)
        {
            ct.ThrowIfCancellationRequested();
            if(Rune.DecodeFromUtf16(text.AsSpan(offset),out Rune scalar,out int consumed)!=OperationStatus.Done)throw new ArgumentException("Invalid Unicode scalar sequence.",nameof(text));
            bytes+=scalar.Utf8SequenceLength;if(bytes>maximum)throw new EngineException(EngineError.InputLimitExceeded,"UTF8 input bound exceeded.","source");offset+=consumed;
        }
        ct.ThrowIfCancellationRequested();
    }
}
