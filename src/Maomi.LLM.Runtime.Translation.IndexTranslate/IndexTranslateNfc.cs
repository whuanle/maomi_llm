using System.Globalization;
using System.Text;
using System.Text.Json;

namespace Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

/// <summary>Frozen Rust canonical decomposition, relative CCC ranks and composition,
/// with algorithmic Hangul. No process Unicode database participates.</summary>
internal sealed class IndexTranslateNfc
{
    private readonly Dictionary<int,int[]> _decomposition=new(2060);
    private readonly Dictionary<int,int> _ranks=new(810);
    private readonly Dictionary<ulong,int> _composition=new(940);
    internal IndexTranslateNfc(ReadOnlyMemory<byte> bytes,CancellationToken ct)
    {
        using var json=JsonDocument.Parse(bytes);
        foreach(var f in json.RootElement.GetProperty("decompositions").EnumerateObject())
        { ct.ThrowIfCancellationRequested(); _decomposition.Add(int.Parse(f.Name,CultureInfo.InvariantCulture),f.Value.EnumerateArray().Select(x=>x.GetInt32()).ToArray()); }
        foreach(var f in json.RootElement.GetProperty("combiningClassRanks").EnumerateObject())
        { ct.ThrowIfCancellationRequested(); _ranks.Add(int.Parse(f.Name,CultureInfo.InvariantCulture),f.Value.GetInt32()); }
        foreach(var f in json.RootElement.GetProperty("compositionPairs").EnumerateArray())
        { ct.ThrowIfCancellationRequested(); _composition.Add(Pair(f[0].GetInt32(),f[1].GetInt32()),f[2].GetInt32()); }
    }
    private static ulong Pair(int a,int b)=>((ulong)(uint)a<<32)|(uint)b;
    private int Rank(int scalar)=>_ranks.GetValueOrDefault(scalar);
    private int Compose(int a,int b)
    {
        int l=a-0x1100,v=b-0x1161;
        if((uint)l<19 && (uint)v<21) return 0xac00+(l*21+v)*28;
        int s=a-0xac00,t=b-0x11a7;
        if((uint)s<11172 && s%28==0 && t>0 && t<28) return a+t;
        return _composition.GetValueOrDefault(Pair(a,b),-1);
    }
    internal string Normalize(string text,CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        var decomposed=new List<int>(text.Length);
        foreach(var rune in text.EnumerateRunes())
        {
            ct.ThrowIfCancellationRequested();
            int s=rune.Value-0xac00;
            if((uint)s<11172)
            {
                decomposed.Add(0x1100+s/588); decomposed.Add(0x1161+s/28%21);
                if(s%28!=0) decomposed.Add(0x11a7+s%28);
            }
            else if(_decomposition.TryGetValue(rune.Value,out var expansion)) decomposed.AddRange(expansion);
            else decomposed.Add(rune.Value);
        }
        // Stable O(n log n) sorting per nonstarter segment, including leading marks.
        // Original index makes Array.Sort stability explicit for equal classes.
        for(int start=0;start<decomposed.Count;)
        {
            ct.ThrowIfCancellationRequested();
            if(Rank(decomposed[start])==0) start++;
            int end=start;
            while(end<decomposed.Count && Rank(decomposed[end])!=0) { if((end&255)==0) ct.ThrowIfCancellationRequested(); end++; }
            if(end-start>1)
            {
                var marks=new (int Rank,int Index,int Scalar)[end-start];
                for(int i=start;i<end;i++) marks[i-start]=(Rank(decomposed[i]),i,decomposed[i]);
                Array.Sort(marks,static(a,b)=>a.Rank!=b.Rank?a.Rank.CompareTo(b.Rank):a.Index.CompareTo(b.Index));
                ct.ThrowIfCancellationRequested();
                for(int i=start;i<end;i++) decomposed[i]=marks[i-start].Scalar;
            }
            start=end;
        }
        var result=new List<int>(decomposed.Count);
        int starter=-1,lastRank=0;
        foreach(int scalar in decomposed)
        {
            ct.ThrowIfCancellationRequested(); int rank=Rank(scalar);
            int composed=starter>=0 && (lastRank==0 || lastRank<rank)?Compose(result[starter],scalar):-1;
            if(composed>=0) result[starter]=composed;
            else { if(rank==0) starter=result.Count; result.Add(scalar); lastRank=rank; }
        }
        var output=new StringBuilder(result.Count);
        foreach(int scalar in result) { ct.ThrowIfCancellationRequested(); output.Append(new Rune(scalar)); }
        ct.ThrowIfCancellationRequested();
        return output.ToString();
    }
}
