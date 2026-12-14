using System.Diagnostics;
using System.Text.Json;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

static partial class Suite
{
    internal static void Acceptance(string export,string source,string output)
    {
        Directory.CreateDirectory(output); Provenance(output);
        Identity(Path.Combine(source,"reference-v1/index.json"),"bd533e434f8a66d9d3f0bc7c23ce2cce833ef59da970c75c0f8b5c1e9f7c7444");
        using var index=Read(Path.Combine(source,"reference-v1"),"index.json");
        var loader=Loader(); using var model=loader.Load(Path.Combine(export,"model.safetensors"));
        using var records=new StreamWriter(Path.Combine(output,"results.jsonl")){AutoFlush=true};
        var timer=Stopwatch.StartNew();
        var trace=new AcceptanceTrace();
        using(var session=IndexTranslateTranslationSession.Create(model,new(),trace))
        using(var max1=IndexTranslateTranslationSession.Create(model,new(){MaxNewTokens=1},trace))
        {
            for(int n=1;n<=60;n++)
            {
                string name=$"prediction-{n:00}.json";
                VerifyFile(Path.Combine(source,"reference-v1",name),index.RootElement.GetProperty("files").GetProperty(name));
                using var doc=Read(Path.Combine(source,"reference-v1"),name);var row=doc.RootElement;
                var request=new IndexTranslateTranslationRequest(Text(row,"source"),Text(row,"sourceLanguage"),Text(row,"targetLanguage"));
                trace.Clear();var watch=Stopwatch.StartNew();var result=session.Run(request);
                Check.Sequence(Ids(row,"tokenIds"),result.TokenIds,"full60 whole "+name);
                Check.Sequence(Ids(row,"generatedTokenIds"),result.GeneratedTokenIds,"full60 generated "+name);
                Check.Sequence(result.TokenIds.Take(result.CacheCount),trace.Cached,"full60 forwarded actual Core IDs "+name);
                Check.Equal(Text(row,"output"),result.Text,"full60 output "+name);
                Check.Equal(row.GetProperty("sourceTokenCount").GetInt32(),result.SourceTokenCount,"full60 source count "+name);
                Check.Equal(row.GetProperty("inputCount").GetInt32(),result.InputTokenCount,"full60 input count "+name);
                Check.Equal(row.GetProperty("cacheCount").GetInt32(),result.CacheCount,"full60 cache count "+name);
                Check.Equal(row.GetProperty("forcedEosProcessorApplied").GetBoolean(),result.ForcedEos,"full60 forced flag "+name);
                Check.Equal(result.ForcedEos,result.ReachedTokenLimit,"full60 limit flag "+name);
                Check.Equal(result.InputTokenCount+result.GeneratedTokenCount-1,result.CacheCount,"full60 EOS unforwarded "+name);
                Check.True(result.GeneratedTokenIds[^1] is 248044 or 248046,"full60 final EOS "+name);
                Check.Sequence(Enumerable.Range(1,result.GeneratedTokenCount).Select(g=>result.InputTokenCount+g-1),trace.CacheCounts,"full60 all forward lengths "+name);
                records.WriteLine(JsonSerializer.Serialize(new{prediction=n,mode="complete",seconds=watch.Elapsed.TotalSeconds,result,forwardedIds=trace.Cached,cacheCounts=trace.CacheCounts.ToArray()}));
                trace.Clear();watch.Restart();var bounded=max1.Run(request);
                Check.Sequence(new[]{248044},bounded.GeneratedTokenIds,"all60 max1 forced EOS "+name);
                Check.Sequence(Ids(row,"promptIds").Append(248044),bounded.TokenIds,"all60 max1 whole "+name);
                Check.Sequence(Ids(row,"promptIds"),trace.Cached,"all60 max1 actual forwarded "+name);
                Check.True(bounded.ForcedEos && bounded.ReachedTokenLimit,"all60 max1 flags "+name);
                Check.Equal(result.InputTokenCount,bounded.CacheCount,"all60 max1 cache "+name);
                Check.Equal(result.SourceTokenCount,bounded.SourceTokenCount,"all60 max1 source "+name);
                records.WriteLine(JsonSerializer.Serialize(new{prediction=n,mode="max1",seconds=watch.Elapsed.TotalSeconds,result=bounded,forwardedIds=trace.Cached,cacheCounts=trace.CacheCounts.ToArray()}));
                Console.WriteLine($"PASS full60 {n:00} complete={result.GeneratedTokenCount} max1 elapsed={timer.Elapsed}");
            }
        }
        model.Dispose();Check.Equal(0L,loader.Budget.ReservedBytes,"full60 final controlled zero");Check.Equal(0,loader.Budget.ActiveSessions,"full60 final leases zero");
        File.WriteAllText(Path.Combine(output,"summary.json"),JsonSerializer.Serialize(new{complete=60,max1=60,seconds=timer.Elapsed.TotalSeconds,finalControlledBytes=loader.Budget.ReservedBytes,finalLeases=loader.Budget.ActiveSessions}));
    }
    private sealed class AcceptanceTrace:IIndexTranslateTrace
    {
        internal int[] Cached=[];internal readonly List<int> CacheCounts=[];
        internal void Clear(){Cached=[];CacheCounts.Clear();}
        public void CachedInputs(ReadOnlySpan<int> ids)=>Cached=ids.ToArray();
        public void Step(Maomi.LLM.Runtime.Inference.InferenceTaskId id,string stage,int cacheCount)=>CacheCounts.Add(cacheCount);
    }
}
