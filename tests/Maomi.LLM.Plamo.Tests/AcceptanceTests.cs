using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Nodes;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Translation.Plamo;

static partial class Suite
{
    internal static void Acceptance(string export,string references,string evidence)
    {
        Directory.CreateDirectory(evidence);
        VerifyIdentity(Path.Combine(references,"task1-release-v2.json"),"48ecb5269a3afca64069ec257bb274e05acf80759191936bffb51d63be10f4f3");
        VerifyIdentity(Path.Combine(references,"reference-v1/index.json"),"5490cb20b2263243b1c3ebe34520c8b3b1d7d92939dfb4e1b66c5322ed840ff8");
        using(var index=Read(Path.Combine(references,"reference-v1"),"index.json"))
            foreach(var file in index.RootElement.GetProperty("files").EnumerateObject())VerifyFile(Path.Combine(references,"reference-v1",file.Name),file.Value);
        var loader=Loader(PlamoProfile.ModelDigest,6L*1024*1024*1024);
        var owner=loader.Load(Path.Combine(export,"model.safetensors"));
        var outputs=new JsonArray();
        try
        {
            using var truth=Read(Path.Combine(references,"reference-v1"),"predictions.json");
            var trace=new AcceptanceTrace();
            using(var session=PlamoTranslationSession.Create(owner,new(),trace))
            {
                foreach(var row in truth.RootElement.GetProperty("translations").EnumerateArray().Concat(truth.RootElement.GetProperty("multilingualParityOnly").EnumerateArray()))
                {
                    trace.Clear(); var before=session.Snapshot; var clock=Stopwatch.StartNew();
                    var result=session.Run(new(Text(row,"source"),row.GetProperty("sourceLanguage").GetString(),Text(row,"targetLanguage")));
                    clock.Stop();
                    string id=row.TryGetProperty("id",out var v)?v.GetString()!:Text(row,"sourceLanguage")+"-"+Text(row,"targetLanguage");
                    AssertFull(row,result,id); Check.Sequence(Ids(row,"forwardIds"),trace.Forwarded,"all actual Core IDs "+id);
                    Check.Sequence(Ids(row,"promptIds"),trace.Prompt,"full input IDs "+id);
                    Check.Equal(result.GeneratedTokenCount,trace.Steps.Count,"one complete forward per sample "+id);
                    Check.Equal(result.InputTokenCount,trace.Steps[0],"prefill valid length "+id);
                    Check.Sequence(Enumerable.Range(result.InputTokenCount,result.GeneratedTokenCount),trace.Steps,"cache evolution "+id);
                    Check.True(before.SequenceId!=session.Snapshot.SequenceId,"independent reset "+id);
                    Check.Equal(result.CacheCount,session.Snapshot.CachedTokenCount,"committed length "+id);
                    var item=FullOutput(id,result,clock.Elapsed.TotalSeconds,trace.Forwarded);
                    outputs.Add((JsonNode)item); File.AppendAllText(Path.Combine(evidence,"outputs.jsonl"),item.ToJsonString()+Environment.NewLine);
                    Console.WriteLine($"PASS {id} {result.InputTokenCount}+{result.GeneratedTokenCount} cache={result.CacheCount} {clock.Elapsed.TotalSeconds:F3}s");
                }
            }
            Check.Equal(60,outputs.Count,"full original 56 quality +4 parity requests");
            using(var limited=owner.CreatePlamoTranslationSession(new(){MaxNewTokens=1}))
            { var result=limited.Run(new("Hello, world!")); AssertFull(truth.RootElement.GetProperty("forcedEosLimitOne"),result,"forced-limit-one"); outputs.Add((JsonNode)FullOutput("forced-limit-one",result,0,result.TokenIds.Take(result.CacheCount))); }
            File.WriteAllText(Path.Combine(evidence,"outputs.json"),outputs.ToJsonString(new JsonSerializerOptions{WriteIndented=true}));
        }
        finally { owner.Dispose(); }
        Check.Equal(0L,loader.Budget.ReservedBytes,"acceptance final controlled bytes zero");
        Check.Equal(0,loader.Budget.ActiveSessions,"acceptance final sessions zero");
        File.WriteAllText(Path.Combine(evidence,"result.json"),new JsonObject{["status"]="PASS",["originalRequests"]=60,["forcedLimitOne"]=true,["finalControlledBytes"]=loader.Budget.ReservedBytes,["finalActiveSessions"]=loader.Budget.ActiveSessions}.ToJsonString());
    }
    private static void AssertFull(JsonElement row,PlamoTranslationResult result,string id)
    {
        Check.Sequence(Ids(row,"tokenIds"),result.TokenIds,"all tokens "+id);
        Check.Sequence(Ids(row,"generatedTokenIds"),result.GeneratedTokenIds,"generated tokens "+id);
        Check.Equal(Text(row,"output"),result.Text,"complete text "+id);
        Check.Equal(row.GetProperty("sourceTokenCount").GetInt32(),result.SourceTokenCount,"source count "+id);
        Check.Equal(row.GetProperty("inputCount").GetInt32(),result.InputTokenCount,"formatted count "+id);
        Check.Equal(row.GetProperty("generatedCount").GetInt32(),result.GeneratedTokenCount,"generated count "+id);
        Check.Equal(row.GetProperty("cacheCount").GetInt32(),result.CacheCount,"cache count "+id);
        Check.Equal(row.GetProperty("forcedEosProcessorApplied").GetBoolean(),result.ForcedEos,"forced EOS "+id);
        Check.Equal(result.ForcedEos,result.ReachedTokenLimit,"limit flag "+id);
        Check.True(result.GeneratedTokenIds[^1] is 1 or 16,"natural or canonical stop "+id);
        Check.Equal(result.InputTokenCount+result.GeneratedTokenCount-1,result.CacheCount,"last sample never forwarded "+id);
    }
    private static JsonObject FullOutput(string id,PlamoTranslationResult result,double seconds,IEnumerable<int> forwarded)=>new()
    {
        ["id"]=id,["output"]=result.Text,["tokenIds"]=ArrayIds(result.TokenIds),["generatedTokenIds"]=ArrayIds(result.GeneratedTokenIds),
        ["promptIds"]=ArrayIds(result.TokenIds.Take(result.InputTokenCount)),["forwardIds"]=ArrayIds(forwarded),
        ["sourceTokenCount"]=result.SourceTokenCount,["inputCount"]=result.InputTokenCount,["generatedCount"]=result.GeneratedTokenCount,
        ["cacheCount"]=result.CacheCount,["forcedEosProcessorApplied"]=result.ForcedEos,["reachedTokenLimit"]=result.ReachedTokenLimit,["seconds"]=seconds
    };
    private static JsonArray ArrayIds(IEnumerable<int> values)=>new(values.Select(x=>(JsonNode?)JsonValue.Create(x)).ToArray());
    private sealed class AcceptanceTrace:IPlamoTrace
    {
        internal int[] Prompt=[],Forwarded=[]; internal List<int> Steps=[];
        public void Tokens(ReadOnlySpan<int> ids)=>Prompt=ids.ToArray();
        public void CachedInputs(ReadOnlySpan<int> ids)=>Forwarded=ids.ToArray();
        public void Step(InferenceTaskId id,string stage,int count)=>Steps.Add(count);
        internal void Clear(){Prompt=[];Forwarded=[];Steps.Clear();}
    }
}
