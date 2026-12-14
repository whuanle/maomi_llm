using System.Text.Json.Nodes;
using Maomi.LLM.Runtime.Models.Translation.Plamo;

static partial class Suite
{
    internal static void SourceBoundaries(string export,string source,string evidence,string indexSha)
    {
        Directory.CreateDirectory(evidence);VerifyIdentity(Path.Combine(source,"index.json"),indexSha);
        using(var index=Read(source,"index.json"))foreach(var file in index.RootElement.GetProperty("files").EnumerateObject())VerifyFile(Path.Combine(source,file.Name),file.Value);
        using var reference=Read(source,"boundaries.json");var rows=reference.RootElement;
        var loader=Loader(PlamoProfile.ModelDigest,6L*1024*1024*1024);var owner=loader.Load(Path.Combine(export,"model.safetensors"));
        try
        {
            using(var lease=owner.AcquireSessionLease(PlamoTranslationRuntime.Instance))
            {
                lease.WithConstants(static (constants,rows)=>
                {
                    var tokenizer=constants.Tokenizer;
                    foreach(string key in new[]{"exact512","raw65536","rawShort"})
                    {
                        var row=rows.GetProperty(key);var result=tokenizer.Prepare(Text(row,"source"),Text(row,"sourceLanguage"),Text(row,"targetLanguage"));
                        Check.Equal(Text(row,"prompt"),result.Prompt,"source fullPFML "+key);Check.Sequence(Ids(row,"promptIds"),result.InputIds,"source exact inputIDs "+key);Check.Sequence(Ids(row,"sourceIds"),result.SourceIds,"source rawIDs "+key);
                    }
                    Check.Throws<ArgumentException>(()=>tokenizer.Prepare(Text(rows.GetProperty("over513"),"source")),"independent source exact513 refused");
                    Check.Throws<ArgumentException>(()=>tokenizer.Prepare(Text(rows.GetProperty("raw65537"),"source")),"independent source raw65537 refused");
                    foreach(var row in rows.GetProperty("invalidUtf16").EnumerateArray())
                    {
                        string invalid=new(row.GetProperty("sourceUtf16").EnumerateArray().Select(x=>(char)x.GetInt32()).ToArray());
                        Check.Throws<System.Text.EncoderFallbackException>(()=>tokenizer.Prepare(invalid),"source strict Unicode");
                    }
                    Check.Sequence(rows.GetProperty("publishedLanguages").EnumerateArray().Select(x=>x.GetString()!),tokenizer.Languages.Keys.Order(StringComparer.Ordinal),"source published53");
                },rows);
            }
            using(var session=owner.CreatePlamoTranslationSession(new(){MaxNewTokens=1}))
            {
                var row=rows.GetProperty("raw65536");var result=session.Run(new(Text(row,"source")));
                Check.Sequence(Ids(row,"promptIds").Append(1),result.TokenIds,"raw65536 real forward fullsource frozen IDs+forcedEOS1");
                Check.Equal(Ids(row,"sourceIds").Length,result.SourceTokenCount,"raw count separate fromPFML");Check.Equal(Ids(row,"promptIds").Length,result.CacheCount,"no forwardlastEOS");
            }
        }
        finally{owner.Dispose();}
        Check.Equal(0L,loader.Budget.ReservedBytes,"source boundary finalzero");
        File.WriteAllText(Path.Combine(evidence,"result.json"),new JsonObject{["status"]="PASS",["sourceIndexSha256"]=indexSha,["exactFormatted512"]=true,["exactFormatted513Refused"]=true,["raw65536ActualForward"]=true,["raw65537Refused"]=true,["strictUtf16"]=true,["published53"]=true,["normalized262144ReachableThroughProfile"]=false,["finalControlledBytes"]=loader.Budget.ReservedBytes}.ToJsonString());
        Console.WriteLine("PASS independently frozen source512/513/raw65536 real forward/raw65537/strictUTF16/languages/final0");
    }
}
