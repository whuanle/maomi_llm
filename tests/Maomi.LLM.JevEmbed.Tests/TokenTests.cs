using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

namespace Maomi.LLM.JevEmbed.Tests;

internal static class TokenTests
{
    internal static void Run(string folder,JevEmbedSpec spec,string auditPath,TestReport report)
    {
        string id=Path.GetFileName(folder); using var tokenizer=new QwenTokenizer(Assets.Read(Assets.Child(folder,"tokenizer.json"),12*1024*1024,spec.TokenizerHash),default);
        using var audit=Assets.Json(auditPath,"4d0c8b50a727c7ab2866e7ac704e6a5ecb32003233a6eca2de7d800af72d7cbd");
        var profile=audit.RootElement.GetProperty("profiles").GetProperty(id);
        foreach(var c in profile.GetProperty("cases").EnumerateArray())
        {
            string name=c.GetProperty("name").GetString()!;
            Program.Check(report,id+"/tokenizer/"+name,()=>
            {
                string input=c.GetProperty("text").GetString()!; int[] buffer=new int[1024];
                int count=tokenizer.Encode(input,buffer,false,out bool truncated,out int total,default);
                Program.Require(buffer.AsSpan(0,count).SequenceEqual(Ints(c,"st_ids")),"ST token IDs differ.");
                Program.Require(total==c.GetProperty("st_original_total_tokens").GetInt32() && truncated==c.GetProperty("truncated").GetBoolean(),"Total/truncation differs.");
                int raw=tokenizer.Encode(input,buffer,false,out _,out _,default,false);
                int[] expectedRaw=Ints(c,"raw_ids");
                if(expectedRaw.Length>1024) expectedRaw=expectedRaw.Take(1023).Append(QwenTokenizer.EosId).ToArray();
                Program.Require(buffer.AsSpan(0,raw).SequenceEqual(expectedRaw),"Raw token IDs differ.");
                var splits=c.GetProperty("raw_pretokenizer_split_only");
                if(splits.ValueKind==JsonValueKind.Array)
                {
                    string[] pieces=QwenPreTokenizer.Split(input,new UnicodeCategories());
                    Program.Require(pieces.SequenceEqual(splits.EnumerateArray().Select(x=>x[0].GetString()!)),"Raw regex pieces differ.");
                }
            });
        }
        int added=0;
        foreach(var c in profile.GetProperty("added_token_cases").EnumerateArray())
        {
            string name=id+"/added-token/"+added++;
            Program.Check(report,name,()=> { int[] buffer=new int[1024]; int count=tokenizer.Encode(c.GetProperty("text").GetString()!,buffer,false,out _,out _,default,false); Program.Require(buffer.AsSpan(0,count).SequenceEqual(Ints(c,"ids")),"Added token differs."); });
        }
        using var boundaries=Assets.Json(Assets.Child(folder,"maomi/reference/tokenizer-boundaries.json"));
        foreach(var c in boundaries.RootElement.EnumerateArray())
        {
            string text=c.GetProperty("text").GetString()!; int content=c.GetProperty("content_tokens").GetInt32();
            Program.Check(report,id+"/boundary/"+content,()=>
            { int[] buffer=new int[1024]; int count=tokenizer.Encode(text,buffer,false,out bool truncated,out int total,default); Program.Require(buffer.AsSpan(0,count).SequenceEqual(Ints(c,"ids")) && total==c.GetProperty("original_total_tokens").GetInt32() && truncated==c.GetProperty("truncated").GetBoolean(),"Boundary IDs/total/truncation differs."); if(truncated) Program.Engine(EngineError.InputLimitExceeded,()=>tokenizer.Encode(text,buffer,true,out _,out _,default)); else Program.Require(tokenizer.Encode(text,buffer,true,out _,out _,default)==count,"Exact boundary rejected."); });
        }
        Program.Check(report,id+"/invalid-surrogate-and-recovery",()=>
        {
            int[] buffer=new int[1024]; foreach(string input in new[] { "\uD800","\uDC00","x\uD800y",string.Concat(Enumerable.Repeat("word ",1024))+"\uDFFF" }) Program.Throws<ArgumentException>(()=>tokenizer.Encode(input,buffer,false,out _,out _,default));
            Program.Require(tokenizer.Encode("hello",buffer,false,out _,out _,default)==2,"Recovery failed.");
        });
        Program.Check(report,id+"/byte-bounds-and-cancellation",()=>
        {
            int[] buffer=new int[1024]; Program.Engine(EngineError.InputLimitExceeded,()=>tokenizer.Encode(new string('x',65537),buffer,false,out _,out _,default));
            Program.Engine(EngineError.InputLimitExceeded,()=>tokenizer.Encode(new string('界',21846),buffer,false,out _,out _,default));
            // U+0344 NFC decomposes to U+0308 U+0301: raw fits, normalized UTF-8 exceeds the bound.
            Program.Engine(EngineError.InputLimitExceeded,()=>tokenizer.Encode(new string('\u0344',21846),buffer,false,out _,out _,default));
            using var cancelled=new CancellationTokenSource(); cancelled.Cancel(); Program.Throws<OperationCanceledException>(()=>tokenizer.Encode("hello",buffer,false,out _,out _,cancelled.Token));
            Program.Require(tokenizer.Encode("",buffer,false,out bool truncated,out int total,default)==1&&!truncated&&total==1&&buffer[0]==151643,"Empty/recovery failed.");
        });
    }
    internal static int[] Ints(JsonElement c,string property)=>c.GetProperty(property).EnumerateArray().Select(x=>x.GetInt32()).ToArray();
}
