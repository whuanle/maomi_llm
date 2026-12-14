using System.Text.Json;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Embedding.Encoders;
using static Maomi.LLM.Embedding.Community.Tests.FamilyHost;

namespace Maomi.LLM.Embedding.Community.Tests;
internal static class TokenizerTests
{
    private sealed class StopAfterTokens : IEncoderObserver
    {
        internal TokenCase Expected=null!;
        internal int Index;
        internal bool Matched;
        public void Tokens(ReadOnlySpan<int> ids,bool truncated)
        {
            Require(ids.SequenceEqual(Expected.Ids)&&truncated==Expected.Truncated,
                $"Tokenizer edge case {Index}: actual=[{string.Join(',',ids.ToArray())}], expected=[{string.Join(',',Expected.Ids)}], text={JsonSerializer.Serialize(Expected.Text,ReferenceJson.Default.String)}");
            Matched=true;throw new StopException();
        }
        public void Hidden(int layer,ReadOnlySpan<float> hidden,int tokens,int width)=>throw new InvalidOperationException("Observer stop failed.");
    }
    private sealed class StopException : Exception;
    internal static void Run(string root,string vectors)
    {
        foreach(string id in Models)
        {
            var cases=JsonSerializer.Deserialize(File.ReadAllText(Path.Combine(vectors,id+".json")),ReferenceJson.Default.TokenCaseArray)!;
            var loader=Loader(id);using var model=loader.Load(Path.Combine(root,id));
            var runtime=model.CreateInferenceRuntime(new(){WorkerCount=1,MaxSessions=1,MaxQueuedTasks=0,MaxTerminalRecords=0});
            var observer=new StopAfterTokens();
            try
            {
                var session=runtime.CreateSession(model,Adapter(id),FamilyHost.Program(model,id,observer:observer));
                foreach(var item in cases)
                {
                    observer.Expected=item;observer.Matched=false;
                    var result=Join(session.Submit(item.Text).Completion);
                    Require(observer.Matched&&result.Status==InferenceTaskStatus.Failed&&session.Snapshot.Revision==0,
                        $"Tokenizer {id}/{observer.Index}: {result.Error}");observer.Index++;
                }
            }
            finally{Join(runtime.DisposeAsync());model.Dispose();}
            Require(loader.Budget.ReservedBytes==0&&loader.Budget.ActiveSessions==0,"Tokenizer ledger");loader.CpuScheduler.Dispose();
            Console.WriteLine($"PASS tokenizer {id} independent_cases={cases.Length} resources=0");
        }
    }
}
internal sealed class TokenCase
{
    public required string Text {get;init;}
    public required int[] Ids {get;init;}
    public bool Truncated {get;init;}
}
