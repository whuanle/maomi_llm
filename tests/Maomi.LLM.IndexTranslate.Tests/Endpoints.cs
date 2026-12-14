using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

static partial class Suite
{
    internal static void EndpointAcceptance(string export,string output)
    {
        Directory.CreateDirectory(output);Provenance(output);var loader=Loader();using var model=loader.Load(Path.Combine(export,"model.safetensors"));var records=new List<object>();
        var runtime=model.CreateInferenceRuntime(new(){WorkerCount=1,MaxQueuedTasks=0,MaxSessions=2,MaxTerminalRecords=0});using var entered=new ManualResetEventSlim();using var release=new ManualResetEventSlim();
        var trace=new IndexCallbackTrace((p,_)=>{if(p==IndexTranslateCheckpoint.BeforePrefill){entered.Set();Check.True(release.Wait(TimeSpan.FromSeconds(30)),"admission endpoint release");}});
        var active=Traced(runtime,model,1,trace);var retry=runtime.CreateIndexTranslateTranslationSession(model,new(){MaxNewTokens=1});
        try
        {
            var first=active.Submit(new("Hello, world!"));Check.True(entered.Wait(TimeSpan.FromSeconds(30)),"actual active writer blocks zero-queue admission");var prior=retry.Snapshot;
            Check.ThrowsEngine(EngineError.BudgetExceeded,()=>retry.Submit(new("Hello, world!"),new(){ExpectedRevision=prior.Revision}),"post-reset admission rejection");var failed=retry.Snapshot;
            Check.True(failed.SequenceId!=prior.SequenceId && failed.Revision>prior.Revision && !failed.Busy && failed.CachedTokenCount==0,"post-reset admission failure snapshot");
            Check.ThrowsEngine(EngineError.StaleSessionRevision,()=>retry.Submit(new("Hello"),new(){ExpectedRevision=prior.Revision}),"failed admission requires new expected revision");Check.Equal(failed,retry.Snapshot,"stale retry no further reset");
            release.Set();var firstResult=IndexCompleted(first);var recovered=IndexCompleted(retry.Submit(new("Hello, world!"),new(){ExpectedRevision=failed.Revision}));Check.Sequence(firstResult.TokenIds,recovered.TokenIds,"correct post-reset retry exact fresh result");records.Add(new{caseName="post-reset-admission-correct-retry",prior,failed,recovered});
            var before=retry.Snapshot;Check.Throws<ArgumentException>(()=>retry.Submit(new(new string('a',65537))),"raw65537 submit reject");var after=retry.Snapshot;Check.True(after.Revision>before.Revision && after.SequenceId!=before.SequenceId && !after.Busy,"raw65537 bounded declaration rejection after independent reset");
            var malformed=retry.Submit(new("Hello\ud800")).Completion.GetAwaiter().GetResult();Check.Equal(InferenceTaskStatus.Failed,malformed.Status,"invalid surrogate actual program reject");Check.True(malformed.Output is null && retry.Snapshot.CachedTokenCount==0,"invalid surrogate actual Core rollback");
            var recoveredAgain=IndexCompleted(retry.Submit(new("Hello, world!")));Check.Sequence(recovered.TokenIds,recoveredAgain.TokenIds,"surrogate error recovery fresh operation");records.Add(new{caseName="raw65537-invalid-surrogate-recovery",before,after,malformed,recoveredAgain});
        }
        finally{release.Set();FinishRuntime(runtime);}
        model.Dispose();Check.Equal(0L,loader.Budget.ReservedBytes,"endpoint final controlled zero");Check.Equal(0,loader.Budget.ActiveSessions,"endpoint final leases zero");File.WriteAllText(Path.Combine(output,"results.json"),JsonSerializer.Serialize(records));File.WriteAllText(Path.Combine(output,"summary.json"),JsonSerializer.Serialize(new{passed=true,actualPostResetAdmissionCorrectRetry=true,raw65537Rejected=true,invalidSurrogateProgramRollbackAndRetry=true,finalControlledBytes=loader.Budget.ReservedBytes,finalLeases=loader.Budget.ActiveSessions}));Console.WriteLine("PASS actual post-reset admission failure/correct revision retry, raw65537, invalid surrogate rollback/retry and final zero");
    }
}
