using System.Buffers.Binary;
using System.Text;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Embedding.Encoders;
using static Maomi.LLM.Embedding.Community.Tests.FamilyHost;

namespace Maomi.LLM.Embedding.Community.Tests;

internal static class NegativeTests
{
    internal static void Run(string root)
    {
        var loader = Loader("paraphrase-multilingual-MiniLM-L12-v2");
        Code(() => loader.Load(Path.Combine(root, "multilingual-e5-small")), EngineError.UnsupportedProfile);
        Require(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0, "Wrong-family refusal resource leak.");
        using (var model = loader.Load(Path.Combine(root, "paraphrase-multilingual-MiniLM-L12-v2")))
        {
            long modelBytes = loader.Budget.ReservedBytes;
            Expect<EngineException>(() => FamilyHost.Program(model, "multilingual-e5-small"));
            var program = FamilyHost.Program(model, "paraphrase-multilingual-MiniLM-L12-v2");
            foreach (var options in new[] {
                new InferenceRuntimeOptions { WorkerCount = 1, MaxSessions = 1, MaxWorkspaceBytes = program.WorkspaceBytes - 1 },
                new InferenceRuntimeOptions { WorkerCount = 1, MaxSessions = 1, MaxOperationStateBytes = program.OperationStateBytes - 1 } })
            {
                var runtime = model.CreateInferenceRuntime(options);
                try
                {
                    var session = runtime.CreateSession(model, Adapter("paraphrase-multilingual-MiniLM-L12-v2"), program); long baseline = loader.Budget.ReservedBytes;
                    Code(() => session.Submit("hello"), EngineError.BudgetExceeded);
                    Require(loader.Budget.ReservedBytes == baseline && !session.Snapshot.Busy && runtime.ActiveTaskCount == 0, "Declaration refusal did not roll back.");
                }
                finally { Join(runtime.DisposeAsync()); }
            }
            Require(loader.Budget.ReservedBytes == modelBytes && loader.Budget.ActiveSessions == 0, "Admission runtime leak.");
            var foreign = Loader("paraphrase-multilingual-MiniLM-L12-v2");
            var foreignRuntime = new InferenceRuntime(foreign.Budget, new() { WorkerCount = 1 });
            try { Expect<ArgumentException>(() => foreignRuntime.CreateSession(model, Adapter("paraphrase-multilingual-MiniLM-L12-v2"), program)); }
            finally { Join(foreignRuntime.DisposeAsync()); foreign.CpuScheduler.Dispose(); }
            Require(foreign.Budget.ReservedBytes == 0 && foreign.Budget.ActiveSessions == 0, "Foreign budget refusal leaked.");
            using(var otherInstance=loader.Load(Path.Combine(root,"paraphrase-multilingual-MiniLM-L12-v2")))
            {
                var runtime=model.CreateInferenceRuntime(new(){WorkerCount=1,MaxSessions=1,MaxQueuedTasks=0,MaxTerminalRecords=0});
                try
                {
                    var session=runtime.CreateSession(otherInstance,Adapter("paraphrase-multilingual-MiniLM-L12-v2"),program);
                    var result=Join(session.Submit("hello").Completion);
                    Require(result.Status==InferenceTaskStatus.Failed&&result.Error?.Code==EngineError.UnsupportedProfile&&session.Snapshot.Revision==0,"Program crossed model-instance binding.");
                }
                finally{Join(runtime.DisposeAsync());}
            }
        }
        Require(loader.Budget.ReservedBytes == 0, "Negative host model leak."); loader.CpuScheduler.Dispose();
        var constrained=Loader("paraphrase-multilingual-MiniLM-L12-v2",Options() with {MaxControlledBytes=384L*1024*1024});
        Code(()=>constrained.Load(Path.Combine(root,"paraphrase-multilingual-MiniLM-L12-v2")),EngineError.BudgetExceeded);
        Require(constrained.Budget.ReservedBytes==0&&constrained.Budget.ActiveSessions==0,"Load admission refusal leaked.");constrained.CpuScheduler.Dispose();

        // This Core release permits one adapter per model_type; test and document the boundary.
        Expect<ArgumentException>(() => new ModelAdapterRegistry(Adapter("paraphrase-multilingual-MiniLM-L12-v2"), Adapter("multilingual-e5-small")));
        string temporary = Path.GetFullPath(Path.Combine(Path.GetTempPath(), "maomi-embedding-negative-" + Guid.NewGuid().ToString("N")));
        Require(temporary.StartsWith(Path.GetFullPath(Path.GetTempPath()), StringComparison.OrdinalIgnoreCase), "Temporary fixture containment.");
        Directory.CreateDirectory(temporary);
        try
        {
            string original = Path.Combine(root, "paraphrase-multilingual-MiniLM-L12-v2");
            foreach (string name in new[] { "config.json", "tokenizer.json" }) File.Copy(Path.Combine(original, name), Path.Combine(temporary, name));
            string sourceModel = Path.Combine(original, "model.safetensors"), fixture = Path.Combine(temporary, "model.safetensors");
            byte[] header;
            using (var source = File.OpenRead(sourceModel))
            {
                Span<byte> size = stackalloc byte[8]; source.ReadExactly(size);
                header = new byte[checked((int)BinaryPrimitives.ReadUInt64LittleEndian(size))]; source.ReadExactly(header);
                string json = Encoding.UTF8.GetString(header).Replace("embeddings.LayerNorm.bias", "embeddings.LayerNorm.biax", StringComparison.Ordinal);
                byte[] changed = Encoding.UTF8.GetBytes(json); Require(changed.Length == header.Length, "Fixture offset preservation.");
                using var target = File.Create(fixture); target.Write(size); target.Write(changed); target.SetLength(source.Length);
            }
            var negative = Loader("paraphrase-multilingual-MiniLM-L12-v2");
            void Reject(EngineError code)
            {
                Code(() => negative.Load(fixture), code);
                Require(negative.Budget.ReservedBytes == 0 && negative.Budget.ActiveSessions == 0, "Malformed source leak.");
            }
            Reject(EngineError.InvalidModelSchema);
            File.WriteAllText(Path.Combine(temporary, "config.json"), "{\"model_type\":\"bert\",\"hidden_size\":768}"); Reject(EngineError.UnsupportedProfile);
            File.Copy(Path.Combine(original, "config.json"), Path.Combine(temporary, "config.json"), true);
            File.WriteAllText(Path.Combine(temporary, "tokenizer.json"), "{}"); Reject(EngineError.UnsupportedProfile);
            File.Copy(Path.Combine(original, "tokenizer.json"), Path.Combine(temporary, "tokenizer.json"), true);
            File.Delete(Path.Combine(temporary, "tokenizer.json")); Reject(EngineError.IoError);
            negative.CpuScheduler.Dispose();
        }
        finally { Directory.Delete(temporary, recursive: true); }
        Console.WriteLine("PASS negative family/config/tokenizer/weight-schema/missing-assets/budget/declarations/registry-boundary resources=0");
    }
    private static T Expect<T>(Action action) where T : Exception
    { try { action(); } catch (T e) { return e; } throw new InvalidDataException("Expected " + typeof(T).Name); }
}
