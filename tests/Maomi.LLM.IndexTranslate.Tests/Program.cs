using System.Collections;
using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

try
{
    if (args is ["--q4-weights" or "--q6-weights" or "--q8-weights", var weightsFile])
    {
        Suite.CheckQuantizedWeights(weightsFile, args[0] switch { "--q4-weights" => 12u, "--q6-weights" => 14u, _ => 8u });
        return 0;
    }
    if (args is ["--quant-file", var quantized]) { Suite.CheckQuantizedFile(quantized, "maomiindextranslate"); return 0; }
    if (args is ["--batch", var batchRoot]) { Suite.CheckBatch(batchRoot).GetAwaiter().GetResult(); return 0; }
    if (args is ["--continuous", var continuousRoot]) { await Suite.CheckContinuous(continuousRoot); return 0; }
    if (args is ["--heads"]) { Suite.CheckHeads(); return 0; }
    if (args is ["--cross-chunk", var modelRoot, var hashes]) { Suite.CrossChunk(modelRoot, hashes); return 0; }
    if (args is ["--state-contracts", var modelDir, var outputDir]) { Suite.StateContracts(modelDir, outputDir); return 0; }
    if (args is ["--state"]) { Suite.CheckState(); return 0; }
    if (args is ["--state-benchmark", var export]) { Suite.BenchmarkState(export); return 0; }
    if (args is ["--workspace"])
    {
        var b = new IndexTranslateBuffers(new byte[IndexTranslateBuffers.Bytes]);
        Check.True(!b.BatchLogits(3).Overlaps(b.Norm(3)) && !b.BatchLogits(3).Overlaps(b.Tile), "batch logits");
        const int n = IndexTranslateBuffers.Rows, total = IndexTranslateBuffers.CacheRows;
        var qkv = b.WideB(n)[..(n * 3072)];
        Check.True(!qkv.Overlaps(b.CachedKeys(total)) && !b.CachedKeys(total).Overlaps(b.CachedValues(total)) &&
            !b.CachedValues(total).Overlaps(b.A(n)), "full attention cache extent");
        Check.True(!b.WideB(n + 3).Overlaps(b.A(n)) && !b.WideB(n + 3).Overlaps(b.Attended(n)), "convolution tail");
        Check.True(!b.Z(n).Overlaps(b.Attended(n)) && !b.Chunk.Overlaps(b.B(n)) &&
            !b.Attended(n).Overlaps(b.Projected(n)), "linear layer output");
        Check.True(!b.Logits.Overlaps(b.Norm(n)) && !b.Logits.Overlaps(b.SavedLogits) &&
            !b.SavedLogits.Overlaps(b.Tile) && !b.SavedLogits.Overlaps(b.Scores), "full-prefix diagnostic");
        Console.WriteLine("PASS IndexTranslate maximum workspace layout");
        return 0;
    }
    if(args[0]=="--endpoint-acceptance")Suite.EndpointAcceptance(Path.GetFullPath(args[1]),Path.GetFullPath(args[2]));
    else if(args[0]=="--audit-build")Suite.AuditBuild(Path.GetFullPath(args[1]),args.Skip(2).Select(Path.GetFullPath).ToArray());
    else if(args[0]=="--runtime-acceptance")Suite.RuntimeAcceptance(Path.GetFullPath(args[1]),Path.GetFullPath(args[2]));
    else if(args[0]=="--capacity")Suite.Capacity(Path.GetFullPath(args[1]),Path.GetFullPath(args[2]),Path.GetFullPath(args[3]));
    else if(args[0]=="--acceptance")Suite.Acceptance(Path.GetFullPath(args[1]),Path.GetFullPath(args[2]),Path.GetFullPath(args[3]));
    else if(args[0] is "--network" or "--network-parallel")
        Suite.Network(Path.GetFullPath(args[1]),Path.GetFullPath(args[2]),Path.GetFullPath(args[3]),args[0]=="--network-parallel");
    else if(args[0]=="--network-contracts")Suite.NetworkContracts(Path.GetFullPath(args[1]),Path.GetFullPath(args[2]),Path.GetFullPath(args[3]));
    else if(args[0]=="--network-final")Suite.NetworkFinal(Path.GetFullPath(args[1]),Path.GetFullPath(args[2]));
    else Suite.Run(Path.GetFullPath(args[0]),Path.GetFullPath(args[1]),Path.GetFullPath(args[2]));
    return 0;
}
catch(Exception ex){Console.Error.WriteLine(ex);return 1;}

static partial class Suite
{
    internal static void Run(string export,string source,string output)
    {
        Directory.CreateDirectory(output);
        Provenance(output);
        Authenticate(source);
        ConfigControls(export,source,output);
        var loader=Loader();string path=Path.Combine(export,"model.safetensors");
        long before=GC.GetTotalAllocatedBytes(true);var timer=Stopwatch.StartNew();
        var inspect=loader.Inspect(path);
        Check.Equal(SupportStatus.Supported,inspect.Capability.Compute,"public inspect");
        Check.Equal(332,inspect.Tensors.Count,"332 unique tensors");
        Check.Equal(0L,loader.Budget.ReservedBytes,"inspect cleanup");
        long inspectAllocation=GC.GetTotalAllocatedBytes(true)-before;
        before=GC.GetTotalAllocatedBytes(true);
        using var owner=loader.Load(path);
        long loadAllocation=GC.GetTotalAllocatedBytes(true)-before;
        Check.Equal("maomiindextranslate",owner.Descriptor.Architecture,"explicit architecture");
        Check.Equal(3784288758UL,owner.Descriptor.FileBytes!.Value,"model bytes");
        Check.Equal(IndexTranslateProfile.ConstantAllowance,owner.Descriptor.EstimatedConstantBytes!.Value,"constant allowance");
        using var lease=owner.AcquireSessionLease(IndexTranslateRuntime.Instance);
        Check.Equal(0UL,lease.Profile.SessionWorkspaceBytes,"zero foundation workspace");
        lease.WithConstants((constants,_)=>Codec(constants.Tokenizer,source),0);
        var snapshot=IndexTranslateCodec.Prepare(owner," Hello ");
        int first=snapshot.PromptIds[0];snapshot.PromptIds.ToArray()[0]=-1;
        Check.Equal(first,snapshot.PromptIds[0],"snapshot copy");
        Check.True((object)snapshot.PromptIds is not ICollection,"no SyncRoot array exposure");
        Check.Equal(1,snapshot.SourceTokenCount,"trimmed source count");
        Check.True(snapshot.RawSourceIds.Count>snapshot.SourceIds.Count,"raw count distinct");
        IndexTranslateConstants? captured=null;lease.WithConstants((constants,_)=>captured=constants,0);
        owner.Dispose();
        Check.Equal(owner.ControlledBytes,loader.Budget.ReservedBytes,"live lease retains reserve");
        Check.ThrowsEngine(EngineError.ModelClosing,()=>owner.AcquireSessionLease(IndexTranslateRuntime.Instance),"owner closing rejects new lease");
        lease.WithConstants((constants,_)=>Check.Equal("Hello",constants.Tokenizer.Decode(constants.Tokenizer.Encode("Hello")),"existing lease remains usable"),0);
        lease.Dispose();
        Check.Equal(0L,loader.Budget.ReservedBytes,"final controlled zero");
        Check.Equal(0,loader.Budget.ActiveSessions,"final lease zero");
        Check.Equal(first,snapshot.PromptIds[0],"prepared IDs outlive model");
        Check.ThrowsEngine(EngineError.Disposed,()=>lease.WithConstants(static(_,_)=>{},0),"disposed lease");
        foreach(var f in typeof(IndexTranslateConstants).GetFields(BindingFlags.Instance|BindingFlags.NonPublic))Check.True(f.GetValue(captured) is null,"disposed constants "+f.Name);
        foreach(var f in typeof(IndexTranslateProfile).GetFields(BindingFlags.Instance|BindingFlags.NonPublic|BindingFlags.DeclaredOnly))Check.Equal(typeof(Dictionary<string,int>),f.FieldType,"profile metadata only");
        Admission(path,owner.ControlledBytes,output);
        TensorControls(export,output);
        File.WriteAllText(Path.Combine(output,"measurements.json"),JsonSerializer.Serialize(new{inspectAllocation,loadAllocation,seconds=timer.Elapsed.TotalSeconds,constantAllowance=IndexTranslateProfile.ConstantAllowance,validationAllowance=IndexTranslateRuntime.Adapter.ValidationAllowanceBytes,residentControlledBytes=owner.ControlledBytes,finalControlledBytes=loader.Budget.ReservedBytes,processWorkingSet=Environment.WorkingSet,scope="Cumulative managed allocations and sampled process working set are not controlled-reserve bytes. No NN, KV, performance or capacity qualification."},new JsonSerializerOptions{WriteIndented=true}));
        Console.WriteLine("PASS IndexTranslate Task2 loader, codec, exact config, resource and lifetime foundation; no neural execution.");
    }
    internal static ModelLoader Loader(long capacity=6L*1024*1024*1024,ModelAdapter? adapter=null,int permits=1)=>new(new EngineOptions{MaxCpuConcurrency=permits,MaxControlledBytes=capacity},adapters:new ModelAdapterRegistry(adapter??IndexTranslateRuntime.Adapter));
    internal static JsonDocument Read(string root,string name)=>JsonDocument.Parse(File.ReadAllBytes(Path.Combine(root,name)));
    internal static string Text(JsonElement row,string key)=>row.GetProperty(key).GetString()!;
    internal static int[] Ids(JsonElement row,string key)=>row.GetProperty(key).EnumerateArray().Select(x=>x.GetInt32()).ToArray();
    internal static void Identity(string path,string sha){using var file=File.OpenRead(path);Check.Equal(sha,Convert.ToHexStringLower(SHA256.HashData(file)),"identity "+path);}
    internal static void VerifyFile(string path,JsonElement value){Check.Equal(value.GetProperty("bytes").GetInt64(),new FileInfo(path).Length,"bytes "+path);Identity(path,Text(value,"sha256"));}
    private static void Authenticate(string source)
    {
        Identity(Path.Combine(source,"task1-release-v3.json"),"b7177c95c9bdabafe43972a6ccd20bc4bfca359f05bad659d5b50a76866afdff");
        using var release=Read(source,"task1-release-v3.json");
        using var index=Read(Path.Combine(source,"reference-v1"),"index.json");
        Identity(Path.Combine(source,"reference-v1/index.json"),"bd533e434f8a66d9d3f0bc7c23ce2cce833ef59da970c75c0f8b5c1e9f7c7444");
        foreach(string name in new[]{"tokenizer-fixtures.json","bytelevel-fixtures.json","nfc-tables.json","predictions.json","bpe-inventory.json"})VerifyFile(Path.Combine(source,"reference-v1",name),index.RootElement.GetProperty("files").GetProperty(name));
        foreach(string name in new[]{"addenda/vocabulary-decode-v1/result.json","addenda/vocabulary-decode-v1/single-id-decode.json","addenda/vocabulary-decode-v1/sequence-decode.json","typed-semantics-v1/rejected-configs.zip"})
        {string path=Path.GetFullPath(Path.Combine(source,name));VerifyFile(path,release.RootElement.GetProperty("files").GetProperty(path));}
    }
    private static void Codec(IndexTranslateTokenizer tokenizer,string source)
    {
        using var golden=Read(Path.Combine(source,"reference-v1"),"tokenizer-fixtures.json");
        foreach(var f in golden.RootElement.GetProperty("fixtures").EnumerateArray())
        {
            string text=Text(f,"text");Check.Equal(Text(f,"normalized"),tokenizer.Normalize(text),"NFC "+Escape(text));
            Check.Sequence(f.GetProperty("pieces").EnumerateArray().Select(x=>x.GetString()!),tokenizer.PreTokenize(text),"source pretoken pieces "+Escape(text));
            Check.Sequence(Ids(f,"ids"),tokenizer.Encode(text),"encode "+Escape(text));
            Check.Equal(Text(f,"keep"),tokenizer.Decode(Ids(f,"ids"),false),"decode keep");
            Check.Equal(Text(f,"skip"),tokenizer.Decode(Ids(f,"ids")),"decode skip");
        }
        foreach(var f in golden.RootElement.GetProperty("languages").EnumerateArray())
        {
            string? language=f.GetProperty("sourceLanguage").GetString();
            var prepared=tokenizer.Prepare(Text(f,"source"),language,Text(f,"targetLanguage"));
            Check.Equal(Text(f,"prompt"),prepared.Prompt,"rendered prompt");
            Check.Sequence(Ids(f,"promptIds"),prepared.PromptIds,"whole prompt");
            Check.Sequence(Ids(f,"sourceIds"),prepared.SourceIds,"stripped source");
            Check.Sequence(Ids(f,"rawSourceIds"),prepared.RawSourceIds,"raw source");
        }
        foreach(var f in golden.RootElement.GetProperty("addedTokens").EnumerateArray())
        {int[] ids=[f.GetProperty("id").GetInt32()];Check.Equal(Text(f,"keep"),tokenizer.Decode(ids,false),"added keep");Check.Equal(Text(f,"skip"),tokenizer.Decode(ids),"added skip");}
        foreach(var f in golden.RootElement.GetProperty("paddedIds").EnumerateArray())
        {int id=f.GetProperty("id").GetInt32();foreach(bool skip in new[]{true,false}){Check.Equal("",tokenizer.Decode([id],skip),"padded empty");Check.Equal("AB",tokenizer.Decode([32,id,33],skip),"padded join");}}
        foreach(var f in golden.RootElement.GetProperty("cleanup").EnumerateArray())Check.Equal(Text(f,"output"),tokenizer.Cleanup(Text(f,"input")),"official cleanup");
        using var bytes=Read(Path.Combine(source,"reference-v1"),"bytelevel-fixtures.json");
        foreach(var f in bytes.RootElement.GetProperty("cases").EnumerateArray())
        {byte[] raw=Convert.FromHexString(Text(f,"hex"));Check.Equal(Text(f,"text"),tokenizer.Decode(raw.Select(b=>tokenizer.ByteId(b)).ToArray(),false),"Rust byte replacement");}
        using var single=Read(Path.Combine(source,"addenda/vocabulary-decode-v1"),"single-id-decode.json");
        foreach(var f in single.RootElement.GetProperty("cases").EnumerateArray())
        {int[] ids=[f.GetProperty("id").GetInt32()];Check.Equal(Text(f,"keep"),tokenizer.Decode(ids,false),"all singleton keep");Check.Equal(Text(f,"skip"),tokenizer.Decode(ids),"all singleton skip");}
        using var joined=Read(Path.Combine(source,"addenda/vocabulary-decode-v1"),"sequence-decode.json");
        foreach(var f in joined.RootElement.GetProperty("cases").EnumerateArray())
        {Check.Equal(Text(f,"keep"),tokenizer.Decode(Ids(f,"ids"),false),"joined keep");Check.Equal(Text(f,"skip"),tokenizer.Decode(Ids(f,"ids")),"joined skip");}
        using var predictions=Read(Path.Combine(source,"reference-v1"),"predictions.json");
        foreach(var f in predictions.RootElement.GetProperty("translations").EnumerateArray())
        {
            // Source tokenizer fields are taken from actual request records, independent of generated text.
            if(f.TryGetProperty("promptIds",out _))
            {
                var prepared=tokenizer.Prepare(Text(f,"source"),f.TryGetProperty("sourceLanguage",out var src)?src.GetString():"en",f.TryGetProperty("targetLanguage",out var dst)?dst.GetString()!:"zh");
                Check.Sequence(Ids(f,"promptIds"),prepared.PromptIds,"60 source prompt IDs");
                Check.Sequence(Ids(f,"sourceIds"),prepared.SourceIds,"60 source stripped IDs");
                Check.Sequence(Ids(f,"rawSourceIds"),prepared.RawSourceIds,"60 raw source IDs");
                Check.Equal(Text(f,"decodedBeforeCleanup"),tokenizer.Decode(Ids(f,"generatedTokenIds")),"60 generated sequence raw decode");
                Check.Equal(Text(f,"output"),tokenizer.Cleanup(Text(f,"decodedBeforeCleanup")),"60 official generated cleanup");
            }
        }
        CodecBounds(tokenizer);
        string? supplemental=Environment.GetEnvironmentVariable("MAOMI_INDEX_TOKENIZER_ORACLE");
        if(supplemental is not null)Differentials(tokenizer,supplemental);
        else throw new Exception("Source-only independently qualified oracle path required.");
        Parallel.For(0,32,i=>
        {
            CultureInfo.CurrentCulture=CultureInfo.GetCultureInfo(i%2==0?"tr-TR":"zh-CN");
            Check.Sequence(new[]{9419,11,1814,0},tokenizer.Encode("Hello, world!"),"concurrent culture");
            Check.Sequence(tokenizer.Prepare("Hello","en","ko").PromptIds,tokenizer.Prepare("Hello","EN","KO").PromptIds,"Python lower Kelvin");
        });
        Console.WriteLine("PASS frozen649 contextual encodes,69 languages,all248320 singleton decodes,2012 joined sequences,75793 ByteLevel replacements,all243 padded IDs and source prompt/normalization differentials");
    }
    private static string Escape(string value)=>JsonSerializer.Serialize(value);
}

static class Check
{
    internal static void True(bool value,string label){if(!value)throw new Exception(label);}
    internal static void Equal<T>(T expected,T actual,string label){if(!EqualityComparer<T>.Default.Equals(expected,actual))throw new Exception(label+": expected "+expected+", actual "+actual);}
    internal static void Sequence<T>(IEnumerable<T> expected,IEnumerable<T> actual,string label){if(!expected.SequenceEqual(actual))throw new Exception(label+": sequence mismatch");}
    internal static void Throws<T>(Action action,string label)where T:Exception{try{action();}catch(T){return;}throw new Exception(label+": expected "+typeof(T).Name);}
    internal static void ThrowsEngine(EngineError code,Action action,string label){try{action();}catch(EngineException ex){Equal(code,ex.Code,label);return;}throw new Exception(label+": expected engine error");}
}
