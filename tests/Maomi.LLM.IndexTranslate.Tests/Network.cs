using System.Collections;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

static partial class Suite
{
    internal static void Network(string export, string source, string output, bool parallel)
    {
        Directory.CreateDirectory(output); Provenance(output);
        Identity(Path.Combine(source, "task1-release-v3.json"), "b7177c95c9bdabafe43972a6ccd20bc4bfca359f05bad659d5b50a76866afdff");
        Identity(Path.Combine(source, "reference-v1/index.json"), "bd533e434f8a66d9d3f0bc7c23ce2cce833ef59da970c75c0f8b5c1e9f7c7444");
        using var index = Read(Path.Combine(source, "reference-v1"), "index.json");
        VerifyFile(Path.Combine(source, "reference-v1/numerics.json"), index.RootElement.GetProperty("files").GetProperty("numerics.json"));
        using var numeric = Read(Path.Combine(source, "reference-v1"), "numerics.json");
        Check.Equal(.003, numeric.RootElement.GetProperty("gateMaxAbsoluteError").GetDouble(), "fixed original numeric gate");
        foreach (var entry in numeric.RootElement.GetProperty("checkpoints").EnumerateObject())
            VerifyFile(Path.Combine(source, "reference-v1", Text(entry.Value, "file")), entry.Value);
        var loader = Loader(permits: parallel ? 4 : 1);
        using var owner = loader.Load(Path.Combine(export, "model.safetensors"));
        var timer = Stopwatch.StartNew();
        var trace = new NumericTrace(Path.Combine(source, "reference-v1"), output, numeric.RootElement.GetProperty("checkpoints"));
        using (var session = IndexTranslateTranslationSession.Create(owner, new() { ReuseLinearState = parallel }, trace))
        {
            var result = session.Run(new("Hello, world!"));
            Check.Sequence(new[] {109266,3709,96748,6115,248046}, result.GeneratedTokenIds, "Hello complete generated IDs");
            Check.Equal("你好，世界！", result.Text, "Hello complete translation");
            Check.Equal(35,result.InputTokenCount,"Hello input"); Check.Equal(39,result.CacheCount,"Hello forwarded inputs");
            Check.True(!result.ForcedEos,"Hello natural EOS");
            Check.True(result.TokenIds is not ICollection && result.GeneratedTokenIds is not ICollection,"immutable IDs without SyncRoot");
            Check.Sequence(result.TokenIds.Take(result.CacheCount),trace.Cached,"cache actual IDs omit final EOS");
            File.WriteAllText(Path.Combine(output,"hello.json"),JsonSerializer.Serialize(result));
        }
        trace.Incremental = true;
        using (var session = IndexTranslateTranslationSession.Create(owner,new(){MaxNewTokens=1, ReuseLinearState=parallel},trace))
        {
            var result=session.Run(new("Hello, world!")); Check.Sequence(new[]{248044},result.GeneratedTokenIds,"forced final slot");
            Check.True(result.ForcedEos && result.ReachedTokenLimit,"forced policy flag"); Check.Equal(35,result.CacheCount,"unforwarded forced EOS");
        }
        trace.Complete();
        if (parallel && owner.Kernels.UsesFma)
            Check.Equal(true, loader.CpuScheduler.HighWaterCompute is > 1 and <= 4, "parallel execution within CPU budget");
        Check.Equal(0, loader.CpuScheduler.ActiveCompute, "helpers joined");
        Console.WriteLine("PASS all 340 original numerical arrays at maxabs<=0.003; Hello natural EOS and forced max1; "+timer.Elapsed);
        owner.Dispose(); Check.Equal(0L,loader.Budget.ReservedBytes,"network owner final controlled zero");
        File.WriteAllText(Path.Combine(output,"network-summary.json"),JsonSerializer.Serialize(new { numericalArrays=trace.Count,maxAbs=trace.Maximum,seconds=timer.Elapsed.TotalSeconds,workspaceBytes=IndexTranslateBuffers.Bytes,linearRawBytes=IndexTranslateLinearState.RawBytes,operationBytes=64L*1024*1024,diagnosticOperationBytes=96L*1024*1024,finalControlledBytes=loader.Budget.ReservedBytes,scope="Task3 neural gates, not Task4 full60/AOT/capacity/performance qualification"}));
    }

    private sealed class NumericTrace(string root,string output,JsonElement checkpoints):IIndexTranslateTrace
    {
        private readonly Dictionary<string,double> _maxima=new(StringComparer.Ordinal);
        private readonly Dictionary<string,float[]> _diagnostic=new(StringComparer.Ordinal);
        internal bool Incremental;
        public bool IncrementalPrefill=>Incremental;
        public bool CaptureValues=>true;
        internal int[] Cached=[];
        internal int Count=>_maxima.Count;
        internal double Maximum=>_maxima.Values.DefaultIfEmpty().Max();
        public void CachedInputs(ReadOnlySpan<int> ids)=>Cached=ids.ToArray();
        public void Values(string name,ReadOnlySpan<float> values)
        {
            if(name.StartsWith("diagnostic.",StringComparison.Ordinal))
            {
                _diagnostic[name]=values.ToArray();
                if(name=="diagnostic.fullprefix.logits")
                {
                    float[] cached=_diagnostic["diagnostic.cached.logits"];
                    Compare(cached,values,name); Check.Equal(IndexTranslateTranslationProgram.Select(cached,default),IndexTranslateTranslationProgram.Select(values,default),"cached/fullprefix argmax");
                }
                return;
            }
            if(!checkpoints.TryGetProperty(name,out var spec))return;
            Check.Equal("F32",Text(spec,"dtype"),"numeric dtype "+name);
            var expected=MemoryMarshal.Cast<byte,float>(File.ReadAllBytes(Path.Combine(root,Text(spec,"file"))));
            double maximum=Compare(expected,values,name);
            _maxima[name]=maximum;
            if(name.EndsWith("logits",StringComparison.Ordinal))Console.WriteLine($"PASS {name} maxabs {maximum:R}; arrays {_maxima.Count}");
        }
        private double Compare(ReadOnlySpan<float> expected,ReadOnlySpan<float> actual,string name)
        {
            Check.Equal(expected.Length,actual.Length,"numeric length "+name); double maximum=0;int at=-1;
            for(int i=0;i<actual.Length;i++)
            {
                Check.True(float.IsFinite(expected[i])&&float.IsFinite(actual[i]),"finite "+name);
                double error=Math.Abs((double)expected[i]-actual[i]); if(error>maximum){maximum=error;at=i;}
            }
            if(maximum>.003)
            {
                File.WriteAllBytes(Path.Combine(output,"first-failure-actual.f32"),MemoryMarshal.AsBytes(actual).ToArray());
                File.WriteAllText(Path.Combine(output,"first-failure.json"),JsonSerializer.Serialize(new{name,maximum,index=at,expected=expected[at],actual=actual[at]}));
                throw new Exception($"{name}: maxabs {maximum:R} at {at}, expected {expected[at]:R}, actual {actual[at]:R}");
            }
            return maximum;
        }
        public void HeadValues(string name,ReadOnlySpan<float> values,int rows,int heads,int width)
        {
            if(!checkpoints.TryGetProperty(name,out _))return;
            float[] own=new float[values.Length];
            for(int h=0;h<heads;h++)for(int r=0;r<rows;r++)values.Slice((r*heads+h)*width,width).CopyTo(own.AsSpan((h*rows+r)*width,width));
            Values(name,own);
        }
        public void TokenValues(string name,ReadOnlySpan<int> ids)
        {
            if(!checkpoints.TryGetProperty(name,out var spec))return;
            var expected=MemoryMarshal.Cast<byte,long>(File.ReadAllBytes(Path.Combine(root,Text(spec,"file"))));
            Check.Sequence(expected.ToArray(),ids.ToArray().Select(x=>(long)x),"numeric token IDs "+name);_maxima[name]=0;
        }
        public void PositionValues(string name,ReadOnlySpan<long> positions,int past,int rows)
        {
            if(!checkpoints.TryGetProperty(name,out var spec))return;
            var expected=MemoryMarshal.Cast<byte,long>(File.ReadAllBytes(Path.Combine(root,Text(spec,"file"))));
            Check.Equal(rows*3,expected.Length,"three text position axes");
            for(int axis=0;axis<3;axis++)Check.Sequence(expected.Slice(axis*rows,rows).ToArray(),positions.Slice(axis*672+past,rows).ToArray(),"absolute text positions");
            _maxima[name]=0;
        }
        internal void Complete()
        {
            var missing=checkpoints.EnumerateObject().Select(x=>x.Name).Except(_maxima.Keys).ToArray();
            File.WriteAllText(Path.Combine(output,"numeric-maxima.json"),JsonSerializer.Serialize(_maxima));
            File.WriteAllText(Path.Combine(output,"numeric-missing.json"),JsonSerializer.Serialize(missing));
            Check.Equal(340,_maxima.Count,"ALL original array count"); Check.Equal(0,missing.Length,"no omitted layer/head/state arrays");
        }
    }
}
