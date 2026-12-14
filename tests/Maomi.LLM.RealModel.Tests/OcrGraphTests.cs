using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;
using System.Buffers;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Formats.Gguf;
using Maomi.LLM.Runtime.Memory;

namespace Maomi.LLM.RealModel.Tests;

// Test-only raw tensor executor acceptance. This does not enable any image API or
// claim preprocessing, decoding, boxes, or end-to-end OCR quality.
internal static class OcrGraphTests
{
    private static readonly SpanAction<byte,FixedGraphExecutor> Forward = static (bytes,e)=>e.Execute(bytes,default);
    internal static void Run(RealAssetContext context) => RunCore(context,null);
    internal static void Trace(RealAssetContext context) => RunCore(context,Path.GetFullPath(Path.Combine(context.AssetsRoot,"../p5-e/numeric-trace-"+DateTime.UtcNow.ToString("yyyyMMddTHHmmssfff"))));
    private static void RunCore(RealAssetContext context, string? traceDirectory)
    {
        if (traceDirectory is not null) context.Output.WriteLine($"Diagnostic raw tensor trace: {traceDirectory}");
        var manifest = RealAssetContext.ReadJson(context.Asset("ocr/reference-binary/manifest.json"),AssetJsonContext.Default.ArrayEntryArray);
        float[] Read(string key) { var e = manifest.Single(e=>e.Name == key); return ReferenceArrays.ReadF32(context.Asset(e.Path),ReferenceArrays.ValidateShape(e.Path,e.Dtype,e.Shape,e.Bytes),e.Sha256); }
        foreach (string kind in new[] { "rec", "det320", "det640" })
        {
            if (traceDirectory is not null && kind != "det320") continue;
            string path = context.Model($"gguf/{kind}-f32{(kind == "rec" ? "" : "-v2")}.gguf");
            using var stream = RealAssetContext.OpenRead(path); var doc = GgufReader.Read(stream); List<CapabilityIssue> issues = [];
            var profile = ModuleComposition.ValidateOcr(doc,stream,issues,default) ?? throw new InvalidDataException(string.Join(';',issues.Select(i=>i.Message)));
            var loader=new ModelLoader(new(){MaxControlledBytes=256*1024*1024},adapters:new(RawOcrAdapter.Instance));
            var budget=loader.Budget;
            using (var model=loader.Load(path)) using(var lease=model.AcquireSessionLease(RawOcrAdapter.Instance)) lease.WithConstants((constants,_) =>
            {
                var arena=lease.CreateWorkspace(profile.WorkspaceCapacity,64,default);
                var executor=new FixedGraphExecutor(constants.Graph,model.Kernels.Mode,lease);
                int cases = traceDirectory is not null ? 1 : kind == "rec" ? 6 : 2;
                for (int i = 0; i < cases; i++)
                {
                    string key = kind == "rec" ? $"line-{i}" : $"page-{i}.{kind}";
                    float[] input = Read(key+".input"), expected = Read(key+".probabilities");
                    float[] output = new float[expected.Length];
                    IFixedGraphTrace? trace = traceDirectory is null ? null : new DiskTrace(traceDirectory);
                    budget.CpuScheduler.Execute((lease,arena,executor,input,output,trace),static (s,ct)=>s.lease.WithWorkspaceBytes(s.arena,0,s.arena.CapacityBytes,static (bytes,a)=> { a.input.AsSpan().CopyTo(a.executor.Input(bytes)); a.executor.Execute(bytes,default,a.trace); a.executor.Output(bytes).CopyTo(a.output); },(s.executor,s.input,s.output,s.trace)));
                    double error = 0; for (int j = 0; j < output.Length; j++) { if (!float.IsFinite(output[j])) throw new InvalidDataException("Nonfinite raw OCR output."); error = Math.Max(error,Math.Abs((double)output[j]-expected[j])); }
                    if (error > 1e-4) throw new InvalidDataException($"Raw closed graph {key} maximum error {error:R} exceeds 1e-4.");
                    if (kind != "rec") { for (int j = 0; j < output.Length; j++) if ((output[j] > .3f) != (expected[j] > .3f)) throw new InvalidDataException($"Raw detector threshold mask differs at {key}/{j}."); }
                    else for (int row = 0; row < 40; row++) { int ai = 0, ei = 0; for (int j = 1; j < 6625; j++) { if (output[row*6625+j] > output[row*6625+ai]) ai = j; if (expected[row*6625+j] > expected[row*6625+ei]) ei = j; } if (ai != ei) throw new InvalidDataException($"Raw recognition argmax differs at {key}/{row}."); }
                    context.Output.WriteLine($"PASS ocr-graphs {key} values={output.Length} max_abs={error:R} {(kind=="rec"?"argmax_timestep_mismatches=0":"threshold_mask_mismatches=0")}");
                    if (i == 0)
                    {
                        lease.WithWorkspaceBytes(arena,0,arena.CapacityBytes,Forward,executor);
                        long before = GC.GetAllocatedBytesForCurrentThread();
                        lease.WithWorkspaceBytes(arena,0,arena.CapacityBytes,Forward,executor);
                        long allocated = GC.GetAllocatedBytesForCurrentThread()-before;
                        if (allocated != 0) throw new InvalidDataException($"Raw graph allocated {allocated} bytes after warmup.");
                        context.Output.WriteLine($"ocr-graphs {kind} warm_execute_allocated={allocated}");
                    }
                }
            },0);
            if (budget.ReservedBytes != 0 || budget.ActiveSessions != 0) throw new InvalidDataException("Raw graph test leaked owned mapping/admission.");
        }
    }
    private sealed class DiskTrace(string directory) : IFixedGraphTrace
    {
        private int _index;
        public void Node(string name, ReadOnlySpan<float> values)
        { Directory.CreateDirectory(directory); File.WriteAllBytes(Path.Combine(directory,$"{_index++:D3}.f32"),System.Runtime.InteropServices.MemoryMarshal.AsBytes(values).ToArray()); }
    }
}
