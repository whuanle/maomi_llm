"""Build the regular runner or generate instrumentation in a private source copy."""
import argparse, shutil, subprocess, pathlib
P = pathlib.Path
a = argparse.ArgumentParser()
a.add_argument('name')
a.add_argument('--kind',choices=['normal','profile','net','v4net'],default='normal')
opt = a.parse_args()
out = P('artifacts/ocr-cpu')/opt.name
root = P('.')
bench = P('benchmarks/OcrCpu/Runner')
src = P('src')
family = src/'Maomi.LLM.Runtime.Ocr.PaddleCtc'
v4 = src/'Maomi.LLM.Runtime.Ocr.PpOcrV4/Models/Ocr'
v6 = src/'Maomi.LLM.Runtime.Ocr.PpOcrV6'
onnx = src/'Maomi.LLM.Runtime.Onnx'
if opt.kind != 'normal':
    root = out.parent/(opt.name+('-public-src' if opt.kind=='v4net' else '-src'))
    root.mkdir(parents=True,exist_ok=True)
    for path in [*P().glob('Directory.*'),P('global.json')]:
        if path.is_file(): shutil.copy(path,root)
    for path in [bench,src/'ModelKernels',src/'Maomi.LLM.Runtime',onnx,
                 *src.glob('Maomi.LLM.Runtime.Ocr*'),*src.glob('Maomi.LLM.Image*')]:
        shutil.copytree(path,root/path,dirs_exist_ok=True,ignore=shutil.ignore_patterns('bin','obj'))

def replace(file, old, new):
    file = root/file
    s = file.read_text(encoding='utf-8-sig')
    if s.count(old)!=1: raise ValueError((file,old))
    file.write_text(s.replace(old,new),encoding='utf8')

if opt.kind=='net':
    # Keep the complete Gemm, view and Softmax to compare every probability.
    replace(v4/'PpOcrV4RecSession.cs','    private void Compute(RunState state)',"""
    public void RunNetwork(float[] input, float[] output)
    {
        EnterOperation();
        try
        {
            _model.CpuScheduler.Execute((session:this,input,output), static (s,ct) =>
            s.session._lease.WithConstants(static (c,state) =>
                state.session.WithWorkspaceBytes(state.session._arena,0,state.session._graphBytes,static (arena,arg) =>
                {
                    var executor = new FixedGraphExecutor(arg.c.Graph,arg.state.session._model.Kernels,
                        arg.state.session._lease,arg.c.Region);
                    arg.state.input.AsSpan().CopyTo(executor.Input(arena));
                    executor.Execute(arena,default(CancellationToken));
                    executor.Output(arena).CopyTo(arg.state.output);
                },(c,state)),s),default);
        }
        finally { ExitOperation(); }
    }

    private void Compute(RunState state)""")
if opt.kind=='v4net':
    # Use the public full-probability API. Only modify the copied console runner.
    replace(bench/'Program.cs','when fp32 && !network','when fp32 || mode == "rec-net"')
    replace(bench/'Program.cs','var readers = Enumerable.Range(0, workers).Select(_ => model != null ?',"""
var probabilitySessions = Enumerable.Range(0, workers).Select(_ => mode == "rec-net" ?
    Maomi.LLM.Runtime.Models.Ocr.PpOcrV4.Fp32.PpOcrV4Fp32Runtime.CreateProbabilitySession(model!) : null).ToArray();
var readers = Enumerable.Range(0, workers).Select(_ => model != null && mode != "rec-net" ?""")
    replace(bench/'Program.cs','((PpOcrV4RecSession)readers[worker]!).RunNetwork(',
        'probabilitySessions[worker]!.Run(')
    replace(bench/'Program.cs','foreach (var reader in readers) reader?.Dispose();',
        'foreach (var reader in readers) reader?.Dispose();\nforeach (var probability in probabilitySessions) probability?.Dispose();')
if opt.kind=='profile':
    replace(bench/'Program.cs','long controlled = loader.Budget.ReservedBytes;', 'Environment.SetEnvironmentVariable("OCR_MEASURE", "1"); long controlled = loader.Budget.ReservedBytes;')
    for project,key in [(family,'rec'),(onnx,'det'),(v6,'detstage'),(v4,'recstage')]:
        code = """
using System.Diagnostics;
internal readonly struct NodeTimer : IDisposable
{
    private static readonly long[] Time = new long[1024], Count = new long[1024];
    private static readonly string?[] Name = new string[1024];
    private static bool collecting;
    private readonly long start;
    private readonly int index;
    static NodeTimer()
    {
        AppDomain.CurrentDomain.ProcessExit += (_,_) =>
        {
            using var f = File.CreateText(Path.Combine(Environment.GetEnvironmentVariable("OCR_PROFILE")!, "KEY.tsv"));
            for (int i=0;i<Time.Length;i++) if (Count[i]>0)
                f.WriteLine($"{i}\\t{Name[i]}\\t{Count[i]}\\t{Time[i]*1000.0/Stopwatch.Frequency:F6}");
        };
    }
    internal NodeTimer(int id, object op, int[]? shape=null, int[]? weights=null)
    {
        index=id;
        Name[id] ??= $"{op}:{string.Join('x',shape??[])}:{string.Join('x',weights??[])}";
        start=Stopwatch.GetTimestamp();
    }
    public void Dispose()
    {
        if (!collecting && !(collecting=Environment.GetEnvironmentVariable("OCR_MEASURE")=="1")) return;
        Time[index]+=Stopwatch.GetTimestamp()-start;
        Count[index]++;
    }
}
"""
        (root/project/'NodeTimer.cs').write_text(code.replace('KEY',key).replace('using System.Diagnostics;', 'using System.Diagnostics; namespace Maomi.LLM.Runtime.'+{family:'Models.Ocr.PaddleCtc',onnx:'Onnx',v4:'Models.Ocr.PpOcrV4',v6:'Models.Ocr.PpOcrV6'}[project]+';'))
    replace(family/'FixedGraphExecutor.cs','var node = g.Nodes[i];','''var node = g.Nodes[i];
            using var timer = new NodeTimer(i, node.Op, g.Values[node.Output].Shape,
                node.Op == FixedOp.Conv ? g.Values[node.Inputs[1]].Shape : null);''')
    replace(onnx/'CompiledGraph.cs','var n = code[i];','''var n = code[i];
            using var timer = new NodeTimer(i,n.Op,n.Shape,n.Inputs.Length>1 ? n.Inputs[1].Shape : null);''')
    for file,idx,key,start,end in [
        (v6/'PpOcrV6Detector.cs',0,'resize','ImagePreprocessor.ResizeBgr','if (width != _side'),
        (v6/'PpOcrV6Detector.cs',1,'normalize','if (width != _side','RunMap(cancellationToken, allowWorkers);'),
        (v6/'PpOcrV6Detector.cs',2,'network','RunMap(cancellationToken, allowWorkers);','return Extract('),
        (v4/'PpOcrV4RecSession.cs',0,'prepare','ImagePreprocessor.Recognition(','// Input storage'),
        (family/'CtcProjection.cs',900,'projection','if (_classifier != null)','return CtcDecoder.Collapse(')]:
        replace(file,start,'var t'+str(idx)+' = new NodeTimer('+str(idx)+',"'+key+'"); '+start)
        replace(file,end,'t'+str(idx)+'.Dispose(); '+end)
    replace(v6/'PpOcrV6Detector.cs','return Extract(','using var db = new NodeTimer(3,"extract"); return Extract(')
    replace(family/'CtcProjection.cs','return CtcDecoder.Collapse(','using var ctc = new NodeTimer(901,"ctc"); return CtcDecoder.Collapse(')
subprocess.run(['dotnet','build',root/bench,'-c','Release','-p:NuGetAudit=false',
    '-p:OcrNetwork='+str(opt.kind in ('net','v4net')).lower(),'-o',out],check=True)

