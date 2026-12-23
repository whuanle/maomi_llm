"""Isolated ablations of gate packing and compact activation. Requires recheck.py build."""
import shutil,subprocess,json,sys
from run import run,A,B
from data.score import load

def build(name):
    root=A/(name+'-src')
    shutil.copytree(A/'release-net-src',root,dirs_exist_ok=True,ignore=shutil.ignore_patterns('bin','obj'))
    pc=root/'src/Maomi.LLM.Runtime.Ocr.PaddleCtc'
    def replace(path,original,new):
        p=pc/(path+'.cs')
        s=p.read_text(encoding='utf-8-sig')
        assert s.count(original)==1,(path,original)
        p.write_text(s.replace(original,new),encoding='utf8')
    def plan(a,b):replace('ChannelsLastPlan',a,b)
    if name == 'counts':
        replace('CompactPointwise','int stride = bias.Length;', '''int stride = bias.Length;
        if (Environment.GetEnvironmentVariable("OCR_COUNT") == "1") Console.WriteLine($"panel,{channels},{stride},{pixels},{kept}");''')
        replace('ChannelsLastPlan', '            layer.Convolution.Run(executor.Kernels,', '''            if (g.Values[n.Inputs[1]].Shape[2] == 1 && Environment.GetEnvironmentVariable("OCR_COUNT") == "1")
                Console.WriteLine($"dense,{shape[1]},{layer.Bias.Length},{shape[2]*shape[3]},{shape[2]*shape[3]}");
            layer.Convolution.Run(executor.Kernels,''')
        program=root/B/'Runner/Program.cs'
        program.write_text(program.read_text().replace('long controlled =', 'Environment.SetEnvironmentVariable("OCR_COUNT","1"); long controlled ='))
    if 'se' in name:
        shutil.copy(B/'experiments/Squeeze.cs.txt',pc/'Squeeze.cs')
        plan('private readonly Layer?[] _layers;', 'private readonly Layer?[] _layers;\n    private readonly Squeeze?[] _se;')
        plan('_layers = new Layer?[layout.End + 1];','_layers = new Layer?[layout.End + 1];\n        _se = new Squeeze?[layout.End + 1];')
        plan('if (x is [1, _, 1, 1] && k == 1) continue;', '''if (x is [1, _, 1, 1] && k == 1)
                    {
                        bytes = checked(bytes + 256UL + (ulong)x[1] * (uint)((y[1]+15)&~15) * 8 + (uint)y[1] * 4);
                        continue;
                    }''')
        plan('if (input is [1, _, 1, 1] && g.Values[n.Inputs[1]].Shape[2] == 1) continue;', '''if (input is [1, _, 1, 1] && g.Values[n.Inputs[1]].Shape[2] == 1)
            {
                var weights = g.Values[n.Inputs[1]];
                var initial = g.Values[n.Inputs[2]];
                var offsets = new float[initial.Elements];
                context.WithTensorBytes(initial.TensorSlot, 0, initial.Elements * 4, static (data, dest) =>
                    MemoryMarshal.Cast<byte, float>(data).CopyTo(dest), offsets);
                context.WithTensorBytes(weights.TensorSlot, 0, weights.Elements * 4, (data, _) =>
                    _se[i] = new Squeeze(MemoryMarshal.Cast<byte, float>(data), input[1], offsets), 0);
                continue;
            }''')
        plan('if (_layers[i] is { } layer)','''if (!trace && _se[i] is { } squeeze)
        {
            squeeze.Run(executor.Buffer(arena, n.Inputs[0]), executor.Buffer(arena,n.Output),ct);
            return true;
        }
        if (_layers[i] is { } layer)''')
    if 'expand' in name:
        plan('input[2] * input[3] is >= 120 and <= 2048','input[2] * input[3] is >= 120 and <= 4096')
        replace('CompactPointwise','or > 2048','or > 4096')
        replace('CompactPointwise','int channels, CancellationToken ct)','int channels, CancellationToken ct, ClippedSwish? swish, Span<float> result)')
        plan('executor.Buffer(arena, n.Output), shape[1], ct);','''executor.Buffer(arena, n.Output), shape[1], ct,
                    g.Nodes[i+1].Activation, g.Nodes[i+1].Activation != null
                        ? executor.Buffer(arena, g.Nodes[i+ClippedSwish.Length].Output) : default);
                if (g.Nodes[i+1].Activation != null) skip=ClippedSwish.Length;''')
        replace('CompactPointwise','kernel.Run(cpu, input[..(kept * channels)], bias, output[..(kept * stride)], 1, kept, 1, 1, false, ct);','''int count = (kept+5)/6*6;
        if (count>pixels) count=kept;
        kernel.Run(cpu, input[..(count * channels)], bias, output[..(count * stride)], 1, count, 1, 1, false, ct);
        if (swish != null)
        {
            swish.Run(output[..(kept*stride)],result[..(kept*stride)],ct);
            output = result;
        }''')
    with (A/(name+'.log')).open('w') as f:
        subprocess.run(['dotnet','build',root/B/'Runner','-c','Release','-o',A/name,'-p:NuGetAudit=false'],stdout=f,check=True)
if __name__=='__main__':
    choices=['release','se','expand','se-expand']
    build('counts')
    run('experiments','page','counts',1,cpus=(2,))
    for n in choices[1:]: build(n)
    for i in range(3):
        for e in (choices if i!=1 else choices[::-1]):
            run('experiments','crop',e,4,r=i)
    for p in sorted((A/'experiments').glob('crop-*/rows.jsonl')):
        ref=load(p.parent.with_name('crop-release-w4t1b1-r0')/p.name)
        for k,x in load(p).items():
            assert all(x[a]==ref[k][a] for a in ['text','confidence','scores','ids']), (p,k)

