"""Generate unshipped ablations and instrumentation in private source copies."""
from bench import *
from recognition_trials import clone,change
import shutil
onnx=Path('src/Maomi.LLM.Runtime.Onnx')
tiny=Path('src/Maomi.LLM.Runtime.Ocr.PpOcrV6.Tiny.Det.Fp32')
def restore(key):
    root=clone('nine-'+key)
    for f in (B/'ninth/baseline').glob('*.txt'):
        target=tiny if f.stem in ('TinyDetectorFp32.cs','Sliding.cs','Stem.cs','Spatial.cs','Depthwise5.cs') else onnx
        shutil.copyfile(f,root/target/f.stem)
    return root

def profile(root):
    f=root/onnx/'ImageOperations.cs'
    change(f,'        private int _index;', '''        private int _index;
        private int _visits;
        private static long[] Counts = new long[242*5], Ticks = new long[242*5], Joins = new long[242*5];
        private long _done;
        private int _owner;
        static ImageWork()
        {
            AppDomain.CurrentDomain.ProcessExit += (_,_) => {
                for (int j=0; j<Counts.Length; j++)
                    if (Counts[j]!=0) Console.WriteLine($"NODE {j/5} {j%5} {Counts[j]} {Ticks[j]} {Joins[j]} {System.Diagnostics.Stopwatch.Frequency}");
            };
        }''')
    change(f,'                RunWorkers(Math.Min(count, workers));','''                _visits=0;
                _owner=Environment.CurrentManagedThreadId;
                long begin=System.Diagnostics.Stopwatch.GetTimestamp();
                RunWorkers(Math.Min(count, workers));
                long finish=System.Diagnostics.Stopwatch.GetTimestamp();
                int k=index*5+Math.Min(_visits,4);
                Interlocked.Increment(ref Counts[k]);
                Interlocked.Add(ref Ticks[k], finish-begin);
                Interlocked.Add(ref Joins[k], finish-_done);''')
    change(f,'            while (!Failed)','''            bool ran=false;
            while (!Failed)''')
    change(f,'                if (start >= _end) return;', '''                if (start >= _end) {
                    if (ran) Interlocked.Increment(ref _visits);
                    if (Environment.CurrentManagedThreadId==_owner) _done=System.Diagnostics.Stopwatch.GetTimestamp();
                    return;
                }
                ran=true;''')
    change(root/onnx/'CompiledRange.cs','        var x = code[first].Inputs[0].Slot;', '''        if (first == 234)
            for (int j=226; j<=235; j++) {
                var node=code[j];
                string desc=string.Join(",",node.Inputs.Select(v=>$"{v.Slot}@{graph.Offsets[v.Slot]}/{graph.Tensors[v.Slot].Elements*4}"));
                Console.WriteLine($"MAP {j} {node.Op} {desc} -> {node.Output}@{graph.Offsets[node.Output]}/{graph.Tensors[node.Output].Elements*4}");
            }
        var x = code[first].Inputs[0].Slot;''')

def prepare(key):
    root=restore(key)
    f=root/onnx/'ImageOperations.cs'
    if key=='profile':profile(root)
    if 'two' in key:change(f,'int workers = AvailableWorkers;', 'int workers = Math.Min(2, AvailableWorkers);')
    if 'fine' in key:change(f,'workers * 5','workers * 10')
    if 'coarse' in key:change(f,'workers * 5','workers * 2')
    build(key,root)

def trace(key="profile",name="trace"):
    rows=[]
    for w in (1,2):
        run(name,'rctw',key,w,0)
        for line in (ROOT/name/'rctw'/f'{key}-{w}-4-0/run.log').read_text().splitlines():
            if not line.startswith('NODE '):continue
            n,threads,hits,ticks,join,hz=map(int,line.split()[1:])
            rows.append(dict(sessions=w,node=n,participants=threads,hits=hits,total_us=ticks*1e6/hz,join_us=join*1e6/hz))
    save(name,rows)

if __name__=='__main__':
    for k in sys.argv[1:]:
        if k=='trace':trace()
        elif k=='after':
            root=clone('nine-after')
            profile(root)
            build('after',root)
            trace('after','aftertrace')
        elif k=='scan':matrix(k,[(k,2,4) for k in ['base','two','two-fine','two-coarse']],['rctw'])
        else:prepare(k)
