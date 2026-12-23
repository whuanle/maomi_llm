"""Profile one session in private builds. Exclude warm-up from the timing counters."""
from trials import *
def instrument(key):
    root=restore(key) if key=='oldtrace' else clone('ten-'+key)
    f=root/'src/Maomi.LLM.Runtime.Onnx/CompiledGraph.cs'
    s=f.read_text(encoding='utf-8-sig')
    cut=s.index('    internal void Execute(')
    entry=s.index('        int count = stop ?? code.Length;',cut)
    start=s.index('            var n = code[i];',entry)
    end=s.index('\n        }\n    }',start)
    s=s[:cut]+'''    private int _pages;
    private readonly long[] _ticks=new long[242];
    private readonly int[] _ends=new int[242];

'''+s[cut:entry]+'''        if (++_pages==1)
            AppDomain.CurrentDomain.ProcessExit += (_,_) => {
                for(int k=0;k<242;k++)
                    if(_ticks[k]!=0)
                        Console.WriteLine($"COST {k} {_ends[k]} {code[k].Op} {_pages-5} {_ticks[k]} {System.Diagnostics.Stopwatch.Frequency}");
            };
'''+s[entry:start]+'''            int firstStep=i;
            long stamp=System.Diagnostics.Stopwatch.GetTimestamp();
            try {
'''+s[start:end]+'''
            } finally {
                if (_pages>5) {
                    _ticks[firstStep]+=System.Diagnostics.Stopwatch.GetTimestamp()-stamp;
                    _ends[firstStep]=i;
                }
            }'''+s[end:]
    f.write_text(s)
    build(key,root)
def main():
    rows=[]
    for key in ['oldtrace','newtrace']:
        instrument(key)
        for cores in [1,4]:
            stats=run('nodes','rctw',key,1,0,cores)
            group=[]
            folder=ROOT/'nodes/rctw'/f'{key}-1-{cores}-0'
            for line in (folder/'run.log').read_text().splitlines():
                if not line.startswith('COST '):continue
                _,start,end,op,hits,ticks,hz=line.split()
                assert int(hits)==stats['count']==120
                group.append(dict(key=key,cores=cores,start=start,end=end,firstOp=op,pages=hits,
                                  meanUs=int(ticks)*1e6/int(hits)/int(hz)))
            total=sum(x['meanUs'] for x in group)
            assert any(x['start']=='234' and x['end']=='235' for x in group)
            for x in group:x['percent']=100*x['meanUs']/total
            rows.extend(group)
            print(key,cores,total,sorted(group,key=lambda x:-x['meanUs'])[:3])
    save('nodes',rows)

if __name__=='__main__':main()
