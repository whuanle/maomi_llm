"""Generate private tuning builds. Run from the final fifth tree with the archived fourth-round overlay."""
from recognition_trials import change,build,v4,pc,run,A,B
from fifth_address import original as copy_source
from point_trials import compare
import sys

from zipfile import ZipFile

def clone(name):
    """Recreate the pre-release trial dispatcher in a private directory only."""
    root=copy_source(name)
    with ZipFile(A/'ocr-fourth-source.zip') as old:
        files=[pc/'ClippedSwish.cs']
        if name in ('f5zero','f5channels'):
            files.extend([pc/'ChannelsLastPlan.cs',pc/'CompactPointwise.cs',v4/'RecognitionPlan.cs'])
        for file in files:
            (root/file).write_bytes(old.read('maomi_llm/'+file.as_posix()))
    if name in ('f5zero','f5channels'):return root
    p=root/pc/'ChannelsLastPlan.cs'
    change(p,'DepthKernel? Depth = null);','DepthKernel? Depth = null, PoolKernel? Point = null);')
    change(p,'    private readonly PoolKernel?[]? _points;\n','')
    change(p,'        if (packPoint != null) _points = new PoolKernel?[layout.End];\n','')
    change(p,'            if (point != null) _points![i] = point;\n','')
    change(p,'canCompact, direct, depth);','canCompact, direct, depth, point);')
    change(p,'            var point = _points?[i];\n','')
    change(p,'activated, point);','activated, layer.Point);')
    change(p,'skip].Output), point);','skip].Output), layer.Point);')
    change(p,'if (point != null)','if (layer.Point != null)')
    change(p,'                point(executor.Buffer','                layer.Point(executor.Buffer')
    p=root/v4/'GatedPoint.cs'
    change(p,'private static int Select','internal static int Select')
    change(p,'Unsafe.Add(ref x, k)','Unsafe.Add(ref x, k + 0 * Channels)')
    change(p,'a0.StoreUnsafe(ref y);','a0.StoreUnsafe(ref y, 0 * Channels);')
    change(p,'b0.StoreUnsafe(ref y, 8);','b0.StoreUnsafe(ref y, 0 * Channels + 8);')
    return root

if __name__=='__main__' and 'index' in sys.argv:
    build(clone('f5index'),'f5index')
    compare('f5-index',['fourth','f5index'])

def zeros():
    name='f5zero'
    root=clone(name)
    change(root/pc/'ChannelsLastPlan.cs','var gate = executor.Buffer(arena, n.Inputs[1]);','''var gate = executor.Buffer(arena, n.Inputs[1]);
            int zeros=0;
            foreach(var val in gate) if(val==0) zeros++;
            Console.WriteLine($"gate,{i},{gate.Length},{zeros}");''')
    build(root,name)
    run('f5probe','crop',name,1,cpus=(2,))
    lines=(A/'f5probe'/f'crop-{name}-w1t1b1-r0/run.log').read_text().splitlines()
    for node in (174,196):
        hits=[int(l.split(',')[3]) for l in lines if l.startswith(f'gate,{node},')][-95:]
        print(node,len(hits),min(hits),sum(hits)/len(hits),max(hits))

if __name__=='__main__' and 'zeros' in sys.argv:zeros()

def probe():
    (B/'fifth').mkdir(exist_ok=True)
    name='f5channels'
    root=clone(name)
    snippet="""            if (shape[1]>=128 && shape[2]>1 && n.Groups==1 && g.Values[n.Inputs[1]].Shape[2]==1)
            {
                var x=executor.Buffer(arena,n.Inputs[0]);
                int z=0,c=0,bz=0;
                for (int k=0;k<shape[1];k++)
                {
                    int count=0,same=0;
                    for (int j=k;j<x.Length;j+=shape[1])
                    {
                        if (x[j]==0) count++;
                        if (x[j]==x[k]) same++;
                    }
                    if (count==x.Length/shape[1]) z++;
                    if (same==x.Length/shape[1]) c++;
                }
                for (int s=0;s<x.Length;s+=6*shape[1])
                for (int k=0;k<shape[1];k++)
                {
                    int m=0;
                    for (int t=0;t<6;t++) if(x[s+t*shape[1]+k]==0) m++;
                    if(m==6) bz++;
                }
                Console.WriteLine($"stat,{i},{shape[1]},{z},{c},{bz*6.0/x.Length}");
            }
"""
    p=root/pc/'ChannelsLastPlan.cs'
    change(p,'            var kernel = layer.Convolution!;',snippet+'            var kernel = layer.Convolution!;')
    build(root,name)
    run('f5probe','crop',name,1,cpus=(2,))
    lines=(A/'f5probe'/f'crop-{name}-w1t1b1-r0/run.log').read_text().splitlines()
    import statistics as st
    with (B/'fifth/channels.csv').open('w') as f:
        print('node,channels,samples,zeroAverage,constantAverage,zeroSixFraction,minZero,maxZero',file=f)
        for node in (73,89,105,121,137,153,175,197,213,229):
            hits=[list(map(float,l.split(',')[2:])) for l in lines if l.startswith(f'stat,{node},')][-95:]
            vals=list(zip(*hits))
            result=[node,int(vals[0][0]),len(hits),*map(st.mean,vals[1:]),min(vals[1]),max(vals[1])]
            print(result)
            print(*result,sep=',',file=f)
if __name__=='__main__' and 'probe' in sys.argv:probe()

def panel(name,kind):
    root=clone(name)
    p=root/v4/'GatedPoint.cs'
    if kind=='rows':
        change(p,'        for (int col = 0; col < Channels; col += 16)','''        Span<float> tile = stackalloc float[6 * Channels];
        for (int row = 0; row < x.Length; row += 6 * Channels)''')
        change(p,'''            ref float weights = ref _weights[col * Channels];
            for (int row = 0; row < x.Length; row += 6 * Channels)
                Tile(ref Unsafe.Add(ref src, row), ref weights, ref _bias[col],''','''            for (int k=0; k<count; k++)
                for (int i=0; i<6; i++) tile[k*6+i]=Unsafe.Add(ref src,row+i*Channels+indices[k]);
            for (int col=0;col<Channels;col+=16)
                Tile(ref tile[0], ref _weights[col*Channels], ref _bias[col],''')
        s=p.read_text()
        for i in range(6):
            s=s.replace(f'Unsafe.Add(ref x, k + {i} * Channels)',f'Unsafe.Add(ref x, {i})')
        p.write_text(s.replace('b5 = Fma.MultiplyAdd(v, hi, b5);','b5 = Fma.MultiplyAdd(v, hi, b5);\n            x = ref Unsafe.Add(ref x,6);'))
    elif kind=='packed':
        change(p,'        for (int col = 0; col < Channels; col += 16)','''        Span<float> packed = stackalloc float[16 * Channels];
        for (int col = 0; col < Channels; col += 16)''')
        change(p,'            ref float weights = ref _weights[col * Channels];','''            ref float weights = ref packed[0];
            for (int i=0;i<count;i++)
                _weights.AsSpan(col*Channels+indices[i]*16,16).CopyTo(packed[(i*16)..]);''')
        change(p,'ref float w = ref Unsafe.Add(ref panel, k * 16);','ref float w = ref panel;\n            panel = ref Unsafe.Add(ref panel, 16);')
    elif kind=='unroll':
        s=p.read_text()
        start=s.index('        foreach (int k in indices)')
        end=s.index('        a0.StoreUnsafe')
        body=s[s.index('            ref float w =',start):end-10]
        code='''        int i = 0;
        for (; i + 1 < indices.Length; i+=2)
        {
'''
        for n in [0,1]:
            code+='            {\n                int k=indices[i+'+str(n)+'];\n'+body+'            }\n'
        code+='        }\n        if (i<indices.Length)\n        {\n            int k=indices[i];\n'+body+'        }\n'
        p.write_text(s[:start]+code+s[end:])
    build(root,name)

if __name__=='__main__' and 'panel' in sys.argv:
    for kind in ('packed','rows','unroll'):panel('f5'+kind,kind)
    compare('f5-panels',['fourth','f5index','f5packed','f5rows','f5unroll'])


def gate24(name,m):
    root=clone(name)
    p=root/v4/'GatedPoint.cs'
    s=p.read_text()
    # Always pad the last (two-pixel) tail by overlapping the last full tile.
    s=s[:s.index('    [MethodImpl')]
    n={4:24,3:32}[m]
    import re
    s=re.sub(r'\b16\b',str(n),s)
    s=s.replace('(col & ~15)',f'(col/{n}*{n})').replace('(col & 15)',f'(col%{n})')
    s=s.replace('row += 6 * Channels)','row += '+str(m)+' * Channels)\n            {\n                row=Math.Min(row,x.Length-'+str(m)+'*Channels);').replace('indices[..count]);','indices[..count]);\n            }')
    s+='''
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Tile(ref float x, ref float panel, ref float bias, ref float y, ReadOnlySpan<int> indices)
    {
'''
    for t in range(12):s+=f'        var a{t}=Vector256.LoadUnsafe(ref bias,{t*8%n});\n'
    s+='        foreach (int k in indices)\n        {\n'
    for t in range(n//8):s+=f'            var w{t}=Vector256.LoadUnsafe(ref panel,(nuint)(k*{n}+{t*8}));\n'
    for r in range(m):
        s+=f'            var v{r}=Vector256.Create(Unsafe.Add(ref x,k+{r}*Channels));\n'
        for j in range(n//8):
            t=r*n//8+j
            s+=f'            a{t}=Fma.MultiplyAdd(v{r},w{j},a{t});\n'
    s+='        }\n'
    for t in range(12):s+=f'        a{t}.StoreUnsafe(ref y,{t*8//n}*Channels+{t*8%n});\n'
    p.write_text(s+'    }\n}\n')
    build(root,name)

if __name__=='__main__' and 'check' in sys.argv:
    compare('f5-check',['fourth','f5index','f5packed','f5rows'],workers=4,split='test')
if __name__=='__main__' and 'layout' in sys.argv:
    gate24('f5x24',4)
    gate24('f5x32',3)
    compare('f5-layout',['fourth','f5index','f5x24','f5x32'],workers=4,split='test')


def swish(name,size):
    root=clone(name)
    p=root/pc/'ClippedSwish.cs'
    body=f'''            ref float src = ref MemoryMarshal.GetReference(x);
            ref float dst = ref MemoryMarshal.GetReference(y);
            for (; i <= x.Length - {size}; i += {size})
            {{
                if ((i & 255) == 0) ct.ThrowIfCancellationRequested();
'''
    for a in range(0,size,8):
        body+=f'                vectors.Apply(Vector256.LoadUnsafe(ref src,(nuint)(i+{a}))).StoreUnsafe(ref dst,(nuint)(i+{a}));\n'
    marker='            for (; i <= x.Length - 8; i += 8)'
    change(p,marker,body+'            }\n'+marker)
    build(root,name)

if __name__=='__main__' and 'activation' in sys.argv:
    for n in (32,64):swish('f5sw'+str(n),n)
    compare('f5-swish',['f5index','f5sw32','f5sw64'],workers=4,split='test')
