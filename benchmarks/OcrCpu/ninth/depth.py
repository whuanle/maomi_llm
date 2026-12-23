"""Evaluate four, five and ten independent width vectors for each depthwise filter."""
from packing import *
def width(root,lanes):
    f=root/tiny/'Depthwise5.cs'
    s=f.read_text()
    s=s[:s.index('                    for (int col')]+f'''                    for (int col = 0; col < width; col += {8*lanes})
                    {{
'''
    for i in range(0,lanes,5):
        s+='                        '+' '.join(f'var t{j} = bias;' for j in range(i,min(lanes,i+5)))+'\n'
    for i,r in enumerate('abcde'):
        s+='                        Row('+r+' + col, kernel + '+str(i*5)+', '+', '.join('ref t'+str(i) for i in range(lanes))+');\n'
    s+='                        float* target = dst + channel * plane + r * width + col;\n'
    for i in range(0,lanes,2):
        s+='                        '+' '.join(f'Avx.Store(target + {j*8}, t{j});' for j in range(i,i+2))+'\n'
    old=f.read_text()
    s+=old[old.index('                    }\n                    float* temp'):old.index('    private static unsafe void Row')]
    s+='    private static unsafe void Row(float* p, float* w,\n'
    for i in range(0,lanes,5):
        s+='        '+', '.join('ref Vector256<float> '+'t'+str(j) for j in range(i,min(i+5,lanes)))+(',\n' if i+5<lanes else ')\n')
    s+=old[old.index('    {\n        for (int i = 0; i < 5;'):old.index('            a = Fma.')]
    for j in range(lanes):
        a='t'+str(j)
        s+=f'            {a} = Fma.MultiplyAdd(Avx.LoadVector256(p + i + {j*8}), weight, {a});\n'
    f.write_text(s+'        }\n    }\n}\n')

if __name__=='__main__':
    for k in sys.argv[1:]:
        if k=='test':
            matrix('depth',[(key,w,4) for w in (4,1) for key in ('even','ten','ten-pool')],['rctw'],3)
        else:
            root=restore(k)
            policy(root,5)
            width(root,10)
            if 'pool' in k:pool(root/tiny)
            build(k,root)
