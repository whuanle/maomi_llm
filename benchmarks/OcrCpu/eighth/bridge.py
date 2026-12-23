"""Bind the overlapping 1x1 activation through its preceding 3x3 range."""
from pyramid import *

def bridge(p):
    f=p/'Spatial.cs'
    change(f,'    internal Spatial(int channels, ReadOnlySpan<float> weights, ReadOnlySpan<float> bias)', '''    private readonly float[]? _point;

    internal Spatial(int channels, ReadOnlySpan<float> weights, ReadOnlySpan<float> bias,
        ReadOnlySpan<float> point = default, ReadOnlySpan<float> pointBias = default)''')
    change(f,'        _channels = channels;', '''        _channels = channels;
        if (!point.IsEmpty) _point = Tile24.Pack(point, pointBias, 16, 32);''')
    change(f,'        int plane = side * side;', '''        int plane = side * side;
        int outputs = _point == null ? 16 : 32;''')
    change(f,'y.Length != 16 * plane','y.Length != outputs * plane')
    change(f,'i < 16; i++','i < outputs; i++')
    change(f,'        fixed (float* src = x, dst = y, weights = _weights)', '''        // Nodes 9 and 11 alias in the graph arena. Keep the intermediate
        // ReLU tile on the stack so that the outer range can run in parallel.
        float* hidden = stackalloc float[16 * 24];
        fixed (float* src = x, dst = y, weights = _weights, point = _point)''')
    change(f,'                    Tile24.Project(patch, weights, dst + row * side + left, 9 * _channels, 16, plane, true);','''                    float* output = dst + row * side + left;
                    if (point == null)
                        Tile24.Project(patch, weights, output, 9 * _channels, 16, plane, true);
                    else
                    {
                        Tile24.Project(patch, weights, hidden, 9 * _channels, 16, 24, true);
                        Tile24.Project(hidden, point, output, 16, 32, plane, true);
                    }''')
    f=p/'TinyDetectorFp32.cs'
    change(f,'plan.BindRange(8, 9, 160, new Spatial(32, Weight(8), Weight(8, 2)).Run);',
        'plan.BindRange(8, 11, 160, new Spatial(32, Weight(8), Weight(8, 2), Weight(10), Weight(10, 2)).Run);')
    change(f,'{ 10, 172,','{ 172,')
    change(f,'default, i == 10);','default, false);')
    change(f,'i == 10 ? 11 : i','i')

def widen(p):
    # Node 10 originally runs on the double-accumulating path (16 inputs).
    f=p/'Spatial.cs'
    change(f,'float[]? _point','double[]? _point')
    change(f,'Tile24.Pack(point, pointBias, 16, 32);','Array.ConvertAll(Tile24.Pack(point, pointBias, 16, 32), x => (double)x);')
    change(f,', point = _point)',')\n        fixed (double* point = _point)')
    change(f,'Tile24.Project(hidden, point, output, 16, 32, plane, true);','Project16(hidden, point, output, plane);')
    code='''
    // The small projection accumulates in double. Convert each 12-pixel
    // strip once and use the same four-filter packing as Tile24.
    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void Project16(float* src, double* weights, float* output, int plane)
    {
        double* patch = stackalloc double[12 * 16];
        for (int x = 0; x < 24; x += 12)
        {
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 12; j += 4)
                    Avx.Store(patch + i * 12 + j, Avx.ConvertToVector256Double(Sse.LoadVector128(src + i * 24 + x + j)));
            double* w = weights;
            for (int o = 0; o < 32; o += 4)
            {
'''
    for i in range(4):
        code+=f'                var a{i} = Avx.BroadcastScalarToVector256(w + {i}); var b{i} = a{i}; var c{i} = a{i};\n'
    code+='''                w += 4;
                for (double* p = patch; p < patch + 12 * 16; p += 12, w += 4)
                {
                    var a = Avx.LoadVector256(p);
                    var b = Avx.LoadVector256(p + 4);
                    var c = Avx.LoadVector256(p + 8);
'''
    for i in range(4):
        code+='                    '+('var ' if not i else '')+f'weight = Avx.BroadcastScalarToVector256(w + {i});\n'
        for r in 'abc':code+=f'                    {r}{i} = Fma.MultiplyAdd({r}, weight, {r}{i});\n'
    code+='                }\n'
    for i in range(4):
        for r,j in zip('abc',(0,4,8)):
            code+=f'                Sse.Store(output + (o + {i}) * plane + x + {j}, Sse.Max(Avx.ConvertToVector128Single({r}{i}), Vector128<float>.Zero));\n'
    f.write_text(f.read_text().rstrip()[:-1]+code+'''            }
        }
    }
}
''')

if __name__=='__main__':
    for key in sys.argv[1:]:
        if key=='compare':
            matrix('bridge',[(k,w,4) for w in (1,4) for k in ['final','wide']],['rctw'])
            continue
        assert key in ('wide','bridge')
        p=clone('eight-'+key)
        for old in source.glob('*.txt'):shutil.copyfile(old,p/tiny/old.stem)
        residual(p/tiny)
        pool(p/tiny)
        bridge(p/tiny)
        if key=='wide':widen(p/tiny)
        build(key,p)
        try:run('check','rctw',key,1,0,4,True)
        except AssertionError as exc:
            if key!='bridge' or exc.args!=(('rctw',0),):raise
            print('Rejected FP32 projection, different probabilities.')
