"""Ablate fusing skip connections and vectorizing FP32 average pooling."""
from trials import *
def residual(p):
    adapter=p/'TinyDetectorFp32.cs'
    change(adapter,'            plan.BindRange(i, i + 6, (plane + 23) / 24, pair.Run);','''            int units = (plane + 23) / 24;
            // These ten projections add their original input after the second
            // convolution. Only consume the Add when the full range can bind.
            if (i is not (37 or 69 or 125) &&
                plan.BindRange(i, i + 7, units, pair.RunResidual)) continue;
            plan.BindRange(i, i + 6, units, pair.Run);''')
    f=p/'GatedProjection.cs'
    change(f,'''    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal unsafe void Run(ReadOnlySpan<float> x, Span<float> y, int start, int end, CancellationToken ct)
    {''','''    internal void Run(ReadOnlySpan<float> x, Span<float> y, int start, int end, CancellationToken ct) =>
        Compute(x, y, start, end, false, ct);

    internal void RunResidual(ReadOnlySpan<float> x, Span<float> y, int start, int end, CancellationToken ct)
    {
        if (_inputs != _outputs) throw new InvalidOperationException("Residual channels must match.");
        Compute(x, y, start, end, true, ct);
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private unsafe void Compute(ReadOnlySpan<float> x, Span<float> y, int start, int end, bool residual, CancellationToken ct)
    {''')
    change(f,'dst + pixel, _hidden, _outputs, _plane);','dst + pixel, _hidden, _outputs, _plane, skip: residual ? patch : null);')
    change(f,'Tile24.Project(hidden, second, patch, _hidden, _outputs, Tile);','''// The tail writes back to patch. Each group consumes all its
                // residual values before any store to those four channels.
                Tile24.Project(hidden, second, patch, _hidden, _outputs, Tile, skip: residual ? patch : null);''')
    f=p/'Tile24.cs'
    change(f,'bool relu = false)','bool relu = false, float* skip = null)')
    adds='''            // The input tile is still hot. Add it after the last rounded FMA
            // in graph order to avoid a full NCHW read and write pass.
            if (skip != null)
            {
                float* q = skip + o * Tile;
'''
    for i in range(4):
        for reg,k in zip('abc',[0,8,16]):
            adds+=f'                {reg}{i} = Avx.LoadVector256(q + {24*i+k}) + {reg}{i};\n'
    change(f,'            if (relu)',adds+'            }\n            if (relu)')

def pool(p):
    f=p/'ChannelMean.cs'
    code=f.read_text()
    start=code.index('    [MethodImpl')
    s=code[start:].replace('void Run(', 'void Average(').replace('Vector256<double>','Vector128<float>').replace('Sum(', 'SumFloat(')
    s=s.replace('Avx.ConvertToVector128Single(a / Vector256.Create((double)area))','(a / Vector128.Create((float)area))').replace('Avx.ConvertToVector128Single(b / Vector256.Create((double)area))','(b / Vector128.Create((float)area))')
    s=s.replace('Avx.ConvertToVector256Double(Sse.Shuffle','Sse.Shuffle').replace('0xee));','0xee);').replace('0x44));','0x44);')
    f.write_text(code[:code.rindex('}')]+'''
    // GlobalAveragePool accumulates in float, unlike the double ReduceMean.
'''+s)
    change(p/'TinyDetectorFp32.cs','        var up =','''        foreach (int node in new[] { 173, 181, 214, 223 })
            plan.BindRange(node, node, plan.At(node).Shape[1] / 8, ChannelMean.Average);
        var up =''')

def prepare(key):
    p=clone('eight-'+key)
    for old in source.glob('*.txt'):shutil.copyfile(old,p/tiny/old.stem)
    if 'skip' in key:residual(p/tiny)
    if 'pool' in key:pool(p/tiny)
    # Report which bindings succeeded, without instrumenting the inner loop.
    if key=='inspect':
        residual(p/tiny)
        f=p/'src/Maomi.LLM.Runtime.Onnx/CompiledRange.cs'
        change(f,'        if (units < 1', '''        Console.WriteLine($"Bind {first}..{last} input={a}/{nx*4} output={b}/{ny*4}");
        if (units < 1''')
        change(f,'        _ranges ??=', '''        Console.WriteLine($"OK {first}..{last}");
        _ranges ??=''')
    build(key,p)

if __name__=='__main__':
    for action in sys.argv[1:]:
        if action=='probe':
            run('probe','rctw','inspect',1,0)
        elif action=='compare':
            matrix('compare',[(k,w,4) for w in (1,4) for k in ['base','skip','pool','skip-pool']],['rctw'])
        else:prepare(action)
