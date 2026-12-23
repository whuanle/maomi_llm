"""Generate ablations from the frozen seventh-round source files."""
from bench import *
from recognition_trials import clone,change
import shutil
tiny=Path('src/Maomi.LLM.Runtime.Ocr.PpOcrV6.Tiny.Det.Fp32')
source=B/'eighth/baseline'
def spatial(p):
    file=p/'Spatial.cs'
    s=file.read_text()
    begin=s.index('                        for (int j = 0; j < 24;')
    end=s.index('                    }\n                    Tile24.Project',begin)
    s=s[:begin]+'''                        // Each block has 48 inputs. The left tap is the right
                        // tap shifted by a single pixel. Only the halo needs a scalar load.
                        float* q = line + offset + 1;
                        var a = Avx.LoadVector256(q);
                        var b = Avx.LoadVector256(q + 8);
                        var c = Avx.LoadVector256(q + 16);
                        var d = Avx.LoadVector256(q + 24);
                        var e = Avx.LoadVector256(q + 32);
                        var f = Avx.LoadVector256(q + 40);
                        var first = ShuffleOdd(a, b);
                        var middle = ShuffleOdd(c, d);
                        var last = ShuffleOdd(e, f);
                        Avx.Store(p + 24, ShuffleEven(a, b));
                        Avx.Store(p + 32, ShuffleEven(c, d));
                        Avx.Store(p + 40, ShuffleEven(e, f));
                        Avx.Store(p + 48, first);
                        Avx.Store(p + 56, middle);
                        Avx.Store(p + 64, last);
                        var shift = Vector256.Create(7, 0, 1, 2, 3, 4, 5, 6);
                        var x0 = Avx2.PermuteVar8x32(first, shift);
                        var x1 = Avx2.PermuteVar8x32(middle, shift);
                        var x2 = Avx2.PermuteVar8x32(last, shift);
                        Avx.Store(p, x0.WithElement(0, offset < 0 ? 0f : line[offset]));
                        Avx.Store(p + 8, Avx.Blend(x1, x0, 1));
                        Avx.Store(p + 16, Avx.Blend(x2, x1, 1));
'''+s[end:]
    file.write_text(s)

def gate(p):
    file=p/'GatedProjection.cs'
    s=file.read_text()
    a=s.index('        for (float* p = hidden;')
    b=s.index('    }\n\n    // Match',a)
    file.write_text(s[:a]+'''        // Every hidden plane contains three full vectors.
        for (float* p = hidden; p < end; p += 24)
        {
            var x = Avx.LoadVector256(p);
            var y = Avx.LoadVector256(p + 8);
            var z = Avx.LoadVector256(p + 16);
            var a = x / div;
            var b = y / div;
            var c = z / div;
            Avx.Store(p, (x * (Erf(a) + shift)) * scale);
            Avx.Store(p + 8, (y * (Erf(b) + shift)) * scale);
            Avx.Store(p + 16, (z * (Erf(c) + shift)) * scale);
        }
'''+s[b:])

def align(p):
    # Partition the 8x-expanded branch in multiples of eight so no shared
    # interior prefix must be regenerated across separate scheduler stripes.
    change(p/'TinyDetectorFp32.cs','234, 235, 160','234, 235, 20')
    change(p/'Sliding.cs','int start, int end, CancellationToken ct)\n    {','''int firstBand, int lastBand, CancellationToken ct)
    {
        int start = firstBand * 8, end = lastBand * 8;''')

def stem(p):
    # Reuse the second layer when neighboring first-layer activations are identical.
    file=p/'Stem.cs'
    s=file.read_text().replace('dst + 16 * Plane + offset, Plane, 16, null);','dst + 16 * Plane + offset, Plane, 16, r > start + 1 ? dst + 16 * Plane + offset - Width : null, prev);')
    s=s.replace('float* rows = stackalloc float[2 * Pitch * 8];','float* rows = stackalloc float[3 * Pitch * 8];').replace('Span<float>(rows, 2 *','Span<float>(rows, 3 *')
    s=s.replace('float* b = rows + Pitch * 8;','float* b = rows + Pitch * 8;\n            float* prev = b + Pitch * 8;')
    s=s.replace('float* tmp = a; a = b; b = tmp;','float* tmp = prev; prev = a; a = b; b = tmp;')
    s=s.replace('int inputs, int col)','int inputs, int col, float* prev)').replace('new ReadOnlySpan<int>(p - Width, length)','new ReadOnlySpan<int>(prev + i * plane + col, length)')
    s=s.replace('int outputs, float* previous)','int outputs, float* previous, float* prev = null)').replace('plane, inputs, col))','plane, inputs, col, prev == null ? top - Width : prev))')
    file.write_text(s)

def build_candidate(key):
    root=clone('eight-'+key)
    p=root/tiny
    for old in source.glob('*.txt'):shutil.copyfile(old,p/old.stem)
    if key!='base':
        for item in key.split('-'):
            {'gate':gate,'align':align,'stem':stem,'spatial':spatial}[item](p)
    build(key,root)

if __name__=='__main__':
    for key in sys.argv[1:]:
        if key=='tune':
            keys=['base','spatial','align','gate','stem','spatial-align-stem']
            matrix('tune',[(k,w,4) for w in (1,4) for k in keys],['rctw'],2)
        else:build_candidate(key)
