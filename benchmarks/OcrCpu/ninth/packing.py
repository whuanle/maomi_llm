"""Test row-major intermediate and descending chunk sizes in isolation."""
from policy import *

def rows(p):
    f=p/'Stem.cs'
    change(f,'dst + 16 * Plane + offset, Plane, 16, null','dst + 32 * offset + 16 * Width, Width, 16, null')
    change(f,'Pool(src + offset, dst + offset,','Pool(src + offset, dst + 32 * offset,')
    change(f,'src += Plane, dst += Plane','src += Plane, dst += Width')
    f=p/'Spatial.cs'
    change(f,'float* p = src + top * width + first;', '''int pitch = _channels == 32 ? 32 * width : width;
        float* p = src + top * pitch + first;''')
    change(f,'p += width * width','p += _channels == 32 ? width : width * width')
    change(f,'float* line = p + r * width;', 'float* line = p + r * pitch;')
    change(f,'line - stride * width','line - stride * pitch')
    change(f,'float* line = src + (channel * width + r) * width;', '''float* line = _channels == 32 ? src + (r * 32 + channel) * width :
                            src + (channel * width + r) * width;''')

def descent(f):
    change(f,'        private int _next, _end, _step;', '        private int _next, _end, _step, _head, _size;')
    change(f,'                _next = 0;', '''                _head = policy != null && count >= workers * 16 ? workers : 0;
                _size = _head == 0 ? 0 : count * 3 / (4 * workers);
                if (_head > 0) _step = Math.Max(1, count / (workers * 12));
                _next = 0;''')
    change(f,'''                int start = Interlocked.Add(ref _next, _step) - _step;
                if (start >= _end) return;
                _ct.ThrowIfCancellationRequested();
                int end = Math.Min(start + _step, _end);''','''                int index = Interlocked.Increment(ref _next) - 1;
                int start = index < _head ? index * _size : _head * _size + (index - _head) * _step;
                if (start >= _end) return;
                _ct.ThrowIfCancellationRequested();
                int end = Math.Min(start + (index < _head ? _size : _step), _end);''')

def pool(p):
    f=p/'Stem.cs'
    change(f,'            for (; c < Width; c++)','''            if (c == Width - 8)
            {
                var a = Avx.LoadVector256(src + c);
                var d = Avx.LoadVector256(next + c);
                if (Avx.MoveMask(Avx.CompareUnordered(a, d)) == 0)
                {
                    var shift = Vector256.Create(1, 2, 3, 4, 5, 6, 7, 7);
                    var b = Avx2.PermuteVar8x32(a, shift);
                    var e = Avx2.PermuteVar8x32(d, shift);
                    Avx.Store(dst + c, Avx.Max(Avx.Max(a, b), Avx.Max(d, e)));
                    continue;
                }
            }
            for (; c < Width; c++)''')

def build_variant(k):
    root=restore(k)
    policy(root,5)
    if 'row' in k:rows(root/tiny)
    if 'pool' in k:pool(root/tiny)
    if 'step' in k:descent(root/onnx/'ImageOperations.cs')
    build(k,root)

if __name__=='__main__':
    for k in sys.argv[1:]:
        if k=='test':
            matrix('pack',[(k,w,4) for w in (1,4) for k in ['even','row','pool','step','row-pool']],['rctw'],2)
        else:build_variant(k)
