"""Generate a private recognizer candidate without modifying product sources.

Example:
  python benchmarks/OcrCpu/seventh/rec/candidate.py f7panel panel --build
  python benchmarks/OcrCpu/seventh/rec/candidate.py f7ctc ctc --build
  python benchmarks/OcrCpu/seventh/rec/candidate.py f7both panel ctc --build
Only copied files within a new artifacts/ocr-cpu/<name>-src tree are edited.
"""
import argparse
from pathlib import Path
import re
import sys
from textwrap import indent

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from recognition_trials import A, clone, change, build, v4


def panel(root):
    p=root/v4/'GatedPoint.cs'
    change(p,'Span<int> indices, CancellationToken ct)','Span<ushort> indices, CancellationToken ct)')
    change(p,'indices[count++] = i;','indices[count++] = (ushort)i;')
    change(p,'Span<int> indices = stackalloc int[Channels];',
        '''// A channel number fits in 9 bits. Loading an unsigned 16-bit index
        // also zero-extends it to register width on x64.
        Span<ushort> indices = stackalloc ushort[Channels];''')
    change(p,'''            for (int row = 0; row < x.Length; row += 6 * Channels)
                Tile(ref Unsafe.Add(ref src, row), ref weights, ref _bias[col],
                    ref Unsafe.Add(ref dst, row + col), indices[..count]);''',
        '''            Panel(ref src, ref weights, ref _bias[col], ref Unsafe.Add(ref dst, col),
                indices[..count], x.Length);''')
    code=p.read_text(encoding='utf8')
    anchor='    [MethodImpl(MethodImplOptions.AggressiveOptimization)]'
    assert code.count(anchor)==1
    body=code[code.index('        var a0 = Vector256.LoadUnsafe(ref bias);'):code.rindex('\n    }')]
    body=body.replace('foreach (int k in indices)','foreach (ushort k in indices)')
    # Never advance a byref past the last valid element. Derive both from
    # each tile's row number, preserving zero-trip K and the original FMA order.
    code=code[:code.index(anchor)]+'''    // Keep every six-pixel tile of a 16-output panel in one frame.
    // On Windows x64 this amortizes saving and restoring nonvolatile XMM registers.
    // Run has validated complete, distinct tiles and all channel indices.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Panel(ref float src, ref float panel, ref float bias, ref float dst,
        ReadOnlySpan<ushort> indices, int elements)
    {
        for (int row = 0; row < elements; row += 6 * Channels)
        {
            ref float x = ref Unsafe.Add(ref src, row);
            ref float y = ref Unsafe.Add(ref dst, row);
'''+indent(body,'    ')+'''
        }
    }
}
'''
    p.write_text(code,encoding='utf8')


def ctc(root):
    p=root/v4/'Classifier.cs'
    change(p,'''            for (int row = 0; row < Steps; row += 4)
                Tile(ref Unsafe.Add(ref input, row * Inner), ref panel, ref add,
                    ref Unsafe.Add(ref output, row * Classes + column));''',
        '''            Panel(ref input, ref panel, ref add, ref Unsafe.Add(ref output, column));''')
    code=p.read_text(encoding='utf8')
    anchor='    [MethodImpl(MethodImplOptions.AggressiveOptimization)]'
    body=code[code.index('        // 4 rows × 3 YMM'):code.rindex('\n    }')]
    # The panel cursor is local to the tile. Do not form a byref beyond
    # the final class; only the local weight pointer advances inside the loop.
    code=code[:code.rindex(anchor)]+'''    // All ten tiles share the same 120 x 24 panel and a single SIMD frame.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Panel(ref float input, ref float weights, ref float bias, ref float output)
    {
        for (int row = 0; row < Steps; row += 4)
        {
            ref float x = ref Unsafe.Add(ref input, row * Inner);
            ref float dst = ref Unsafe.Add(ref output, row * Classes);
            ref float panel = ref weights;
'''+indent(body,'    ')+'''
        }
    }
}
'''
    p.write_text(code,encoding='utf8')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('features',nargs='+',choices=['panel','ctc'])
    ap.add_argument('--build',action='store_true')
    a=ap.parse_args()
    if not re.fullmatch(r'f7[A-Za-z0-9_-]+',a.name) or len(set(a.features))!=len(a.features):
        ap.error('Expected a distinct f7... build name and unique feature names.')
    if (A/a.name).exists() or (A/(a.name+'-src')).exists():
        raise FileExistsError('Use a fresh candidate name')
    root=clone(a.name)
    for key in a.features:
        {'panel':panel,'ctc':ctc}[key](root)
    print(root/v4,flush=True)
    if a.build:build(root,a.name)


if __name__=='__main__':main()
