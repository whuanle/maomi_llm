"""Compare address generation for the gated projection with the same FP32 operations."""
from recognition_trials import clone,change,build,v4
from point_trials import compare
import sys

def original(name):
    root=clone(name)
    p=root/v4/'GatedPoint.cs'
    change(p,'''ref float w = ref Unsafe.Add(ref panel, (nint)k * 16);
            ref float pixel = ref Unsafe.Add(ref x, (nint)k);''','ref float w = ref Unsafe.Add(ref panel, k * 16);')
    change(p,'Vector256.Create(pixel)','Vector256.Create(Unsafe.Add(ref x, k))')
    for i in range(1,6):
        change(p,f'Unsafe.Add(ref pixel, {i} * Channels)',f'Unsafe.Add(ref x, k + {i} * Channels)')
    return root

if __name__=="__main__":
    if 'build' in sys.argv:build(original('fifth'),'fifth')
    if 'test' in sys.argv:compare('f5-address',['fifth','f5addr'],workers=4,split='test')
