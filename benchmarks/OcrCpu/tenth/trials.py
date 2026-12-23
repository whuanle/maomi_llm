"""Private builds. Keep previous round's CPU clamp and frozen graph as controls."""
from bench import *
from recognition_trials import clone
import shutil
tiny=Path('src/Maomi.LLM.Runtime.Ocr.PpOcrV6.Tiny.Det.Fp32')
base=B/'tenth/baseline'
def restore(k):
    p=clone('ten-'+k)
    for old in base.glob('*.txt'):shutil.copyfile(old,p/tiny/old.stem)
    return p

def prepare(k):
    p=restore(k)
    if k=='eight':
        for old in (B/'ninth/baseline').glob('*.txt'):
            folder=Path('src/Maomi.LLM.Runtime.Onnx') if old.stem in ('ImageOperations.cs','CompiledRange.cs','OnnxModel.cs') else tiny
            shutil.copyfile(old,p/folder/old.stem)
    elif k!='base':raise ValueError(k)
    build(k,p)

if __name__=='__main__':
    for k in sys.argv[1:]:
        if k=='recheck':matrix(k,[(key,2,4) for key in ('eight','base')],rounds=4)
        else:prepare(k)
