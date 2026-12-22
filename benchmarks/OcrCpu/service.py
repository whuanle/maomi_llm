"""Run one loopback service at a time. Use separate CPU affinity for clients."""
from run import A,B
import os,subprocess,sys,json
H=A/'http'
tool=B/'http'
baseline=H/'baseline/OcrHttp.dll'
final=H/'optimized/OcrHttp.dll'
os.environ['DOTNET_ReadyToRun']='0'
def call(*args):
    print(' '.join(map(str,args)),flush=True)
    subprocess.run(args,check=True)
def batch(name,mode,clients,old=None,extra=()):
    folder=H/name
    if (folder/'rounds.csv').exists(): return
    call(sys.executable,tool/'matrix.py','--mode',mode,'--new',final,'--out',folder,'--clients',*map(str,clients),
         *(['--old',old] if old else []),*extra)
def single(name,*options):
    folder=H/name
    if (folder/'summary.json').exists(): return
    call(sys.executable,tool/'run.py','--dll',final,'--out',folder,*options)

if __name__=='__main__':
    call('dotnet','build',tool,'-c','Release','-p:NuGetAudit=false','-o',final.parent)
    batch('primary','v4',[1,2,4,8,16,32],baseline,['--old-clients','8','--serial',
          A/'results/page-base-w4t1b1-r0/rows.jsonl'])
    batch('mixture','mix',[1,8,32])
    batch('scheduler','v4',[8],final,['--split','tune','--bucket-width','64','--chunk-lines','2',
        '--large-lines','64','--large-workers','2','--pixel-limit','8400000'])
    single('recover','--overload','--split','tune')
    single('sustained','--cycles','6','--clients','8')
    single('serial-page','--clients','1','--sequential')
    for n in ('2','4'): single('threads'+n,'--threads',n,'--clients','8')
    call(sys.executable,tool/'verify.py','--out',H/'extras.csv','--serial',A/'results/page-base-w4t1b1-r0/rows.jsonl',
        *[H/s for s in ('sustained','serial-page','threads2','threads4')])
