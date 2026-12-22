"""Promoted v4 gate kernel. Build and validate the exact binaries used in the final measurements."""
from run import run,A,B
import json,hashlib,subprocess,sys,os
from data.score import load
from http_compare import call
from service import H,tool
def build():
    for suffix,kind in [('','normal'),('-net','net')]:
        call(sys.executable,B/'build.py','ship'+suffix,'--kind',kind)
    call('dotnet','run','--project','tests/Maomi.LLM.Ocr.Web.Tests','-c','Release','-p:NuGetAudit=false')
    call('dotnet','build',tool,'-c','Release','-p:NuGetAudit=false','-o',H/'ship')
def models():
    run('numerics','rec-net','ship-net',dump=True)
    d=A/'numerics/rec-net-ship-net-w1t1b1-r0/output'
    n=0
    for p in d.glob('*.bin'):
        old=A/'numerics/rec-net-base-net-w1t1b1-r0/output'/p.name
        assert old.read_bytes()==p.read_bytes()
        n+=p.stat().st_size//4
    assert n==25175000,n
    print(n,'exact')
    for r in range(3):
        for mode in ('crop','page','rec-net'):
            run('ship-test',mode,'ship-net' if mode=='rec-net' else 'ship',4,r=r,split='test',minimum=True)
        run('ship-one','crop','ship',1,r=r,split='test',cpus=(2,))
    for data in ('mobile','edges'):
        run(data,'page','ship',4,r=0,split='test',minimum=True,data=A/'data'/f'{data}.jsonl')
def service():
    os.environ['DOTNET_ReadyToRun']='0'
    for mode in ['v4','mix']:
        parent=H/('ship-'+mode)
        if (parent/'rounds.csv').exists():continue
        call(sys.executable,tool/'matrix.py','--mode',mode,'--new',H/'ship/OcrHttp.dll','--out',parent,
             '--clients',*(['1','2','4','8','16','32'] if mode=='v4' else ['8']),
             '--serial',A/'results/page-base-w4t1b1-r0/rows.jsonl')
    if not (H/'soak/summary.json').exists():
        call(sys.executable,tool/'run.py','--dll',H/'ship/OcrHttp.dll','--out',H/'soak',
             '--clients',8,'--cycles',12)
    call(sys.executable,tool/'verify.py','--out',H/'soak/rounds.csv','--serial',
         A/'results/page-base-w4t1b1-r0/rows.jsonl',H/'soak')
if __name__=='__main__':
    for stage in sys.argv[1:] or ['build','models','service']:
        {'build':build,'models':models,'service':service}[stage]()

