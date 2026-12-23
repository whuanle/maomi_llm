"""Final binaries. Run only when no build, HTTP matrix or other benchmark is active."""
import json, subprocess, sys, shutil
from run import run,A,B,execute,M
from host_matrix import host

models=json.loads((A/'validation/models.json').read_text())['models']
def build():
    for name,kind in [('release','normal'),('release-net','net'),('profile','profile')]:
        subprocess.run([sys.executable,B/'build.py',name,'--kind',kind],check=True)
    old=A/'stock'
    old.mkdir(exist_ok=True)
    shutil.copytree(A/'base',old,dirs_exist_ok=True)
    for filename in ('Runner.dll','Runner.pdb'):
        shutil.copy(A/'release'/filename,old/filename)
    d=A/'diag-final'
    execute(d,['dotnet',A/'profile/Runner.dll','page',A/'data/pages.jsonl','tune',d,M/'v4.gguf',M/'det.onnx',1,True,'v4'],
        dict(DOTNET_TieredCompilation='0',DOTNET_ReadyToRun='0',DOTNET_PROCESSOR_COUNT='1',OCR_PROFILE=str(d)),[2])
def compare():
    # Keep uncompressed predictions, including IDs and probabilities for every line.
    for r in range(3):
        for mode in ['pixels','page','crop','rec-net']:
            run('final',mode,'release-net' if mode=='rec-net' else 'release',4,r=r,split='test',minimum=True)
        for mode in ['pixels','page','crop']:
            run('final',mode,'stock',4,r=r,split='test',minimum=True)
        for e in ['ort','ov']:
            host('page',e,4,r,'test')
        for engine in (['release','stock'] if r==1 else ['stock','release']):
            run('detector','pixels',engine,1,1,r,'test',[2],r2r=1,minimum=True)
            run('detector-jit','pixels',engine,1,1,r,'test',[2],minimum=True)
    for dataset in ['detection','mobile','edges']:
        run(dataset,'pixels' if dataset=='detection' else 'page','release',4,r=0,split='test',
            minimum=True,data=A/'data'/f'{dataset}.jsonl')
    for key in ['pp-ocrv6-small-det-onnx']:
        for e in ['stock','release']:
            run('multi/'+key,'pixels',e,4,det=models[key]['entry'],minimum=True)
def multi():
    for r in range(3):
        for key,version in [('v3-en','v3'),('v3-zh','v3'),('v5','v5'),('pp-ocrv6-tiny-rec-gguf-f32','v6')]:
            for e in (['stock','release'] if r!=1 else ['release','stock']):
                run('multi/'+key,'crop',e,4,r=r,split='test',rec=models[key]['entry'],version=version)
    for size in ['tiny','small','medium']:
        for fmt in ['gguf-f16','gguf-f32','safetensors']:
            key=f'pp-ocrv6-{size}-rec-{fmt}'
            if size=='tiny' and fmt=='gguf-f32': continue
            for e in ['stock','release']:
                run('multi/'+key,'crop',e,4,rec=models[key]['entry'],version='svtr' if size!='tiny' else 'v6')
    for e in ['stock','release']:
        run('multi/v5-safetensors','crop',e,4,rec=models['pp-ocrv5-mobile-rec-safetensors']['entry'],version='v5')
if __name__=='__main__':
    for phase in sys.argv[1:] or ['build','compare','multi']:
        {'build':build,'compare':compare,'multi':multi}[phase]()
