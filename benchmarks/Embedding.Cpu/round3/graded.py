"""Repeat the graded subset, proving output equivalence to R1 before reusing the original ranking metrics."""
from measure import *
import subprocess,csv
src=base/'nfc-graded'
dest=exp/'nfc'
model=models[1]
command=['dotnet',exp/'new'/'Embedding.Cpu.dll',model,run.root/model/'model.safetensors',src/'input.tsv','1','1',dest,'100','packed']
subprocess.run(command,env=os.environ|{'DOTNET_PROCESSOR_COUNT':'1','DOTNET_TieredCompilation':'0'},check=True)
saved=src/'fast'/'nfc.bin'
def meta(f):
    return [(x['key'],x['tokens'],x['truncated'],x['dim']) for x in csv.DictReader(f.open())]
rows=meta(dest.with_suffix('.csv'))
assert len(rows)==1100 and rows==meta(saved.with_suffix('.csv'))
assert saved.read_bytes()==dest.with_suffix('.bin').read_bytes()
receipt=dict(count=len(rows),old=run.digest(saved),new=run.digest(dest.with_suffix('.bin')),inputs=run.digest(src/'input.tsv'))
run.save(here/'graded.json',receipt)
print(receipt)
