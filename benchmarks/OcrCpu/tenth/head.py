"""Generate private head kernels for isolated timing and check bit equality."""
from trials import *
import os
def generate(k):
    s=(base/'Sliding.cs.txt').read_text()
    if k=='base':return s
    if k=='final':return (tiny/'Sliding.cs').read_text(encoding='utf-8-sig')
    cut=s.index('    [SkipLocalsInit]')
    project=s[s.index('    [MethodImpl'):]
    prefix=(B/'tenth/Compact.cs.txt').read_text(encoding='utf-8-sig')
    s=s[:cut].replace(', Row = 32 * 64','')+prefix+project
    s=s.replace('float* previous, float* dst, int start, int end)','float* previous, float* dst, int start, int end, int pitch)')
    s=s.replace('float* q = previous + o * 24;', 'int prior = start == 16 ? 120 : Side;\n                float* q = previous + o * prior;')
    for j in range(3,12):
        s=s.replace(f'Avx.LoadVector256(q + {j*8})', f'Avx.LoadVector256(q + {j//3} * prior + {8*(j%3)})')
    s=s.replace('int offset = start * 32; offset < end * 32; offset += 32','int offset = 0; offset < (end - start) * pitch; offset += pitch')
    s=s.replace(' + offset + 3;', ' + offset;')
    from buffers import vary
    return vary(s,k)

def micro(keys,verify=False):
    p=ROOT/('layer-check' if verify else 'layer')
    p.mkdir(exist_ok=True)
    (p/'Layer.csproj').write_text('''<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup>
    <TargetFramework>net11.0</TargetFramework><AllowUnsafeBlocks>true</AllowUnsafeBlocks>
    <ImplicitUsings>enable</ImplicitUsings><OutputType>Exe</OutputType>
    </PropertyGroup></Project>''')
    shutil.copyfile(base/'Tile24.cs.txt',p/'Tile24.cs')
    cases=''
    for k in keys:
        name='Head_'+k.replace('-','_')
        (p/(k+'.cs')).write_text(generate(k).replace('Sliding',name))
        cases+=f'    ("{k}", new {name}(weights,biases).Run),\n'
    s=(B/'tenth/Layer.cs.txt').read_text(encoding='utf-8-sig').replace('// LIST',cases)
    if verify:
        s=s[:s.index('Console.WriteLine("stripe,')] + s[s.index('delegate void Apply'):]
    (p/'Program.cs').write_text(s)
    subprocess.run(['dotnet','build',p,'-c','Release','-p:NuGetAudit=false'],check=True)
    result=subprocess.check_output(['dotnet',p/'bin/Release/net11.0/Layer.dll'],env={**os.environ,'DOTNET_TieredCompilation':'0','DOTNET_ReadyToRun':'0'})
    if verify:
        print('Verified all seven stripe sizes against baseline:',keys)
        return
    rows=list(csv.DictReader(result.decode().splitlines()))
    save('layer',rows)
    for n in ('160','16','8'):
        for k in keys:
            print(n,k,median(float(x['ms']) for x in rows if x['stripe']==n and x['variant']==k))

def make(k):
    p=restore(k)
    (p/tiny/'Sliding.cs').write_text(generate(k))
    build(k,p)
if __name__=='__main__':
    if sys.argv[1]=='micro':micro(['base']+sys.argv[2:])
    elif sys.argv[1]=='verify':micro(['base','direct-scalar','final'],True)
    elif sys.argv[1]=='screen':
        run('parity','rctw','direct',2,0,4,True)
        matrix('screen',[(k,w,4) for w in (1,4) for k in ('base','direct','direct-scalar')],('rctw',),2)
    else:
        for k in sys.argv[1:]:make(k)
