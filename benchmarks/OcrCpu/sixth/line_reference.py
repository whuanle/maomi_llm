"""Generate the single-call .NET reference host using the measured LibTorch/OV adapters."""
from pathlib import Path
import shutil,subprocess
here=Path(__file__).parent
bridge=Path('G:/ocr-six/bridge')
host=Path('G:/ocr-six/refline')
src=host/'src'
out=host/'bin'
src.mkdir(exist_ok=True,parents=True)
for file in (bridge/'host-src').glob('*.cs'):
    if file.name!='Program.cs':shutil.copyfile(file,src/file.name)
proj=(bridge/'host-src/Host.csproj').read_text().replace('Sdk="Microsoft.NET.Sdk"','Sdk="Microsoft.NET.Sdk.Web"')
(src/'LineReference.csproj').write_text(proj)
program=(here/'LineHost/Program.cs').read_text().replace('using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4.Fp32;','')
program=program.replace('using var reader = PpOcrV4Fp32Runtime.Load(args[0]);','''using var networks = new Networks(args[2],1,1);
var chars = JsonSerializer.Deserialize<string[]>(File.ReadAllBytes(Path.Combine(Path.GetDirectoryName(args[0])!,"ctc-characters.json")))!;
var reader = new Reader(networks.Load(args[0],[1,3,48,320],[1,40,6625]).Single(),chars);''')
assert 'PpOcrV4Fp32Runtime' not in program
(src/'Program.cs').write_text('global using SessionOptions = Microsoft.ML.OnnxRuntime.SessionOptions;\n'+program)
subprocess.run(['dotnet','build',src,'-c','Release','-o',out,'-p:NuGetAudit=false'],check=True)
for file in (bridge/'bin').glob('*.dll'):
    if file.name!='Host.dll':shutil.copy2(file,out/file.name)
for file in Path('artifacts/ocr-cpu/reference/host').glob('*.dll'):
    if not (out/file.name).exists():shutil.copy2(file,out/file.name)
