"""Fresh isolated NuGet public consumer, with expanded DLL vs nupkg payload identities."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from xml.sax.saxutils import escape
import zipfile

parser=argparse.ArgumentParser()
parser.add_argument('--packages',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--version',required=True)
parser.add_argument('--models',type=Path,default=Path('G:/models/maomi-bench'))
parser.add_argument('--reference',type=Path,required=True)
args=parser.parse_args()
root=Path(__file__).parents[2].resolve();output=args.output.resolve()
if not output.is_relative_to(root/'artifacts'):raise ValueError('Evidence must be in workspace artifacts')
output.mkdir(parents=True,exist_ok=False)
cache=output/'nuget-cache';consumer=output/'consumer';consumer.mkdir()
source=root/'tests/Maomi.LLM.Embedding.Community.Tests'
families=['MultilingualMiniLM','MpNet','MultilingualE5','Nomic','Granite']
project=consumer/'Community.NuGet.Consumer.csproj'
project.write_text('<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType><TargetFramework>net11.0</TargetFramework><Nullable>enable</Nullable><ImplicitUsings>enable</ImplicitUsings><IsAotCompatible>true</IsAotCompatible><TreatWarningsAsErrors>true</TreatWarningsAsErrors></PropertyGroup><ItemGroup>'+''.join(f'<PackageReference Include="Maomi.LLM.Runtime.Embedding.{name}" Version="[{escape(args.version)}]"/>' for name in families)+''.join(f'<Compile Include="{escape(str(file))}" Link="{escape(file.name)}"/>' for file in source.glob('*.cs'))+'</ItemGroup></Project>',encoding='utf8')
(consumer/'NuGet.Config').write_text('<configuration><packageSources><clear/><add key="qualified-local" value="'+escape(str(args.packages.resolve()))+'"/><add key="official" value="https://api.nuget.org/v3/index.json"/></packageSources></configuration>',encoding='utf8')
env=os.environ.copy();env['NUGET_PACKAGES']=str(cache)
def run(command,log):
    with (output/log).open('w',encoding='utf8') as f:subprocess.run(command,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
run(['dotnet','build',str(project),'-c','Release','--artifacts-path',str(output/'build'),'-p:NuGetAudit=false'],'build.log')
receipt=[]
for name in ['Maomi.LLM.Runtime','Maomi.LLM.Runtime.Embedding','Maomi.LLM.Runtime.Embedding.Encoders']+['Maomi.LLM.Runtime.Embedding.'+n for n in families]:
    package=args.packages/(name+'.'+args.version+'.nupkg')
    with zipfile.ZipFile(package) as z:
        payload=z.read('lib/net11.0/'+name+'.dll')
    binary=output/'build/bin/Community.NuGet.Consumer/release'/(name+'.dll')
    if binary.read_bytes()!=payload:raise ValueError('Consumer DLL does not match nupkg: '+name)
    receipt.append(dict(id=name,version=args.version,packageSha256=hashlib.sha256(package.read_bytes()).hexdigest(),dllSha256=hashlib.sha256(payload).hexdigest()))
(output/'payload-identities.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
run(['dotnet',str(output/'build/bin/Community.NuGet.Consumer/release/Community.NuGet.Consumer.dll'),'--root',str(args.models.resolve()),'--reference',str(args.reference.resolve()),'--json',str(output/'quality.json'),'--suite','all','--mode','auto'],'consumer.log')
print('PASS fresh local NuGet: public APIs, pinned dependency versions, eight package payload identities; no project references')
