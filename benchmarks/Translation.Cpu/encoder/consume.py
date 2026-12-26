"""Pack locally and run a standalone PackageReference consumer across supported frameworks."""
from pathlib import Path
import argparse
import os
import subprocess
import tempfile

here = Path(__file__).resolve().parent
root = here.parents[2]
parser = argparse.ArgumentParser()
parser.add_argument('work', type=Path)
parser.add_argument('models', type=Path)
parser.add_argument('--batch-m2m', action='store_true')
args = parser.parse_args()
args.work.mkdir(parents=True, exist_ok=True)
work = Path(tempfile.mkdtemp(prefix='consumer-', dir=args.work.resolve()))
feed = work / 'feed'
feed.mkdir()
version = '0.1.5-encodercheck'
env = dict(os.environ, NUGET_PACKAGES=str(work / 'packages'))
for suffix in ('', '.Translation.Marian', '.Translation.M2M100'):
    project = root / 'src' / ('Maomi.LLM.Runtime' + suffix)
    subprocess.run(['dotnet', 'pack', str(project), '-c', 'Release', '--artifacts-path', str(work / 'build'),
                    '-o', str(feed), f'-p:MaomiPackageVersion={version}', '-p:NuGetAudit=false', '-v:q'],
                   check=True, cwd=root)
csproj = work / 'Check.csproj'
csproj.write_text(f"""<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFrameworks>net8.0;net9.0;net10.0;net11.0</TargetFrameworks>
    <ImplicitUsings>enable</ImplicitUsings>
    <Nullable>enable</Nullable>
    <EnableDefaultCompileItems>false</EnableDefaultCompileItems>
    <UseAppHost>false</UseAppHost>
  </PropertyGroup>
  <ItemGroup>
    <Compile Include="Program.cs" />
    <PackageReference Include="Maomi.LLM.Runtime.Translation.Marian" Version="[{version}]" />
    <PackageReference Include="Maomi.LLM.Runtime.Translation.M2M100" Version="[{version}]" />
  </ItemGroup>
</Project>
""", encoding='utf-8')
(work / 'Program.cs').write_text((here / 'Consumer.cs.in').read_text(encoding='utf-8'), encoding='utf-8')
cache = subprocess.check_output(['dotnet', 'nuget', 'locals', 'global-packages', '--list'],
                                text=True).strip().split(': ', 1)[1]
subprocess.run(['dotnet', 'build', str(csproj), '-c', 'Release', '--source', str(feed), '--source', cache,
                '-p:NuGetAudit=false', '-v:q'], cwd=work, env=env, check=True)
for framework in ('net8.0', 'net9.0', 'net10.0', 'net11.0'):
    command = ['dotnet', str(work / 'bin' / 'Release' / framework / 'Check.dll'), str(args.models.resolve())]
    if args.batch_m2m:
        command.append('--batch-m2m')
    options = ['--lifecycle'] if framework == 'net11.0' else []
    subprocess.run(command + options, cwd=work, env=env, check=True)
    if framework == 'net11.0':
        subprocess.run(command + ['--no-fma'], cwd=work, env=env, check=True)
        subprocess.run(command + ['--no-avx2'], cwd=work, env=dict(env, DOTNET_EnableAVX2='0'), check=True)
