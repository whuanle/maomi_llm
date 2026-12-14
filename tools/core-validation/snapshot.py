"""Explicit Core validation input inventory/archive; never walks model modules or broad tools."""
import argparse,hashlib,json,pathlib,tarfile
ROOT=pathlib.Path(__file__).resolve().parents[2]
def digest(path):
 b=path.read_bytes();return {'path':path.relative_to(ROOT).as_posix(),'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()}
def inputs():
 result=[ROOT/'global.json',ROOT/'Directory.Build.props']
 for directory in ['src/Maomi.LLM.Runtime','tests/Maomi.LLM.CoreOnly.Tests','tools/Maomi.LLM.CoreSoak','tools/core-validation']:
  for path in (ROOT/directory).rglob('*'):
   if path.is_file() and not {'bin','obj','__pycache__'}.intersection(path.relative_to(ROOT/directory).parts) and path.suffix in ['.cs','.csproj','.md','.py','.sh']:result.append(path)
 import xml.etree.ElementTree as ET
 for compile in ET.parse(ROOT/'tests/Maomi.LLM.CoreOnly.Tests/Maomi.LLM.CoreOnly.Tests.csproj').iter('Compile'):
  p=(ROOT/'tests/Maomi.LLM.CoreOnly.Tests'/compile.attrib['Include']).resolve()
  if not p.is_relative_to(ROOT/'tests/Maomi.LLM.Runtime.Tests'):raise RuntimeError('Unexpected linked source')
  result.append(p)
 for directory in ['gguf','scalar']:
  result += [p for p in (ROOT/'tests/fixtures'/directory).iterdir() if p.is_file()]
 for filename in ['maomi-jev-reference.gguf','SOURCE.md','manifest.json']:
  p=ROOT/'tests/fixtures/jev'/filename
  if p.exists():result.append(p)
 return sorted(set(result),key=lambda p:p.relative_to(ROOT).as_posix())
def main():
 parser=argparse.ArgumentParser();parser.add_argument('action',choices=['create','verify']);parser.add_argument('--manifest',required=True);parser.add_argument('--archive');parser.add_argument('--root');args=parser.parse_args()
 if args.action=='create':
  records=[digest(p) for p in inputs()];manifest={'schema':1,'scope':'Core production, audited linked tests, public synthetic soak, resource launchers, compiler config, required fixture provenance','files':records}
  pathlib.Path(args.manifest).write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
  if args.archive:
   with tarfile.open(args.archive,'w:gz') as tar:
    for item in records:tar.add(ROOT/item['path'],arcname=item['path'],recursive=False)
    tar.add(args.manifest,arcname='snapshot-manifest.json',recursive=False)
  print(json.dumps({'files':len(records),'bytes':sum(x['bytes'] for x in records),'manifest_sha256':hashlib.sha256(pathlib.Path(args.manifest).read_bytes()).hexdigest()}))
 else:
  root=pathlib.Path(args.root or ROOT);manifest=json.loads(pathlib.Path(args.manifest).read_text());bad=[]
  for item in manifest['files']:
   p=root/item['path'];b=p.read_bytes()
   if len(b)!=item['bytes'] or hashlib.sha256(b).hexdigest()!=item['sha256']:bad.append(item['path'])
  if bad:raise RuntimeError('Snapshot drift: '+repr(bad))
  print(json.dumps({'verified':len(manifest['files']),'drift':0}))
if __name__=='__main__':main()
