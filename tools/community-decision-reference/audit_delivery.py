"""Bind local delivery archives, actual consumer inputs, executable stages and immutable model assets."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import zipfile

ap = argparse.ArgumentParser()
ap.add_argument('--root', type=Path, required=True)
args = ap.parse_args()
root = args.root.resolve()
repo = Path(__file__).resolve().parents[2]
feed = root / 'delivery-v9-packages'
version = '0.2.0-alpha.20261209.1a259a1.9'

def sha(path):
    before = path.stat()
    with path.open('rb') as stream:
        value = hashlib.file_digest(stream, 'sha256').hexdigest()
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError('File changed during audit: ' + str(path))
    return value

def info(path):
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha(path)}

assets = []
for name, digest in {
    'jevos-v4/jevos-v4-q8_0.gguf': '7fbb74c20533447d9d01a6642315badf112229551eb48192ff7047e64e5cc76c',
    'jevos-v5/jevos-v5-q8_0.gguf': 'f20f77d2d49c8863fe23a04c1bd237139182bdc97bd2dfc2275f48ad5e4091fa',
    'verdict-small/model.safetensors': '4643c01c30c43c4ee8e1772c3b2c80d82132c96f1fefb2c4b81d96d06809da22',
    'verdict-small/verdict-small-maomi-f32.gguf': '31bf2d76a83f93dbe6cc207681917474cdeb93279f910e3b1f3efe96afee63a5',
    'watt-flash-0.1/model.safetensors': '099e611bd27c9542732b89be47bcace54964c00d9c7161ebccb061648c9780bf',
    'watt-flash-0.1/watt-flash-0.1-maomi-f32.gguf': 'f4ab898225859f1b57af2d830f7b388b9522ca309ac007267054d7669c0f38d6',
}.items():
    row = info(Path('G:/models/maomi-bench') / name)
    if row['sha256'] != digest: raise RuntimeError('Pinned model bytes changed: ' + name)
    assets.append(row)

consumer_dirs = {
    'qualification-jit': root / 'package9-jit-build/bin/Maomi.LLM.CommunityDecision.PackageConsumer/release',
    'qualification-aot-input': root / 'package9-aot-build/bin/Maomi.LLM.CommunityDecision.PackageConsumer/release_win-x64',
    'v4-jit': root / 'package9-v4-consumer/jit-build/bin/Maomi.LLM.JevOS.Inference.PackageConsumer/release',
    'v4-aot-input': root / 'package9-v4-consumer/aot-build/bin/Maomi.LLM.JevOS.Inference.PackageConsumer/release_win-x64',
    'benchmark-jit': root / 'benchmark9-jit-build/bin/Maomi.LLM.CommunityDecision.PackageConsumer/release',
    'benchmark-aot-input': root / 'benchmark9-aot-build/bin/Maomi.LLM.CommunityDecision.PackageConsumer/release_win-x64',
}
packages = []
binding_count = 0
for path in sorted(feed.glob('*.nupkg')):
    with zipfile.ZipFile(path) as archive:
        spec = ET.fromstring(archive.read(next(n for n in archive.namelist() if n.endswith('.nuspec'))))
        ns = {'n': spec.tag.split('}')[0].removeprefix('{')}
        metadata = spec.find('n:metadata', ns)
        package_id = metadata.find('n:id', ns).text
        actual_version = metadata.find('n:version', ns).text
        if actual_version != version: raise RuntimeError('Wrong package version: ' + package_id)
        dependencies = [{'id': d.attrib['id'], 'version': d.attrib['version']} for d in spec.findall('.//n:dependency', ns)]
        if any(d['version'] != '[' + version + ']' for d in dependencies): raise RuntimeError('Unpinned dependency')
        dll_name = package_id + '.dll'
        payload = archive.read('lib/net10.0/' + dll_name)
        dll_sha = hashlib.sha256(payload).hexdigest()
        bindings = []
        builder = root / 'delivery-v9-packages-build/bin' / package_id / 'release' / dll_name
        if not builder.exists() or sha(builder) != dll_sha: raise RuntimeError('Pack builder DLL mismatch: ' + package_id)
        bindings.append({'stage': 'pack-builder', **info(builder)}); binding_count += 1
        for stage, directory in consumer_dirs.items():
            dll = directory / dll_name
            if dll.exists():
                row = info(dll)
                if row['sha256'] != dll_sha: raise RuntimeError('Package/consumer mismatch: ' + str(dll))
                bindings.append({'stage': stage, **row}); binding_count += 1
        notices = []
        source_id = 'Maomi.LLM.Runtime.Jev.JevOS' if package_id.endswith('.V5') else package_id
        for entry in archive.namelist():
            if entry.startswith('Notices/') and not entry.endswith('/'):
                data = archive.read(entry)
                original = repo / 'src' / source_id / 'Notices' / Path(entry).name
                if not original.exists() or data != original.read_bytes(): raise RuntimeError('Notice bytes changed: ' + entry)
                notices.append({'entry': entry, 'sha256': hashlib.sha256(data).hexdigest(), 'source': str(original)})
        packages.append({**info(path), 'id': package_id, 'version': version, 'dependencies': dependencies,
                         'dllSha256': dll_sha, 'bindings': bindings, 'notices': notices})
if len(packages) != 6: raise RuntimeError('Expected six decision delivery packages')
restore_bindings = []
for cache in [root/'consumer9/fresh-cache',root/'package9-v4-consumer/fresh-nuget']:
    for package in packages:
        package_dir = cache/package['id'].lower()/version
        if not package_dir.exists(): continue
        archive = package_dir/(package['id'].lower()+'.'+version+'.nupkg')
        metadata = json.loads((package_dir/'.nupkg.metadata').read_text(encoding='utf-8-sig'))
        if sha(archive) != package['sha256']: raise RuntimeError('Restored archive differs from feed: '+str(archive))
        if Path(metadata['source']).resolve() != feed.resolve(): raise RuntimeError('Maomi package came from another feed')
        restore_bindings.append({**info(archive),'source':metadata['source']})

stages = []
for label, binary, logs in [
    ('core-jit', 'release9-core-final-build/bin/Maomi.LLM.CoreOnly.Tests/release/Maomi.LLM.CoreOnly.Tests.dll', ['release9-core-final.log']),
    ('core-aot', 'core9-aot/Maomi.LLM.CoreOnly.Tests.exe', ['core9-aot.log']),
    ('package-jit', 'package9-jit-build/bin/Maomi.LLM.CommunityDecision.PackageConsumer/release/Maomi.LLM.CommunityDecision.PackageConsumer.dll', ['package9-jit-'+s+'.log' for s in ['tokenizer','native','edges','facades','resources','v5','extended']]),
    ('package-aot', 'package9-aot/Maomi.LLM.CommunityDecision.PackageConsumer.exe', ['package9-aot-'+s+'.log' for s in ['tokenizer','native','edges','facades','resources','v5','extended']]),
    ('cli-jit', 'cli9-jit-build/bin/Maomi.LLM.Cli/release/Maomi.LLM.Cli.dll', ['cli9-legacy-jit.log','cli9-cases.log']),
    ('cli-aot', 'cli9-aot/Maomi.LLM.Cli.exe', ['cli9-legacy-aot.log','cli9-cases.log']),
    ('v4-jit', 'package9-v4-consumer/jit-build/bin/Maomi.LLM.JevOS.Inference.PackageConsumer/release/Maomi.LLM.JevOS.Inference.PackageConsumer.dll', ['package9-v4-consumer.log']),
    ('v4-aot', 'package9-v4-consumer/aot/Maomi.LLM.JevOS.Inference.PackageConsumer.exe', ['package9-v4-consumer.log']),
    ('benchmark-jit', 'benchmark9-jit-build/bin/Maomi.LLM.CommunityDecision.PackageConsumer/release/Maomi.LLM.CommunityDecision.PackageConsumer.dll', ['benchmark9-jit.log']),
    ('benchmark-aot', 'benchmark9-aot/Maomi.LLM.CommunityDecision.PackageConsumer.exe', ['benchmark9-aot.log']),
]:
    binary_path = root / binary
    if not binary_path.exists(): continue
    evidence = []
    for name in logs:
        log = root / name
        if not log.exists(): evidence.append({'path': name, 'status': 'missing'}); continue
        lines = log.read_text(encoding='utf-8-sig', errors='replace').splitlines()
        status = 'failed' if any(line.startswith('FAIL ') for line in lines) else 'passed' if lines and ('PASS' in lines[-1] or re.search(r'failed: 0$',lines[-1])) else 'running-or-incomplete'
        evidence.append({**info(log), 'status': status, 'lastLine': lines[-1] if lines else ''})
    stages.append({'stage': label, 'binary': info(binary_path), 'logs': evidence})

source_files = [repo / 'Directory.Build.props', repo / 'Directory.Build.targets', repo / 'Maomi.LLM.slnx']
for folder in ['Maomi.LLM.Runtime','Maomi.LLM.Runtime.Decision.Common','Maomi.LLM.Runtime.Decision.VerdictSmall','Maomi.LLM.Runtime.Decision.WattFlash','Maomi.LLM.Runtime.Jev.JevOS','Maomi.LLM.Runtime.Jev.JevOS.V5','Maomi.LLM.Cli']:
    source_files += [p for p in (repo/'src'/folder).rglob('*') if p.is_file() and not any(x in p.parts for x in ['bin','obj']) and p.suffix in ['.cs','.csproj','.md']]
sources = [info(p) for p in sorted(set(source_files))]
references = [info(p) for p in sorted((root / 'reference-v4').glob('*.json'))]
provenance = [info(p) for p in [root / 'independent-reference-v4-manifest.json',
                              root / 'reference_manifest_v4.py',
                              repo / 'tools/community-decision-reference/extend.py']]
result = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'version': version,
          'assets': assets, 'packages': packages, 'bindingCount': binding_count, 'stages': stages,
          'restoredArchives': restore_bindings,
          'sourceFiles': sources, 'independentReferences': references, 'referenceProvenance': provenance,
          'limit': 'Only explicitly passed logs bind qualification. Intermediate and interrupted stages are not delivery qualification. Controlled bytes are not RSS; shared-host timing is descriptive.'}
(root/'qualified-artifacts.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
print('AUDIT', len(assets), 'models;', len(packages), 'packages;', binding_count, 'exact DLL bindings;', len(stages), 'stages')
