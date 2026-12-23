"""Run paired, shuffled, isolated image benchmarks and save the individual measurements."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import time

import psutil

SEED = 20261223
HERE = Path(__file__).resolve().parent
EXE = 'Maomi.LLM.Image.Benchmarks.exe' if os.name == 'nt' else 'Maomi.LLM.Image.Benchmarks'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_samples(path, files):
    path.write_text(''.join(f"{f['sha256']}\t{f['path']}\t{f['width']*f['height']}\n"
                            for f in files), encoding='utf8')


def configure(profile):
    if profile == 'image-round2':
        pin = 'pin-' if os.name == 'nt' else ''

        def paired(*stages):
            return [f'{build}:{pin}{stage}' for stage in stages for build in ('base', 'opt')]

        return [('pixels', 1, size, paired('rgb', 'rgba')) for size in (224, 320, 640)] + [
            ('pixels', 1, 640, paired('convert', 'bilinear', 'letterbox')),
            ('photo', 4, 640, paired('full'))]
    if profile == 'tune':
        return [('tune', 1, 640, ['base:yolo', 'opt:yolo', 'base:rgb', 'opt:rgb', 'base:split',
                                 'opt:split', 'opt:full', 'opt:native', 'opt:planar', 'opencv', 'opencv-full', 'opencv-reuse', 'vips', 'ref:imagesharp'])]
    if profile == 'linux':
        return [('photo', 4, 640, ['base:full', 'opt:full', 'base:yolo-full', 'opt:yolo-full',
                                   'opt:turbo', 'opt:skia', 'opt:native', 'opt:planar']),
                ('pixels', 1, 640, ['base:rgb', 'opt:rgb', 'base:yolo', 'opt:yolo']),
                ('large', 1, 640, ['base:rgba', 'opt:rgba', 'base:rgb', 'opt:rgb'])]
    if profile == 'hybrid':
        return [('photo', n, 640, ['opt:yolo-full', 'opt:pin-yolo-full']) for n in (1, 4, 8)] + [
            ('photo', 8, 640, ['opt:full', 'opt:pin-full'])]
    if profile == 'operations':
        return [('pixels', 1, 640, ['base:nearest', 'opt:nearest', 'cv-nearest', 'base:convert',
                                    'opt:convert', 'cv-convert', 'base:gray', 'opt:gray', 'cv-gray']),
                ('photo', 4, 640, ['base:yolo-full', 'opt:yolo-full', 'base:full', 'opt:full'])]
    if profile == 'cores':
        return [('photo', n, 640, ['opt:full', 'opt:yolo-full']) for n in (1, 4, 8)]
    if profile == 'stages':
        return [('pixels', 1, size, ['base:rgb', 'opt:rgb', 'opt:rgba', 'base:split', 'opt:split',
                                     'base:yolo', 'opt:yolo']) for size in (224, 320, 640)] + [
            ('pixels', 1, 640, ['opt:nearest', 'opt:bilinear', 'opt:convert', 'opt:crop', 'opt:gray',
                                'base:to-nchw', 'opt:to-nchw', 'opt:letterbox', 'opt:bgr', 'opt:bgra',
                                'cv-nearest', 'cv-bilinear', 'cv-area', 'cv-convert', 'cv-gray', 'cv-crop',
                                'cv-to-nchw', 'cv-letterbox']),
            ('oriented', 1, 640, ['base:skia', 'opt:skia']),
            ('hd', 1, 640, ['base:yolo', 'opt:yolo']),
            ('mixed', 4, 640, ['base:skia', 'opt:skia', 'base:full', 'opt:full', 'opt:scaled']),
            ('large', 1, 640, ['base:rgba', 'opt:rgba', 'base:rgb', 'opt:rgb'])]
    if profile == 'compare':
        return [('photo', 4, 640, ['opt:turbo', 'opt:native', 'opt:planar', 'opt:skia', 'opencv', 'vips', 'ref:imagesharp',
                                   'opt:owned', 'opt:file', 'opt:memory-stream',
                                   'base:full', 'opt:full', 'opt:skia-full', 'opt:stream',
                                   'base:yolo-full', 'opt:yolo-full', 'opencv-full', 'opencv-reuse'])]
    if profile == 'concurrency':
        return [('photo', n, 640, ['opt:full', 'opt:yolo-full']) for n in (1, 2, 4, 8, 16, 32)]
    return configure('compare') + configure('concurrency') + configure('stages')


def invoke(item, data, listing, root, result):
    spec = item['case']
    if ':' in spec:
        binary, stage = spec.split(':')
        command = [root / binary / EXE, '--vision', listing, stage]
    else:
        command = [sys.executable, HERE / 'native_raster.py', root, listing, spec]
    command.extend([str(item['workers']), str(item['size']), result])
    before = time.perf_counter()
    proc = subprocess.run(command, text=True, capture_output=True)
    if proc.returncode:
        raise RuntimeError(f'{command} failed with {proc.returncode}: {proc.stderr}\n{proc.stdout}')
    metrics, = csv.DictReader(proc.stdout.splitlines())
    if proc.stderr:
        result.with_suffix('.log').write_text(proc.stderr, encoding='utf8')
    rows = list(csv.DictReader(result.read_text(encoding='utf8').splitlines()))
    if [r['sha256'] for r in rows] != [f['sha256'] for f in data]:
        raise ValueError(f'incomplete sample order: {result}')
    times = sorted(float(r['latency_ms']) for r in rows)
    elapsed_ms = float(metrics['elapsed_ms'])
    pixels = sum(r['width'] * r['height'] for r in data)
    metrics.update(item, samples=len(rows), fps=1000 * len(rows) / elapsed_ms,
                   ms_per_megapixel=1e6 * elapsed_ms / pixels,
                   allocated_per_image=float(metrics['bytes']) / len(rows) if metrics['bytes'] else None,
                   total_process_seconds=time.perf_counter()-before,
                   **{f'p{n}': times[math.ceil(len(times) * n / 100)-1] for n in (50, 95, 99)})
    return metrics


def run(args):
    root = args.root.resolve()
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf8'))
    tune = [x for x in manifest['files'] if x['group'] == 'tune']
    photos = [x for x in manifest['files'] if x['group'] == 'photo']
    mixed = [x for x in manifest['files'] if x['group'] == 'mixed']
    groups = dict(photo=photos[:args.count], pixels=photos[:min(args.count, 512)], mixed=mixed,
                  large=[x for x in mixed if x['format'] == 'JPEG' and 1280 <= x['width'] <= 3840
                         and x['orientation'] == 1 and x['height'] in (720, 1080, 1440, 2160)],
                  oriented=[x for x in mixed if x['orientation'] != 1],
                  tune=tune[16:])
    groups['hd'] = [x for x in groups['large'] if x['width'] <= 2560]
    if args.cpus != 'all':
        psutil.Process().cpu_affinity([int(x) for x in args.cpus.split(',')])
    os.environ.update(VIPS_CONCURRENCY='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                      MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    out = root / args.name
    out.mkdir(exist_ok=True)
    build_ids = {str(p.relative_to(root)): digest(p) for b in ('base', 'opt', 'ref')
                 for p in (root / b).glob('*.dll') if p.name.startswith(('Maomi.', 'lib', 'SixLabors.', 'turbo'))}
    environment = dict(cpus=psutil.Process().cpu_affinity(), os=platform.platform(),
                       cpu=platform.processor(), physical=psutil.cpu_count(False), logical=psutil.cpu_count(),
                       ram=psutil.virtual_memory().total, python=platform.python_version(), builds=build_ids,
                       sources={p.name: digest(p) for pattern in ('*.cs', '*.py') for p in HERE.glob(pattern)},
                       manifest=digest(root / 'manifest.json'), seed=SEED, profile=args.profile,
                       count=args.count, repetitions=args.rounds)
    for key in ('DOTNET_EnableAVX2', 'DOTNET_EnableAVX512', 'DOTNET_TieredCompilation', 'DOTNET_EnableHWIntrinsic'):
        environment[key] = os.environ.get(key)
    meta = out / 'environment.json'
    if meta.exists() and json.loads(meta.read_text()) != environment:
        raise ValueError('Use a new --name when the input, build, environment or profile changes.')
    meta.write_text(json.dumps(environment, indent=2))
    seen = set()
    for iteration in range(1, args.rounds + 1):
        for group, workers, size, cases in configure(args.profile):
            files = groups[group].copy()
            random.Random(SEED + iteration).shuffle(files)
            listing = out / f'{group}-{iteration}.tsv'
            write_samples(listing, files)
            write_samples(Path(str(listing)+'.warm'), tune[:16])
            for spec in (cases if iteration % 2 else cases[::-1]):
                stem = f'{group}-{workers}-{size}-{spec.replace(":", "-")}-{iteration}'
                if stem in seen:
                    continue
                seen.add(stem)
                record = out / f'{stem}.json'
                if record.exists():
                    continue
                item = dict(group=group, workers=workers, size=size, case=spec, repeat=iteration)
                metrics = invoke(item, files, listing, root, out / f'{stem}.csv')
                record.write_text(json.dumps(metrics, indent=2))
                print(f"{stem}: {metrics['fps']:.1f} images/s", flush=True)
    if args.profile == 'image-round2':
        for name in seen:
            if '-base-' in name:
                original = out / f'{name}.csv'
                candidate = out / f'{name.replace("-base-", "-opt-")}.csv'
                if read_checksums(original) != read_checksums(candidate):
                    raise ValueError(f'Per-image checksum mismatch: {candidate}')
    summarize(out)


def read_checksums(path):
    with path.open(encoding='utf8', newline='') as handle:
        return [(row['sha256'], row['checksum']) for row in csv.DictReader(handle)]


def summarize(out):
    rows = [json.loads(p.read_text()) for p in sorted(out.glob('*.json')) if p.stem != 'environment']
    with (out / 'runs.csv').open('w', newline='', encoding='utf8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    keys = ('group', 'case', 'workers', 'size')
    values = ('fps', 'p50', 'p95', 'p99', 'ms_per_megapixel', 'elapsed_ms', 'cpu_ms', 'peak_bytes',
              'allocated_per_image', 'gen0', 'gen1', 'gen2', 'first_ms', 'warmup_ms')
    with (out / 'summary.csv').open('w', newline='', encoding='utf8') as handle:
        writer = csv.writer(handle)
        writer.writerow([*keys, 'rounds', 'min_fps', 'max_fps', *values])
        for key in sorted(set(tuple(row[k] for k in keys) for row in rows)):
            group = [row for row in rows if tuple(row[k] for k in keys) == key]
            speeds = [row['fps'] for row in group]
            writer.writerow([*key, len(group), min(speeds), max(speeds),
                             *[statistics.median(float(row[k]) for row in group)
                               if group[0][k] not in ('', None) else '' for k in values]])


def verify(args):
    root = args.root.resolve()
    samples = json.loads((root / 'manifest.json').read_text(encoding='utf8'))['files']
    if args.profile == 'image-round2':
        if args.cpus != 'all':
            psutil.Process().cpu_affinity([int(x) for x in args.cpus.split(',')])
        listing = root / 'parity.tsv'
        photos = [item for item in samples if item['group'] == 'photo'][:512]
        mixed = [item for item in samples if item['group'] == 'mixed']
        write_samples(listing, photos + mixed)
        for size in (224, 320, 640):
            for version in ('base', 'opt'):
                subprocess.run([root / version / EXE, '--vision', listing, 'verify', '1', str(size),
                                root / f'parity-{version}-{size}.csv'], check=True)
            if digest(root / f'parity-base-{size}.csv') != digest(root / f'parity-opt-{size}.csv'):
                raise ValueError(f'Image regression at {size}, inspect parity CSVs.')
        return
    listing = root / 'all.tsv'
    write_samples(listing, samples)
    for stage, label in [('verify', 'verification'), ('verify-operations', 'operations')]:
        for version in ('base', 'opt'):
            subprocess.run([root / version / EXE, '--vision', listing, stage, '1', '640',
                            root / f'{version}-{label}.csv'], check=True)
        if digest(root / f'base-{label}.csv') != digest(root / f'opt-{label}.csv'):
            raise ValueError(f'Image regression, inspect {label} CSVs.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['run', 'verify', 'summary'])
    parser.add_argument('root', type=Path)
    parser.add_argument('--cpus', default='0,2,4,6')
    parser.add_argument('--name', default='matrix')
    parser.add_argument('--count', type=int, default=1024)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--profile', choices=['image-round2', 'tune', 'linux', 'hybrid', 'operations', 'cores', 'stages', 'compare', 'concurrency', 'all'], default='all')
    args = parser.parse_args()
    if args.command == 'run':
        run(args)
    elif args.command == 'verify':
        verify(args)
    else:
        summarize(args.root / args.name)
