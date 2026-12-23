"""Audit file identities and independent runs, then export quality and size breakdowns."""
import argparse
from collections import defaultdict
import csv
import json
from math import log10
from pathlib import Path
from statistics import mean, median


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', encoding='utf8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def verify_pixels(root, manifest, output):
    def load(file):
        rows = read_csv(file)
        by_hash = {r['sha256']: r for r in rows}
        if len(rows) != len(manifest) or by_hash.keys() != manifest.keys():
            raise ValueError(f'Sample set mismatch: {file}')
        return by_hash

    expected = load(root / 'base-verification.csv')
    sources = [root / 'opt-verification.csv', *sorted((root / 'linux').glob('*-verification.csv'))]
    if (root / 'round2' / 'opt-verification.csv').exists():
        sources.append(root / 'round2' / 'opt-verification.csv')
    if (root / 'hybrid' / 'opt-verification.csv').exists():
        sources.extend([root / 'hybrid' / f'{version}-verification.csv' for version in ('base', 'opt')])
    for source in sources:
        actual = load(source)
        if expected != actual:
            first = next(k for k in expected if expected[k] != actual[k])
            raise ValueError(f'Output differs on {first} in {source}')

    operations = root / 'hybrid' / 'opt-operations.csv'
    operations_count = 0
    if operations.exists():
        original = load(operations.with_name('base-operations.csv'))
        if load(operations) != original:
            raise ValueError('Color conversion or nearest-neighbor regression')
        operations_count = len(original)
    groups = defaultdict(list)
    for item in expected.values():
        if item['scaled'] == 'True':
            groups['all'].append(item)
            groups[f"{item['width']}x{item['height']}"].append(item)
    errors = []
    for name, rows in sorted(groups.items()):
        samples = sum(int(r['scaled_count']) for r in rows)
        mae = sum(float(r['scaled_absolute']) for r in rows) / samples
        mse = sum(float(r['scaled_squared']) for r in rows) / samples
        maximum = max(float(r['scaled_max']) for r in rows)
        errors.append(dict(size=name, images=len(rows), count=samples, max_error=maximum, mae=mae,
                           psnr_db=10 * log10(255**2 / mse) if mse else 'inf',
                           ssim=mean(float(r['scaled_ssim']) for r in rows),
                           normalized_mae=mae / 255, normalized_max=maximum / 255))
    write_csv(output / 'scaled-quality.csv', errors)
    return dict(images=len(expected), operations=operations_count, yolo=sum(bool(x['yolo_sha256']) for x in expected.values()),
                turbo=sum(x['turbo'] == 'True' for x in expected.values()),
                scaled=len(groups['all']), compared=[str(p.relative_to(root)) for p in sources])


def audit(root, name, manifest, output):
    folder = root / name
    metadata = json.loads((folder / 'environment.json').read_text())
    metrics = read_csv(folder / 'runs.csv')
    checksums = {}
    measurements = defaultdict(list)
    count = 0
    for row in metrics:
        workers, size, case = row['workers'], row['size'], row['case']
        group, iteration = row['group'], row['repeat']
        stem = f"{group}-{workers}-{size}-{case.replace(':', '-')}-{iteration}"
        rows = read_csv(folder / f'{stem}.csv')
        listing = (folder / f'{group}-{iteration}.tsv').read_text(encoding='utf8')
        order = [line.split('\t')[0] for line in listing.splitlines()]
        if len(rows) != int(row['samples']) or [r['sha256'] for r in rows] != order:
            raise ValueError(f'Sample count or order differs: {stem}')
        count += len(rows)
        groups = defaultdict(list)
        for sample in rows:
            identity = sample['sha256']
            source = manifest[identity]
            stage = case.split(':')[-1].removeprefix('pin-')
            key = (stage, size, identity)
            # A timing checksum samples one value. Full correctness uses the separate SHA-256 run.
            if sample['checksum'] != checksums.setdefault(key, sample['checksum']):
                raise ValueError(f'Inconsistent checksum: {stem}, {identity}')
            if group in ('large', 'hd', 'mixed', 'oriented'):
                key = (source['width'], source['height'])
                groups[key].append(float(sample['latency_ms']))
        for dimensions, times in groups.items():
            measurements[(group, case, workers, size, *dimensions, len(times))].append(mean(times))

    sizes = []
    for key, times in sorted(measurements.items()):
        if len(times) != metadata['repetitions']:
            raise ValueError(f'Incomplete repeats: {key}')
        group, case, workers, size, width, height, samples = key
        sizes.append(dict(group=group, case=case, workers=workers, size=size, width=width,
                          height=height, samples=samples, rounds=len(times),
                          mean_service_ms=median(times), min_ms=min(times), max_ms=max(times)))
    write_csv(output / f'{folder.name}-sizes.csv', sizes)
    summaries = read_csv(folder / 'summary.csv')
    if len(summaries) * metadata['repetitions'] != len(metrics) or any(
            int(r['rounds']) != metadata['repetitions'] for r in summaries):
        raise ValueError(f'Incomplete benchmark: {name}')
    return dict(runs=len(metrics), samples=count, cases=len(summaries), cpus=metadata['cpus'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('names', nargs='*')
    parser.add_argument('--export', type=Path, help='Copy compact, platform-tagged tables beside the report')
    args = parser.parse_args()
    root = args.root
    output = root / 'analysis'
    output.mkdir(exist_ok=True)
    files = json.loads((root / 'manifest.json').read_text(encoding='utf8'))['files']
    manifest = {r['sha256']: r for r in files}
    if len(manifest) != len(files):
        raise ValueError('Duplicate sample hashes in manifest')
    results = dict(verification=verify_pixels(root, manifest, output))
    for name in args.names:
        results[name] = audit(root, name, manifest, output)
    if args.export:
        args.export.mkdir(parents=True, exist_ok=True)
        write_csv(args.export / 'summary.csv', [
            dict(matrix=name, **row) for name in args.names
            for row in read_csv(root / name / 'summary.csv')])
        write_csv(args.export / 'sizes.csv', [
            dict(matrix=name, **row) for name in args.names
            if (output / f'{Path(name).name}-sizes.csv').exists()
            for row in read_csv(output / f'{Path(name).name}-sizes.csv')])
        write_csv(args.export / 'scaled-quality.csv', read_csv(output / 'scaled-quality.csv'))
    report = json.dumps(results, indent=2)
    (output / 'audit.json').write_text(report, encoding='utf8')
    print(report)


if __name__ == '__main__':
    main()
