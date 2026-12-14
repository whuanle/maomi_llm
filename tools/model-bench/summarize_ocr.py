"""Validate and summarize the native OCR sweep; no external inference runtime."""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path


def summarize(root):
    build = json.loads((root / 'build.json').read_text('utf-8-sig'))
    build_time = datetime.fromisoformat(build['timestamp'])
    rows = []
    for mode in ('scalar', 'auto'):
        for threads in (1, 2, 4):
            for sessions in (1, 2):
                path = root / f'ocr-{mode}-t{threads}-s{sessions}.json'
                row = json.loads(path.read_text('utf-8-sig'))
                if datetime.fromisoformat(row['timestampUtc']) < build_time:
                    raise ValueError(f'Stale result from an earlier sweep: {path}')
                expected = row['iterationsPerSession'] * sessions
                if row['samples'] != expected or len(row['latenciesMs']) != expected:
                    raise ValueError(f'Incomplete timing samples: {path}')
                for name in ('reservedAfterDispose', 'activeSessionsAfterDispose', 'activeComputeAfterDispose'):
                    if row[name] != 0:
                        raise ValueError(f'Nonzero cleanup {name}: {path}')
                if row['cpuHighWater'] > min(threads, sessions):
                    raise ValueError(f'Exceeded CPU concurrency budget: {path}')
                for field, percentile in [('p50Ms', .5), ('p95Ms', .95), ('p99Ms', .99)]:
                    actual = sorted(row['latenciesMs'])[math.ceil(expected * percentile) - 1]
                    if not math.isclose(actual, row[field], rel_tol=1e-12):
                        raise ValueError(f'Incorrect percentile {field}: {path}')
                if not math.isclose(row['throughputPerSecond'], expected / row['elapsedSeconds']):
                    raise ValueError(f'Incorrect throughput: {path}')
                full = threads == sessions == 1
                if (row['qualityCases'], row['edits'], row['truthCharacters'], row['exact']) != ((12, 6, 112, 8) if full else (1, 0, 6, 1)):
                    raise ValueError(f'Frozen quality drift: {path}')
                rows.append(row)
    if len({r['modelSha256'] for r in rows}) != 1 or len({r['manifestSha256'] for r in rows}) != 1:
        raise ValueError('Model or evaluation data changed during sweep')
    compatibility = json.loads((root / 'compatibility.json').read_text('utf-8-sig'))
    for result in compatibility['results']:
        if result['assetStatus'] != 'verified':
            raise ValueError(f"Invalid source assets: {result['id']}")
        if result['status'] != 'Supported' and (result['loadMs'] is not None or result['firstInferenceMs'] is not None):
            raise ValueError('Unsupported source has fabricated inference metrics')
    native = json.loads((root / 'native-compatibility.json').read_text('utf-8-sig'))['results'][0]['attempts']
    if sum(r['loadAndRunSucceeded'] for r in native) != 1 or len(native) != 3:
        raise ValueError('Unexpected native OCR capability matrix')
    if any(r['reservedAfterDispose'] != 0 for r in native):
        raise ValueError('Native compatibility attempt leaked a reservation')
    lines = [
        '# Native OCR benchmark sweep', '',
        f"Model SHA-256: `{rows[0]['modelSha256']}`. Twelve fresh processes; "
        'CPU scalar graph math in both dispatch modes. Fixed input is line-0 Gray8.', '',
        '| Mode | CPU limit | Sessions | Samples | Load ms | First ms | p50 ms | p95 ms | p99 ms | Lines/s | Controlled MiB | Peak RSS MiB |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'
    ]
    for r in rows:
        lines.append(f"| {r['requestedMode']} | {r['threads']} | {r['sessions']} | {r['samples']} | "
                     f"{r['loadMs']:.2f} | {r['firstInferenceMs']:.2f} | {r['p50Ms']:.2f} | "
                     f"{r['p95Ms']:.2f} | {r['p99Ms']:.2f} | {r['throughputPerSecond']:.3f} | "
                     f"{r['controlledHighWaterBytes']/2**20:.2f} | {r['peakWorkingSetBytes']/2**20:.2f} |")
    lines += ['', 'All model/session/compute ledgers return to zero. Full quality runs (scalar/auto, CPU=1, '
              'sessions=1) each cover six lines in Gray8/RGB24: 6 edits / 112 format-counted truth characters '
              '(CER 5.357%), 8/12 exact. These are six independent texts: 3/56 edits and 4/6 exact. Other rows '
              'check only the timed line; they do not add independent quality data.', '',
              'The process-cold first Run follows file hashing and model load, so OS cache is warm. '
              'Short-run p95/p99 are descriptive order statistics; repeat longer runs for stable tails. '
              'This is a shared development workstation; concurrent system activity can affect timings. '
              'The CPU limit controls simultaneous requests; there is no intra-graph threading or OCR SIMD acceleration.', '',
              'Original community checkpoints: ' + ', '.join(f"`{r['id']}` ({r['status']})" for r in compatibility['results']) + '.', '',
              'Native recognition loads and runs; native detector 320/640 profiles remain explicitly rejected. '
              'Source checkpoints need compatible containers and model-specific implementations; no Python/ORT results '
              'are reported as Maomi performance.', '']
    return '\n'.join(lines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, default=Path('artifacts/ocr-runtime-validation'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    summary = summarize(args.results)
    output = args.output or args.results / 'summary.md'
    output.write_text(summary, encoding='utf-8')
    print(summary)
