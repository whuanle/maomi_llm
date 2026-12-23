"""Serial Maomi + optional local PaddleOCR-VL review on fresh page-disjoint crops."""
import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

import psutil

HERE = Path(__file__).resolve().parent
B = HERE.parents[1]
sys.path.insert(0, str(B / 'sixth'))
sys.path.insert(0, str(B))
import llama
from data.score import edits

ROOT = Path('G:/ocr-seven/hybrid')
SOURCE = Path('G:/ocr-six')
MODEL = B.parents[1] / 'artifacts/ocr-cpu/models/v4.gguf'
SEED = 'seven-vl-page-20261222/'
DATASETS = ['rctw', 'total']
CTC_HASH = '746e754d7e22c53661708a8e620f1c44d6da8d4fc963dd8281271db0b12300e7'
LANG_HASH = '695d01acd352c3158440163488d1481b50104217d654d5b2f2f424da76b5a64e'
VISION_HASH = '6cefbfb0e6df8ec145da74fec066036cac1ee8dc86192025a035e6b9227fe1da'


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def select(base, count):
    # Split by page before sampling. Select exactly one crop per new page, without
    # looking at labels, predictions, confidence, image dimensions or aspect ratio.
    old = read(base / 'http.jsonl')
    pages = {x['page'] for x in old}
    hashes = {x['sha256'] for x in old}
    items = read(base / 'lines.jsonl')
    items.sort(key=lambda x: hashlib.sha256((SEED + x['id']).encode()).digest())
    selected = []
    for split, size in [('warm', 2), ('test', count)]:
        taken = 0
        for row in items:
            if row['split'] != split or row['page'] in pages or row['sha256'] in hashes:
                continue
            item = dict(row, path=str((base / row['path']).resolve()))
            if llama.sha256(Path(item['path'])) != row['sha256']:
                raise ValueError(f"Image hash mismatch for {row['id']}")
            pages.add(row['page'])
            hashes.add(row['sha256'])
            selected.append(item)
            taken += 1
            if taken == size:
                break
        if taken != size:
            raise ValueError(f'{base}: found {taken}/{size} distinct {split} pages')
    return selected


def manifest(base, records, index):
    path = base / f'input-{index}.jsonl'
    # The C# process sees no labels, and the VL server sees only encoded PNGs.
    order = sorted(records, key=lambda x: (x['split'] != 'warm',
                  hashlib.sha256(f"{SEED}{index}/{x['id']}".encode()).digest()))
    with path.open('x', encoding='utf8') as f:
        for x in order:
            print(json.dumps({k: x[k] for k in ['id', 'page', 'split', 'sha256', 'path']}), file=f)
    return path


@contextmanager
def pinned():
    driver = psutil.Process()
    original = driver.cpu_affinity()
    try:
        driver.cpu_affinity(llama.CORES)
        yield
    finally:
        driver.cpu_affinity(original)


def summarize(d, index, truth, records, dest, runtime, enabled):
    expected = [x for x in records if x['split'] == 'test']
    rows = read(dest / 'rows.jsonl')
    if [x['id'] for x in expected] != [x['id'] for x in rows]:
        raise ValueError('Wrong row order or size')
    if not math.isclose(runtime['threshold'], .8) or runtime['enabled'] != enabled:
        raise ValueError('Unexpected review settings')
    if runtime['mask'] != sum(1 << c for c in llama.CORES):
        raise ValueError('Unexpected process affinity')
    base_rows = read(dest.parent / f'baseline-{index}' / 'rows.jsonl')
    if len(base_rows) != len(rows):
        raise ValueError('Missing baseline rows')
    before = after = chars = corrected = lost = original_exact = final_exact = 0
    for row, local in zip(rows, base_rows, strict=True):
        key = row['id']
        if row['sha256'] != truth[key]['sha256'] or any(
                row[k] != local[k] for k in ['id', 'baseline', 'confidence']):
            raise ValueError('Different baseline or input: ' + key)
        check = row['review']
        if (check is not None) != (enabled and row['confidence'] < .8):
            raise ValueError('Route mismatch: ' + key)
        if row['text'] != (check['candidate'] if check and not check['error'] else row['baseline']):
            raise ValueError('Fallback mismatch: ' + key)
        target = truth[key]['text']
        chars += len(target)
        before += edits(target, row['baseline'])[0]
        after += edits(target, row['text'])[0]
        right = row['text'] == target
        was_right = row['baseline'] == target
        original_exact += was_right
        final_exact += right
        corrected += right and not was_right
        lost += was_right and not right
    requests = [x['review'] for x in rows if x['review'] is not None]
    failures = sum(x['error'] is not None for x in requests)
    warm = read(dest / 'warm.jsonl')
    issues = sum(x['review'] is not None and x['review']['error'] is not None for x in warm)
    n = len(rows)
    ms = sorted(x['ms'] for x in rows)
    result = dict(dataset=d, mode='hybrid' if enabled else 'baseline', round=index, n=n,
                  chars=chars, baseline_edits=before, edits=after, baseline_cer=100*before/chars,
                  cer=100*after/chars, baseline_exact=100*original_exact/n, exact=100*final_exact/n,
                  corrected=corrected, lost=lost, routed=len(requests), fallbacks=failures,
                  warm_fallbacks=issues, cached=sum(x['cachedTokens'] for x in requests),
                  prompt_tokens=sum(x['promptTokens'] for x in requests),
                  generated_tokens=sum(x['generatedTokens'] for x in requests),
                  wall_ms=runtime['wallMs'], rate=1000*n/runtime['wallMs'],
                  ctc_ms_sum=sum(x['ctcMs'] for x in rows), review_ms_sum=sum(x['reviewMs'] for x in rows),
                  p50=statistics.median(ms), p95=ms[math.ceil(.95*n)-1], p99=ms[math.ceil(.99*n)-1],
                  csharp_cpu_ms=runtime['cpuMs'], csharp_peak_mib=runtime['peakBytes']/2**20,
                  vl_cpu_ms=runtime['serverCpuMs'], vl_peak_mib=runtime['serverPeakBytes']/2**20)
    (dest / 'summary.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    return result


def execute(d, index, dll, out, truth, peer=None):
    mode = 'hybrid' if peer else 'baseline'
    path = out / d / f'input-{index}.jsonl'
    dest = path.parent / f'{mode}-{index}'
    dest.mkdir()
    cmd = ['dotnet', str(dll), str(MODEL), str(path), str(dest)]
    print(dest, flush=True)
    if peer:
        process, port = peer
        cmd.extend(['--review-port', str(port)])
        cpu = llama.cpu_ms(process)
    env = dict(DOTNET_TieredCompilation='0', DOTNET_ReadyToRun='0', DOTNET_PROCESSOR_COUNT='4')
    (dest / 'command.json').write_text(json.dumps(dict(args=cmd, env=env, cpus=llama.CORES,
        manifest_sha256=llama.sha256(path)), indent=2), encoding='utf8')
    with (dest / 'run.log').open('x', encoding='utf8') as log:
        subprocess.run(cmd, check=True, env={**os.environ, **env}, stdout=log, stderr=subprocess.STDOUT)
    runtime = json.loads((dest / 'runtime.json').read_bytes())
    # Server CPU includes this child's warm-up; peak is lifetime high-water mark.
    runtime.update(serverCpuMs=llama.cpu_ms(process) - cpu if peer else 0,
                   serverPeakBytes=process.memory_info().peak_wset if peer else 0)
    return summarize(d, index, truth[d], read(path), dest, runtime, bool(peer))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'results')
    parser.add_argument('--dll', type=Path, default=ROOT / 'bin/Hybrid.dll')
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--count', type=int, default=64)
    parser.add_argument('--rounds', type=int, default=1)
    parser.add_argument('--review', action='store_true')
    args = parser.parse_args()
    if min(args.count, args.rounds) < 1:
        parser.error('Positive count and rounds required')
    if not args.dll.is_file():
        raise FileNotFoundError(args.dll)
    if llama.sha256(MODEL) != CTC_HASH:
        raise ValueError('Unexpected CTC weights')
    if args.review and (llama.sha256(llama.LANGUAGE) != LANG_HASH or llama.sha256(llama.VISION) != VISION_HASH):
        raise ValueError('Unexpected PaddleOCR-VL weights')
    args.out.mkdir(parents=True, exist_ok=False)
    truth = {}
    for d in DATASETS:
        records = select(args.source / d, args.count)
        truth[d] = {x['id']: x for x in records}
        base = args.out / d
        base.mkdir()
        for index in range(args.rounds):
            manifest(base, records, index)
    with pinned(), (args.out / 'summary.csv').open('x', encoding='utf8', newline='') as f:
        writer = None

        def run(peer=None):
            nonlocal writer
            for index in range(args.rounds):
                for d in DATASETS:
                    result = execute(d, index, args.dll, args.out, truth, peer)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(result), lineterminator='\n')
                        writer.writeheader()
                    writer.writerow(result)
                    f.flush()
                    print(json.dumps(result), flush=True)
        run()
        if args.review:
            with llama.server(args.out) as (process, port, command, load_ms):
                meta = dict(args=command, cpus=llama.CORES, server_load_ms=load_ms,
                            model_sha256=CTC_HASH, language_sha256=LANG_HASH, projector_sha256=VISION_HASH)
                (args.out / 'server.json').write_text(json.dumps(meta, indent=2), encoding='utf8')
                run((process, port))
                if process.cpu_affinity() != llama.CORES:
                    raise ValueError('Server affinity changed')


if __name__ == '__main__':
    main()
