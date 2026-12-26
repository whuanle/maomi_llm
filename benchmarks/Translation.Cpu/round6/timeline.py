"""Fresh paired runs. Never read previous output as a substitute for execution."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'decoder')]
from run import WEIGHTS
from batch_result import normalize

FAMILIES = {'index': 'IndexTranslate', 'hunyuan': 'Hunyuan', 'plamo': 'Plamo'}


def measure(args):
    data = HERE.parent / 'reference/data'
    folder = args.out
    folder.mkdir(parents=True, exist_ok=False)
    rows = (data / f'{args.split}.{args.direction}.jsonl').read_text(encoding='utf8').splitlines()
    random.Random(args.seed).shuffle(rows)
    warmup = data / f'warmup.{args.direction}.jsonl'
    if args.smoke:
        rows = sorted(rows, key=lambda line: len(json.loads(line)['text']))[:8]
        random.Random(args.seed).shuffle(rows)
        shortest = min(warmup.read_text(encoding='utf8').splitlines(), key=lambda line: len(json.loads(line)['text']))
        warmup = folder / 'warmup.jsonl'
        warmup.write_text(shortest + '\n', encoding='utf8')
    elif args.limit:
        if args.split not in ('dev', 'tune'):
            raise ValueError('--limit requires a split with length groups')
        # Every short run uses the same number of requests per length group.
        rows = [r for g in range(1, 6)
                for r in [x for x in rows if json.loads(x)['group'] == f'q{g}'][:args.limit]]
        random.Random(args.seed).shuffle(rows)
    manifest = folder / 'requests.jsonl'
    manifest.write_text('\n'.join(rows) + '\n', encoding='utf8')
    env = dict(os.environ, DECODER_QUEUE='0', DECODER_DIRECTION=args.direction, DOTNET_TieredCompilation='0',
               TRANSLATION_CPU_MASK=str(args.mask), DOTNET_PROCESSOR_COUNT=str(args.mask.bit_count()),
               DECODER_WARMUP_FILE=str(warmup))
    family = FAMILIES[args.model.split('-')[0]]
    baseline = None
    for clients in args.clients:
        for policy in args.policy:
            print(time.strftime('%H:%M:%S'), args.model, clients, policy, len(rows), flush=True)
            env.update(DECODER_CLIENTS=str(clients), DECODER_POLICY=policy)
            cmd = ['dotnet', args.driver, family, WEIGHTS[args.model], str(args.mask.bit_count()), '1', manifest]
            raw = subprocess.check_output(list(map(str, cmd)), env=env)
            report = normalize(raw, clients, 0, args.driver, family, manifest, rows)
            summary = report['summary']
            summary.update(seed=args.seed, direction=args.direction, split=args.split, smoke=args.smoke,
                           driver=hashlib.sha256(args.driver.read_bytes()).hexdigest())
            print(summary, flush=True)
            path = folder / f'{args.model}.{clients}.{policy}.json'
            path.write_text(json.dumps(report, ensure_ascii=False), encoding='utf8')
            outputs = [(r['id'], r['status'], r['output'], r['error']) for r in report['results']]
            if baseline is None:
                baseline = outputs
            if outputs != baseline:
                raise ValueError('Changed rows: ' + str([x[0] for x, y in zip(outputs, baseline, strict=True) if x != y]))
            for row in report['results']:
                if row['output'] and not row['sent'] <= row['admitted'] <= row['first'] <= row['last'] <= row['delivered']:
                    raise ValueError('Timestamp order: ' + row['id'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('driver', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--clients', type=int, nargs='+', default=[8])
    parser.add_argument('--policy', nargs='+', choices=['single', 'fifo', 'bounded'], default=['fifo', 'bounded'])
    parser.add_argument('--mask', type=int, default=768)
    parser.add_argument('--seed', type=int, default=20261223)
    sample = parser.add_mutually_exclusive_group()
    sample.add_argument('--limit', type=int, help='Requests per length group for diagnostics')
    sample.add_argument('--smoke', action='store_true', help='Eight shortest sources and one independent warmup')
    parser.add_argument('--model', default='index')
    parser.add_argument('--direction', choices=['en-zh', 'zh-en'], default='en-zh')
    parser.add_argument('--split', choices=['dev', 'devtest', 'tune', 'business'], default='dev')
    measure(parser.parse_args())
