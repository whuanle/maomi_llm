"""Alternating real-sentence diagnostics on two externally built EncoderProbe binaries."""
from collections import defaultdict
from pathlib import Path
import argparse
import json
import os
import statistics
import subprocess

here = Path(__file__).resolve().parent
data = here.parent / 'reference' / 'data'
root = here.parents[2]


def sentences(direction, split):
    return [json.loads(line) for line in (data / f'{split}.{direction}.jsonl').read_text(encoding='utf-8').splitlines()]


def select_cases(path, per_group=1):
    cases = [sentences('en-zh', 'warmup')[0]]
    for direction in ('en-zh', 'zh-en', 'fr-en'):
        pool = sentences(direction, 'tune')
        for group in (range(1, 6) if direction == 'en-zh' else [1, 2]):
            group_rows = [x for x in pool if x['group'] == f'q{group}']
            cases.extend(group_rows[:per_group])
    assert len({item['text'] for item in cases}) == len(cases)
    with path.open('w', encoding='utf-8') as output:
        for case in cases:
            fields = [case[k] for k in ('id', 'source', 'target', 'text')]
            assert all(set(t).isdisjoint('\t\r\n') for t in fields)
            print(*fields, sep='\t', file=output)


def execute(args):
    cases = args.out / 'sample.tsv'
    select_cases(cases, args.per_group)
    for iteration in range(1, args.rounds + 1):
        lines = cases.read_text(encoding='utf-8').splitlines()
        # Keep the independent warm-up first and rotate measured requests across rounds.
        order = args.out / f'order-{iteration}.tsv'
        start = 1 + (iteration - 1) % (len(lines) - 1)
        order.write_text('\n'.join(lines[:1] + lines[start:] + lines[1:start]) + '\n', encoding='utf-8')
        for version in (['base', 'opt'] if iteration % 2 else ['opt', 'base']):
            executable = (args.base if version == 'base' else args.opt).resolve()
            output = args.out / f'{version}-{iteration}.jsonl'
            command = ['dotnet', str(executable), str(args.models), str(output), str(args.mask),
                       str(args.threads), str(args.clients), '1', args.layouts, str(order)]
            subprocess.run(command, env=dict(os.environ, ENCODER_PACKED=str(int(version == 'opt'))), check=True, cwd=root)


def summarize(folder):
    totals = defaultdict(list)
    expected = {}
    requests = 0
    orders = {}
    reference_ids = {}
    byfile = sorted(folder.glob('*.jsonl'))
    for file in byfile:
        variant, cycle = file.stem.split('-')
        observed = defaultdict(list)
        ordered_ids = defaultdict(list)
        released = set()
        for line in file.read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            model = row['layout']
            if row['kind'] == 'load':
                load = row
            if row['kind'] == 'released':
                assert not row['ReservedBytes'] and not row['ActiveSessions']
                released.add(model)
            if row.get('round') != 1:
                continue
            if row['kind'] == 'request':
                requests += 1
                ordered_ids[model].append(row['id'])
                output = row['result']
                result = {k: v for k, v in output.items() if k != 'Ms'}
                key = model, row['id']
                if expected.setdefault(key, result) != result:
                    raise ValueError(f'Output mismatch at {file.name}: {key}, {result} versus {expected[key]}')
                if output['Text'].strip() and not output['Limit']:
                    observed[model].append(output['Ms'])
            if row['kind'] == 'round':
                latencies = sorted(observed[model])
                count = row['complete']
                assert count == len(latencies) and count > 0
                ids = ordered_ids[model]
                assert len(set(ids)) == len(ids) == row['count']
                assert reference_ids.setdefault(model, set(ids)) == set(ids)
                assert orders.setdefault((cycle, model), ids) == ids
                totals[model, variant].append(dict(cycle=int(cycle), count=row['count'], ok=count,
                    ms=row['ms'], cpu_ms=row['cpuMs'], throughput=1000 * count / row['ms'],
                    p50_ms=statistics.median(latencies), p95_ms=latencies[(95 * count - 1) // 100],
                    alloc=row['allocated'], ws=row['WorkingSet64'], highwater=row['HighWaterBytes'],
                    load_ms=load['loadMs'], reserved=load['ReservedBytes']))
        assert released == set(ordered_ids)
    assert requests
    records = []
    for model, variant in sorted(totals):
        samples = totals[model, variant]
        median = {k: statistics.median(row[k] for row in samples) for k in samples[0] if k != 'cycle'}
        rates = [x['throughput'] for x in samples]
        print(model, variant, 'sent/s', round(median['throughput'], 3), 'range',
              round(min(rates), 3), round(max(rates), 3), 'p95', round(median['p95_ms'], 1))
        records.append(dict(layout=model, variant=variant, median=median, rounds=samples))
        assert {x['cycle'] for x in totals[model, 'base']} == {x['cycle'] for x in totals[model, 'opt']}
    print(requests, 'measured requests,', len(expected), 'unique layout-input pairs')
    (folder / 'summary.json').write_text(json.dumps(records, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--models", type=Path, default=Path('G:/models/maomi-bench'))
    parser.add_argument("--base", type=Path)
    parser.add_argument("--opt", type=Path)
    parser.add_argument("--mask", type=int, default=1280)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--clients", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--per-group", type=int, default=1)
    parser.add_argument("--layouts", default='f32,f16,q8_0,small100,small100-raw,m2m100-418m')
    options = parser.parse_args()
    options.out = options.out.resolve()
    if options.base and options.opt:
        options.out.mkdir(parents=True, exist_ok=True)
        execute(options)
    summarize(options.out)

