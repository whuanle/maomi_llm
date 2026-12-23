"""Recompute stage costs and validate every saved output against the mapped baseline."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from statistics import median

here = Path(__file__).resolve().parent


def logical_traffic(label, by_model):
    """Count distinct matrix data per projection and one F32 write per output element."""
    layouts = json.loads((here / 'source-ids.json').read_bytes())
    totals = Counter()
    for line in (here / f'diag-{label}.jsonl').read_bytes().splitlines():
        row = json.loads(line)
        if row['kind'] == 'request' and row['round'] > 0:
            totals[row['layout']] += row['result']['SourceTokens']
    for model, stages in by_model.items():
        marian = model in ('f32', 'f16', 'q8_0')
        width = 512 if marian else 1024
        vocabulary = 65001 if marian else 128112
        encoder = 6 if marian else 12
        decoder = 6 if marian else 12 if model == 'm2m100-418m' else 3
        family = 'marian' if marian else 'm2m100' if decoder == 12 else 'small100'
        compact = label == 'after' and (model == 'f16' or not marian)

        def mapped(elements):
            if model == 'q8_0':
                return elements // 32 * 34
            return elements * (2 if model == 'f16' else 4)

        # Fused activations, cache traffic, repeated GEMM reads and overwritten tails are excluded.
        def charge(stage, weights, output_rows, columns):
            cost = stages[stage]
            cost['weight_read_bytes'] = weights * cost['calls']
            cost['projection_write_bytes'] = output_rows * columns * 4

        square = width ** 2
        charge('encoder', mapped(12 * square * encoder), totals[model], 9 * width * encoder)
        charge('cross', mapped(2 * square * decoder), totals[model], 2 * width * decoder)
        decoder_bytes = mapped(14 * square * decoder)
        vocabulary_bytes = mapped(vocabulary * width)
        if compact:
            # Each decoder layer has four self-attention, two cross-attention and two FFN matrices.
            decoder_words = (14 * square + 11 * width) * decoder
            vocabulary_words = (vocabulary & ~3) * (width + 1)
            layout = layouts[family]['layouts']['source-check']
            assert layout['packedCount'] == 8 * decoder + 1
            assert layout['packedWords'] == decoder_words + vocabulary_words
            decoder_bytes = decoder_words * 2
            vocabulary_bytes = vocabulary_words * 2 + mapped((vocabulary % 4) * width)
        for stage in ('first', 'later'):
            charge(stage, decoder_bytes, stages[stage]['calls'], 11 * width * decoder)
        charge('vocabulary', vocabulary_bytes, stages['vocabulary']['calls'], vocabulary)


def stage_report(label):
    raw = (here / ('diag-' + label + '.txt')).read_text(encoding='utf-8')
    by_model = defaultdict(lambda: defaultdict(Counter))
    block = defaultdict(Counter)
    for line in raw.splitlines():
        if line.startswith('stage,'):
            _, stage, calls, ms, cpu, alloc = line.split(',')
            block[stage].update(calls=int(calls), ms=float(ms), cpu_ms=float(cpu), allocation=int(alloc))
        else:
            model, number, *_ = line.split()
            if int(number):
                for key, values in block.items():
                    by_model[model][key].update(values)
            block.clear()
    assert not block
    for model, metrics in by_model.items():
        total = sum(x['ms'] for x in metrics.values())
        for stage, cost in metrics.items():
            cost['percent'] = round(100 * cost['ms'] / total, 3)
            cost['ms'] = round(cost['ms'], 4)
        print(label, model, {k: v['percent'] for k, v in metrics.items()})
    logical_traffic(label, by_model)
    return by_model


def validate():
    references = {}
    checked = 0
    files = [here / 'baseline.jsonl'] + sorted(here.glob('*/base-*.jsonl'))
    # The independent quality runner also uses temporary JSONL input manifests.
    logs = set(here.glob('*.jsonl')) | set(here.glob('*/opt-*.jsonl'))
    files.extend(sorted(logs - set(files)))
    for file in files:
        for line in file.read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            if row['kind'] != 'request':
                continue
            key = (row['layout'], row['id'])
            value = {k: v for k, v in row['result'].items() if k != 'Ms'}
            if references.setdefault(key, value) != value:
                raise ValueError(f'Output mismatch: {file} {key}')
            checked += 1
    print('All files including warm-up:', checked, 'requests,', len(references), 'distinct layout / input pairs')
    hashes = []
    for variant in ('mapped', 'packed'):
        data = (here / f'm2m-{variant}.txt').read_text(encoding='utf-8')
        hashes.append(re.findall(r'native_sha256=([0-9a-f]{64})', data))
    assert len(hashes[0]) == 38 and hashes[0] == hashes[1]
    print('38 native checkpoints agree bit for bit')


def print_trials():
    for path in sorted(here.glob('*/summary.json')):
        print(path.parent.name, 'layout variant requests/s CPU_ms/request P95_ms load_ms reserved_MiB highwater_MiB working_set_MiB')
        for trial in json.loads(path.read_text(encoding='utf-8')):
            stats = trial['median']
            print(trial['layout'], trial['variant'], round(stats['throughput'], 3),
                  round(median(r['cpu_ms'] / r['ok'] for r in trial['rounds']), 1), round(stats['p95_ms'], 1),
                  round(stats['load_ms'], 1), *(round(stats[k] / (1 << 20), 1) for k in ('reserved', 'highwater', 'ws')))


if __name__ == '__main__':
    validate()
    stages = {label: stage_report(label) for label in ('before', 'after')}
    (here / 'stages.json').write_text(json.dumps(stages, indent=2) + '\n', encoding='utf-8')
    print_trials()
