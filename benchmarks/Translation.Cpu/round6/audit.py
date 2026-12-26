"""Verify a closed-loop report and expose timings hidden by whole-batch delivery."""
import json
import math
from pathlib import Path
import sys
from collections import Counter, defaultdict


def require(condition, message):
    if not condition:
        raise ValueError(message)


def p95(values):
    return round(sorted(values)[math.ceil(.95 * len(values)) - 1], 3) if values else None


def examine(report):
    s = report['summary']
    rows = report['results']
    require(len(set(row['id'] for row in rows)) == len(rows) == s['count'], 'Duplicate or missing rows')
    batches = defaultdict(list)
    for index, row in enumerate(rows):
        batches[row['batch']].append(index)
    width = 1 if s['policy'] == 'single' else 3
    clients = s['clients']
    ready = {i: (0, 0) for i in range(clients)}
    cursor = clients
    for number in range(s['batches']):
        indexes = sorted(batches[number], key=lambda i: rows[i]['slot'])
        require(len(indexes) == min(width, len(ready)), 'Dropped ready request')
        if s['policy'] != 'bounded':
            require(indexes == list(ready)[:width], 'FIFO order')
        completed = rows[indexes[0]]['delivered']
        for slot, i in enumerate(indexes):
            r = rows[i]
            arrival_batch, sent = ready.pop(i)
            require(r['sent'] == sent and r['slot'] == slot and r['size'] == len(indexes), 'Arrival or slot')
            require(r['skipped'] == number - arrival_batch <= (clients - 1) // width, 'Waiting bound')
            require(r['delivered'] == completed and sent <= r['admitted'] <= completed, 'Batch timestamps')
            if r['output']:
                require(r['admitted'] <= r['first'] <= r['last'] <= completed, 'Token timestamps')
            require(abs(r['ms'] - (completed - sent)) < .001, 'Latency')
        while cursor < len(rows) and len(ready) < clients:
            ready[cursor] = (number + 1, completed)
            cursor += 1
    require(not ready and cursor == len(rows), 'Unserved request')
    ok = [r for r in rows if r['status'] == 'ok']
    require(len(ok) == s['success'] and p95([r['ms'] for r in ok]) ==
            (round(s['p95'], 3) if ok else None), 'Success count or P95')
    result = {}
    for group in ['all', *sorted({r['group'] for r in rows})]:
        selected = [r for r in ok if group == 'all' or r['group'] == group]
        result[group] = {'success': len(selected)}
        for name, left, right in [('queue', 'sent', 'admitted'), ('ttft', 'sent', 'first'),
                                  ('prefill', 'admitted', 'first'), ('generation', 'first', 'last'),
                                  ('tail', 'last', 'delivered'), ('total', 'sent', 'delivered')]:
            result[group][name] = p95([r[right] - r[left] for r in selected])
    return dict(status=Counter(r['status'] for r in rows), maxSkipped=max(r['skipped'] for r in rows),
                p95ms=result, cpuPerSuccess=s['cpuMs'] / len(ok) if ok else None,
                steps=s['steps'], peak=s['peak'], rate=s['rate'])


def compare(paths):
    base = None
    reference = None
    summary = {}
    for path in paths:
        report = json.loads(path.read_bytes())
        s = report['summary']
        require(s['success'] == s['count'] > 0, 'Failed or empty run: ' + path.name)
        key = {k: s[k] for k in ('family', 'clients', 'count', 'cycle', 'assembly',
                                 'manifest', 'seed', 'direction', 'split', 'driver')}
        key['metadata'] = {k: v for k, v in s['metadata'].items() if k != 'loadMs'}
        if reference is None:
            reference = key
        require(reference == key, 'Different inputs, model, driver or runtime: ' + path.name)
        summary[path.name] = examine(report)
        require(all(r['output'] is not None and r['error'] is None for r in report['results']),
                'Missing output or non-empty error: ' + path.name)
        data = [(row['id'], row['group'], row['source'], row['target'], row['status'],
                 row['output'], row['error']) for row in report['results']]
        if base is None:
            base = data
        require(base == data, 'Output differences in ' + path.name)
    require(base is not None, 'No reports supplied')
    return summary


if __name__ == '__main__':
    print(json.dumps(compare([Path(x) for x in sys.argv[1:]]), indent=2))
