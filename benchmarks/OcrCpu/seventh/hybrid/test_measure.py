"""Exercise pairing and error accounting without weights, CPU inference or sockets."""
from pathlib import Path
import json
import tempfile
import unittest

import measure


class RoutingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        rows = []
        for i in range(6):
            p = self.root / f'{i}.png'
            p.write_bytes(bytes([i]))
            rows.append(dict(id=str(i), text='abc', path=p.name, split='warm' if i < 2 else 'test',
                             page=f'p{i}', sha256=measure.llama.sha256(p)))
        rows[3]['page'] = rows[2]['page']
        rows[4]['page'] = rows[5]['page']
        (self.root / 'http.jsonl').write_text(json.dumps(rows[2]), encoding='utf8')
        (self.root / 'lines.jsonl').write_text('\n'.join(map(json.dumps, rows)), encoding='utf8')
        self.rows = rows

    def test_sibling_and_duplicate_pages_excluded(self):
        rows = measure.select(self.root, 1)
        self.assertEqual([x['page'] for x in rows if x['split'] == 'test'], ['p5'])
        with self.assertRaises(ValueError):
            measure.select(self.root, 2)
        p = measure.manifest(self.root, rows, 1)
        self.assertTrue(all('text' not in x for x in measure.read(p)))

    def test_fallback_keeps_baseline_and_is_counted(self):
        records = self.rows[2:5]
        local = [dict(id=x['id'], sha256=x['sha256'], baseline='abc', text='abc', review=None,
                      confidence=v, ms=3, ctcMs=3, reviewMs=0)
                 for x, v in zip(records, [.8, .79, 0])]
        review = dict(error='timeout', candidate=None, cachedTokens=0, promptTokens=0, generatedTokens=0)
        rows = [local[0], dict(local[1], review=review),
                dict(local[2], review=dict(review, error=None, candidate='other'), text='other')]
        dest = self.root / 'hybrid-0'
        dest.mkdir()
        base = self.root / 'baseline-0'
        base.mkdir()
        (base / 'rows.jsonl').write_text('\n'.join(map(json.dumps, local)))
        (dest / 'rows.jsonl').write_text('\n'.join(map(json.dumps, rows)))
        (dest / 'warm.jsonl').write_text('')
        runtime = dict(threshold=.8, enabled=True, mask=sum(1 << c for c in measure.llama.CORES),
                       wallMs=9, cpuMs=9, peakBytes=1, serverCpuMs=0, serverPeakBytes=0)
        summary = measure.summarize('x', 0, {x['id']: x for x in records}, records, dest, runtime, True)
        self.assertEqual((summary['routed'], summary['fallbacks'], summary['lost']), (2, 1, 1))
        rows[1]['text'] = 'bad'
        (dest / 'rows.jsonl').write_text('\n'.join(map(json.dumps, rows)))
        with self.assertRaisesRegex(ValueError, 'Fallback mismatch'):
            measure.summarize('x', 0, {x['id']: x for x in records}, records, dest, runtime, True)


if __name__ == '__main__':
    unittest.main()
