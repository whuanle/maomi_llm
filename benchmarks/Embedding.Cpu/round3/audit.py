"""Validate request counts, per-run CPU/queue bounds, and quality gates offline."""
from report3 import *
from collections import Counter
import hashlib,math,zipfile
counts=Counter()
highest=0
for file in sorted((here/'raw').glob('http-*.json')):
    config=json.loads(file.read_bytes())
    rows=raw(file.with_suffix('.csv'))
    m=rows[0]['model']
    post=config['post']
    status=Counter(x['status'] for x in rows)
    assert set(status)<={'200','429','504'},file
    if not file.stem.endswith(('-burst','-expire')) or 'c1-r' in file.stem:
        assert status['200']==len(rows),file
    if post:
        assert post['queued']==post['running']==post['activeCompute']==0,file
        assert post['peakCompute']<=post['cpuLimit']==4
        assert post['peakControlledBytes']<=post['byteLimit'],file
    for i,x in enumerate(rows):
        assert int(x['i'])==i and x['retries']=='0'
        if x['status']!='200':continue
        assert int(x['tokens'])>0 and int(x['dim'])>0 and 0<=float(x['error'])<1e-4,file
        highest=max(highest,float(x['error']))
        if post:
            assert 1<=int(x['batch'])<=8 and float(x['queue'])>=0
    counts.update(status)
    counts['runs']+=1
    if re.search(r'-query-w4b8t4p1c8-r\d-new$',file.stem):
        assert len(rows)==len({x['key'] for x in rows})==100
        counts['primary']+=len(rows)
assert counts['primary']==2000
quality=raw(here/'numeric.csv')
for x in quality+raw(here/'matched-errors.csv'):
    assert int(x['mismatches'])==0 and float(x['maxAbs'])<=1e-4 and float(x['minCos'])>=.99999
    assert float(x['maxNormError'])<1e-4
for name in ('matched','retrieval'):
    for row in raw(here/(name+'.csv')):
        assert float(row.get('drop',row.get('maxDrop')))<=.0100000001,row
with zipfile.ZipFile(here/'vectors.zip') as z:
    assert sum(1 for _ in z.open('vectors.csv'))==1+sum(int(x['count']) for x in quality)
for item in raw(here/'rounds.csv'):
    if item['layer']=='api':
        assert num(item,'ok')==num(item,'sent') and num(item,'tokens')>0
    assert math.isclose(num(item,'qps')*num(item,'ms'),num(item,'ok')*1000)
path=here/'requests.zip'
assert hashlib.sha256(path.read_bytes()).hexdigest()==(here/'requests.sha256').read_text().split()[0]
print(dict(counts),'maxHttpError',highest)
print('PASS',len(raw(here/'rounds.csv')),'runs')
