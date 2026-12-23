"""Verify article assets, aggregate values, sample counts and safe public exports."""
from pathlib import Path
import csv,statistics as st,re,json,sys,xml.etree.ElementTree as ET
from run import B
root=Path(sys.argv[1] if len(sys.argv)>1 else '../maomi-docs/docs/zh/maomi_runtime')
md=(root/'04-ocr.md').read_text(encoding='utf-8-sig')
history=root/'appendix/ocr-history.md'
report=history.read_text(encoding='utf-8-sig').replace('](../images/','](images/') if history.exists() else md
section=report.split('## OCR 模型实测')[1].split('### 另一组小样本实测')[0]
images=set(re.findall(r'\((images/ocr-cpu-[^)]*)\)',section))
data=set(re.findall(r'/(data/ocr-cpu-[^)]*)\)',section))
assert len(images)==12 and len(data)==9,(images,data)
more_images=set(re.findall(r'\((images/ocr-specialized-[^)]*)\)',section))
more_data=set(re.findall(r'/(data/ocr-specialized-[^)]*)\)',section))
assert len(more_images)==4 and len(more_data)==3
for file in more_data:
    assert (root/file).read_bytes()==(B/'specialized'/file.split('ocr-specialized-')[1]).read_bytes()
images.update(more_images)
data.update(more_data)
v4_images=set(re.findall(r'\((images/ocr-v4-[^)]*)\)',section))
v4_data=set(re.findall(r'/(data/ocr-v4-[^)]*)\)',section))
assert len(v4_images)==4 and len(v4_data)==7
for file in v4_data:
    assert (root/file).read_bytes()==(B/'recognition'/file.split('ocr-v4-')[1]).read_bytes()
images.update(v4_images)
data.update(v4_data)
four_images=set(re.findall(r'\((images/ocr-four-[^)]*)\)',section))
four_data=set(re.findall(r'/(data/ocr-four-[^)]*)\)',section))
assert len(four_images)==4 and len(four_data)==8
for file in four_data:
    assert (root/file).read_bytes()==(B/'fourth'/file.split('ocr-four-')[1]).read_bytes()
images.update(four_images)
data.update(four_data)
five_images=set(re.findall(r'\((images/ocr-five-[^)]*)\)',section))
five_data=set(re.findall(r'/(data/ocr-five-[^)]*)\)',section))
assert len(five_images)==3 and len(five_data)==8
for file in five_data:
    name=file.split('ocr-five-')[1]
    parent=B/'fifth' if name=='channels.csv' else B/'fifth/final'
    assert (root/file).read_bytes()==(parent/name).read_bytes()
images.update(five_images)
data.update(five_data)
# Eighth-round exports must match their measured source rows and charts.
eight=B/'eighth/results'
for item in sorted(eight.glob('*')):
    if item.suffix not in ('.svg','.csv'): continue
    svg=item.suffix=='.svg'
    dest=('images/' if svg else 'data/')+'ocr-eight-'+item.name
    assert dest+')' in section and (root/dest).read_bytes()==item.read_bytes(),dest
    (images if svg else data).add(dest)
with (eight/'final.csv').open(encoding='utf8') as f:
    runs=list(csv.DictReader(f))
assert len(runs)==54
for d,count in [('rctw',120),('total',300)]:
    for k in ('base','final','ov'):
        for w in ('1','2','4'):
            rows=[r for r in runs if (r['dataset'],r['key'],r['sessions'])==(d,k,w)]
            assert sorted(r['round'] for r in rows)==['0','1','2']
            assert all(int(r['count'])==count and r['permits']=='4' for r in rows)
            if w=='2':continue
            field='rate' if w=='4' else 'p95'
            label=format(st.median(float(r[field]) for r in rows),'.2f')
            assert '>'+label+'</text>' in (eight/(field+'.svg')).read_text(encoding='utf8')
for name,count in [('webtest',2520),('document',2520),('long',4800),
                   ('combined-web',1260),('combined-doc',1260),('extended',4800)]:
    with (eight/(name+'.csv')).open(encoding='utf8') as f:rows=list(csv.DictReader(f))
    assert sum(int(r['requests']) for r in rows)==count
    assert all(r['requests']==r['success'] for r in rows)
    assert all(r['mode']=='detect' or r['checkedBoxes']==r['checkedLines'] for r in rows)
nine=B/'ninth/results'
for item in sorted(nine.glob('*')):
    if item.suffix not in ('.svg','.csv'): continue
    svg=item.suffix=='.svg'
    dest=('images/' if svg else 'data/')+'ocr-nine-'+item.name
    assert dest+')' in section and (root/dest).read_bytes()==item.read_bytes(),dest
    (images if svg else data).add(dest)
def ninth_rows(name):
    with (nine/(name+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
runs=ninth_rows('matrix')
assert len(runs)==90
for d,count in [('rctw',120),('total',300)]:
    for w in ('1','2','4'):
        checks=[x for x in ninth_rows('proof') if x['dataset']==d and x['sessions']==w]
        assert len(checks)==1 and int(checks[0]['pixels'])==count*640*640 and checks[0]['mismatches']=='0'
        for k in ('base','final','ov'):
            def matches(r):return (r['dataset'],r['sessions'],r['key'])==(d,w,k)
            rows=list(filter(matches,runs))
            assert sorted(int(r['round']) for r in rows)==list(range(5))
            assert all(int(r['count'])==count and r['permits']=='4' for r in rows)
            summary,=filter(matches,ninth_rows('median'))
            for field in ('rate','p95'):
                m=st.median(float(r[field]) for r in rows)
                assert m==float(summary[field])
                if (w,field) in [('2','p95'),('4','rate')]:
                    assert '>'+format(m,'.2f')+'</text>' in (nine/(field+'.svg')).read_text(encoding='utf8')
    for row in [r for r in ninth_rows('pairs') if r['dataset']==d]:
        pair={r['key']:r for r in ninth_rows('paired') if r['round']==row['round'] and r['dataset']==d}
        assert row['p95Old']==pair['base']['p95'] and row['p95New']==pair['final']['p95']
assert len(ninth_rows('pairs'))==8 and len(ninth_rows('paired'))==16
assert sum(int(r['success']) for r in ninth_rows('service'))==1260
assert sum(int(r['checkedBoxes']) for r in ninth_rows('service'))==7374
for r in ninth_rows('pairs'):
    assert float(r['p95New'])-float(r['p95Old'])==float(r['changeMs'])
    for k in ['p95Old','p95New']:
        assert '>'+format(float(r[k]),'.2f')+'</text>' in (nine/'pairs.svg').read_text(encoding='utf8')
for w in ('80','160'):
    for key in ('0','1'):
        timings=[1000*float(r['ms']) for r in ninth_rows('layer') if r['width']==w and r['variant']==key]
        assert len(timings)==9 and '>'+format(st.median(timings),'.2f')+'</text>' in (nine/'layer.svg').read_text(encoding='utf8')
for r in ninth_rows('dispatch'):
    assert sum(int(r[k]) for k in ('one','two','three','four'))==int(r['dispatches'])
ten=B/'tenth/results'
for item in sorted(ten.glob('*')):
    if item.suffix not in ('.svg','.csv'): continue
    svg=item.suffix=='.svg'
    dest=('images/' if svg else 'data/')+'ocr-ten-'+item.name
    assert dest+')' in section and (root/dest).read_bytes()==item.read_bytes(),dest
    (images if svg else data).add(dest)
def tenth_rows(name):
    with (ten/(name+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
runs=tenth_rows('matrix')
assert len(runs)==90
for d,count in [('rctw',120),('total',300)]:
    for w in ('1','2','4'):
        checks=[x for x in tenth_rows('proof') if x['dataset']==d and x['sessions']==w]
        assert len(checks)==1 and int(checks[0]['pixels'])==count*640*640 and checks[0]['mismatches']=='0'
        for k in ('base','final','ov'):
            def matches(r):return (r['dataset'],r['sessions'],r['key'])==(d,w,k)
            rows=list(filter(matches,runs))
            assert sorted(int(r['round']) for r in rows)==list(range(5))
            assert all(int(r['count'])==count and r['permits']=='4' for r in rows)
            summary,=filter(matches,tenth_rows('median'))
            for field in ('rate','p95'):
                m=st.median(float(r[field]) for r in rows)
                assert m==float(summary[field])
                assert '>'+format(m,'.2f')+'</text>' in (ten/(field+'.svg')).read_text(encoding='utf8')
assert len(tenth_rows('matrix-pairs'))==30 and len(tenth_rows('recheck-pairs'))==8
assert len(tenth_rows('one'))==18 and len(tenth_rows('layer'))==189
for name in ['service','document']:
    for engine in ['base','final']:
        rows=[x for x in tenth_rows(name) if x['key']==engine]
        assert len(rows)==6 and sum(int(x['requests']) for x in rows)==1260
        assert all(x['requests']==x['success'] for x in rows)
        assert sum(int(x['checkedBoxes']) for x in rows)==7374
        assert name=='service' or all(x['checkedLines']==x['checkedBoxes'] for x in rows)
        for d in ['rctw','total']:
            for field in ['rate','ms95']:
                m=st.median(float(x[field]) for x in rows if x['dataset']==d)
                assert '>'+format(m,'.2f')+'</text>' in (ten/f'http-{field}.svg').read_text(encoding='utf8')
for x in tenth_rows('stages'):
    row,=[r for r in tenth_rows('document') if all(x[k]==r[k] for k in ['key','dataset','round','requests'])]
    assert all(float(x[k])>=0 for k in ['queueMs','decodeMs','detectMs','recognitionMs'])
assert len(tenth_rows('stages'))==12
for cores in ['1','4']:
    for version in ['oldtrace','newtrace']:
        rows=[x for x in tenth_rows('nodes') if x['key']==version and x['cores']==cores]
        assert abs(sum(float(x['percent']) for x in rows)-100)<1e-6
        head,=[x for x in rows if x['start']=='234' and x['end']=='235']
        assert head['pages']=='120'
        assert '>'+format(float(head['meanUs'])/1000,'.2f')+'</text>' in (ten/'nodes.svg').read_text(encoding='utf8')
long,=tenth_rows('sustained')
assert long['requests']==long['success']=='2400' and long['checkedLines']==long['checkedBoxes']=='9600'
windows=tenth_rows('memory')
assert len(windows)==10 and windows[-1]['lastMiB']==long['endMiB']
assert max(float(x['peakMiB']) for x in windows)==float(long['peakMiB'])
def check_current(page):
    # Check published numbers against the raw runs, independently of chart generation.
    article=(page/'04-ocr.md').read_text(encoding='utf-8-sig')
    rows=[tuple(c.strip() for c in line.strip('|').split('|'))
          for line in article.splitlines() if line.startswith('| ')]
    chart=(page/'images/ocr-current-rate.svg').read_text(encoding='utf8')
    ET.fromstring(chart)
    for name in ('one','matrix','median','service','document','stages','memory','sustained','proof'):
        link=f'data/ocr-ten-{name}.csv'
        assert link+')' in article and (page/link).read_bytes()==(ten/(name+'.csv')).read_bytes(),link
    def metric(table,field,key='final',sessions=None):
        values=[float(x[field]) for x in tenth_rows(table)
                if x['key']==key and x['dataset']==d and (sessions is None or int(x['sessions'])==sessions)]
        assert len(values)==(5 if table=='matrix' else 3)
        return f'{st.median(values):.2f}'
    for d,title in [('rctw','RCTW-17'),('total','Total-Text')]:
        for cores,w in [(1,1),(4,1),(4,2),(4,4)]:
            table='one' if cores==1 else 'matrix'
            cells=tuple(metric(table,field,key,w) for field,key in
                        [('rate','final'),('rate','ov'),('p50','final'),('p95','final'),('p95','ov')])
            assert (title,f'{cores} / {w}',*cells) in rows,(page,title,cores,w)
            for rate in cells[:2]:
                assert '>'+rate+'</text>' in chart
        for table,label in [('service','检测' if page.parent.name=='zh' else 'Detection'),
                            ('document','整页' if page.parent.name=='zh' else 'Full page')]:
            cells=tuple(metric(table,f) for f in ['rate','ms50','ms95','queueMs'+'95','peakMiB'])
            assert (label,title,*cells) in rows,(page,label,title)
if history.exists():
    check_current(root)
    en=root.parents[1]/'en'/root.name
    if (en/'appendix/ocr-history.md').exists():check_current(en)
for path in sorted(images|data):
    file=root/path
    text=file.read_text(encoding='utf8')
    assert not re.search(r'[A-Za-z]:[\\/](?:workspace|Users|models)|NaN|Infinity|\{\{',text,re.I),path
    if path in images:
        svg=ET.fromstring(text)
        assert svg.get('viewBox')
        labels=[n.text for n in svg.iter() if n.tag.endswith('text')]
        assert len(labels)>5 and all(labels)
    elif path.endswith('.csv'):
        rows=list(csv.DictReader(text.splitlines()))
        assert rows and not set(rows[0]).intersection({'text','label','output','path','prediction'})
        assert all(None not in r and None not in r.values() for r in rows)
    else:json.loads(text)
def verify(path, column, value, metric, image, digits=2):
    records=list(csv.DictReader((root/('data/ocr-cpu-'+path+'.csv')).open()))
    sel=[float(x[metric]) for x in records if x[column].startswith(value)
         and (path!='rounds' or x['folder'] in ('aligned-test','ship-test','final'))]
    assert len(sel)==3, (column,value,len(sel))
    formatted=f'{st.median(sel):,.{digits}f}'
    assert formatted in (root/('images/ocr-cpu-'+image+'.svg')).read_text(encoding='utf8'),(image,value,formatted)
for prefix in ('page-stock-w4t1b1','page-ship-w4t1b1','page-ov-w4t1','page-ort-w4t1'):
    verify('rounds','run',prefix,'rate','page')
for name in ('ort','ov','stock','ship'):
    verify('compared','engine',name,'rate','http-rate')
    verify('compared','engine',name,'cpuMs','http-cpu')
for n in [1,2,4,8,16,32]:
    verify('http','name',f'v4-new-c{n}-','rate','scale')
    verify('http','name',f'v4-new-c{n}-','peakMiB','memory',1)
def check_specialized(table,image,selector,fields,digits=2):
    with (B/'specialized'/table).open(encoding='utf8') as stream:
        rows=[row for row in csv.DictReader(stream) if selector(row)]
    assert len(rows)==3
    chart=(root/'images'/f'ocr-specialized-{image}.svg').read_text(encoding='utf8')
    for field in fields:
        assert f'{st.median(float(row[field]) for row in rows):.{digits}f}' in chart
for engine in ('ort','ov','verified'):
    check_specialized('rounds.csv','page',lambda r:r['engine']==engine and r['task']=='page' and
        r['folder'] in ('cross','aligned-test'),['rate','cpuMs'])
for engine in ('cleanbase','dedicated','ov'):
    for task in ('pixels','det-net'):
        check_specialized('rounds.csv','det',lambda r:r['engine']==engine and r['task']==task and
            r['folder'] in ('paired','aligned-test'),['rate'])
for n in [1,2,4,8,16,32]:
    check_specialized('http.csv','scale',lambda r:r['series']=='adaptive' and int(r['clients'])==n,['rate'],1)
for series in ('tiny','adaptive'):
    check_specialized('http.csv','web',lambda r:r['series']==series and r['clients']=='8' and
        (series!='tiny' or '-old-' in r['name']),['rate','peakMiB','ms95'])
def v4_check(table,chart,field,**filters):
    with (B/'recognition'/table).open(encoding='utf8') as stream:
        values=[float(row[field]) for row in csv.DictReader(stream) if all(row[k]==v for k,v in filters.items())]
    assert len(values)==3
    assert f'{st.median(values):.2f}' in (root/f'images/ocr-v4-{chart}.svg').read_text(encoding='utf8')
for engine in ('verified','recfinal','ov','ort'):
    for task in ('crop','page'):
        v4_check('rounds.csv','rate','rate',engine=engine,task=task,workers='4')
    if engine!='verified':
        for field in ('rate','p95'):
            v4_check('cross-http.csv','web',field,engine=engine)
for group in ('w96','w192','w320','w640','w640plus'):
    v4_check('width.csv','width','mean',engine='recfinal',group=group)
with (B/'recognition/memory.csv').open(encoding='utf8') as stream:
    windows=list(csv.DictReader(stream))
chart=(root/'images/ocr-v4-memory.svg').read_text(encoding='utf8')
assert len(windows)>=2
for row in windows:
    for field in ('medianMiB','peakMiB'):
        assert f'{float(row[field]):.0f}' in chart
def fourth_check(table,chart,field,**filters):
    with (B/'fourth'/table).open(encoding='utf8') as stream:
        values=[float(row[field]) for row in csv.DictReader(stream) if all(row[k]==v for k,v in filters.items())]
    assert len(values)==3
    assert f'{st.median(values):.2f}' in (root/f'images/ocr-four-{chart}.svg').read_text(encoding='utf8')

for key in ('recfinal','fourth','ov','ort'):
    for task in ('rec-net','crop','page'):
        e={'recfinal':'v4final-net','fourth':'fourth-net'}.get(key,key) if task=='rec-net' else key
        fourth_check('rounds.csv','rate','rate',task=task,workers='4',engine=e)
for e in ('recfinal','fourth','ov','ort','borrowed'):
    for field in ('rate','p95','peakMiB'):
        fourth_check('http.csv','web',field,task='http',engine=e)
for e in ('recfinal','fourth'):
    for group in ('w96','w192','w320','w640','w640plus'):
        fourth_check('width.csv','width','mean',group=group,engine=e)
with (B/'fourth/http.csv').open(encoding='utf8') as f:
    sustained=[r for r in csv.DictReader(f) if r['task']=='long']
assert len(sustained)==2
for row in sustained:
    assert row['n']=='2400' and row['boxes']=='70872' and row['failed']=='0'
    assert f'{float(row["peakMiB"]):.2f}' in (root/'images/ocr-four-memory.svg').read_text(encoding='utf8')
with (B/'fourth/budget.csv').open(encoding='utf8') as f:
    limited=[r for r in csv.DictReader(f) if r['name']=='four-budget-x24']
assert len(limited)==1
row=limited[0]
assert row['success']==row['requests']=='2400' and row['checkedBoxes']==row['checkedLines']=='70872'
assert f'{float(row["peakMiB"]):.2f}' in (root/'images/ocr-four-memory.svg').read_text(encoding='utf8')
def fifth_check(table,chart,field,digits=2,**filters):
    with (B/'fifth/final'/table).open(encoding='utf8') as stream:
        values=[float(row[field]) for row in csv.DictReader(stream) if all(row[k]==v for k,v in filters.items())]
    assert len(values)==3
    assert f'{st.median(values):.{digits}f}' in (root/f'images/ocr-five-{chart}.svg').read_text(encoding='utf8')

for key in ('fourth','f5addr','ov','ort'):
    for task in ('rec-net','crop','page'):
        e=key+'-net' if task=='rec-net' and key in ('fourth','f5addr') else key
        fifth_check('rounds.csv','rate','rate',task=task,workers='4',engine=e)
for e in ('fourth','f5addr','ov','ort','two'):
    for field in ('rate','p95','queueP95'):
        fifth_check('http.csv','web',field,task='http',engine=e)
for e in ('fourth','f5addr'):
    for group in ('w96','w192','w320','w640','w640plus'):
        fifth_check('width.csv','time','mean',group=group,engine=e)
for e in ('f5profile','f5addrp'):
    for group in ('short','wide'):
        fifth_check('stages.csv','time','usPerLine',digits=1,group=group,engine=e,node='197')
with (B/'fifth/final/long.csv').open(encoding='utf8') as f:
    final_run=next(row for row in csv.DictReader(f) if row['name']=='f5addr-c8-r0-x24')
assert final_run['success']==final_run['requests']=='2400'
assert final_run['checkedBoxes']==final_run['checkedLines']=='70872'
with (B/'fifth/final/memory.csv').open(encoding='utf8') as f:
    windows=list(csv.DictReader(f))
assert max(float(row['peakMiB']) for row in windows)==float(final_run['peakMiB'])
assert windows[-1]['lastMiB']==final_run['endMiB']
print('OK',len(images),'SVG',len(data),'data files. Throughput, CPU and memory medians match CSV.')

