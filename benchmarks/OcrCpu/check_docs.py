"""Verify article assets, aggregate values, sample counts and safe public exports."""
from pathlib import Path
import csv,statistics as st,re,json,sys,xml.etree.ElementTree as ET
from run import B
root=Path(sys.argv[1] if len(sys.argv)>1 else '../maomi-docs/docs/zh/maomi_runtime')
md=(root/'04-ocr.md').read_text(encoding='utf-8-sig')
section=md.split('## OCR 模型实测')[1].split('### 另一组小样本实测')[0]
images=set(re.findall(r'\((images/ocr-cpu-[^)]*)\)',section))
data=set(re.findall(r'/(data/ocr-cpu-[^)]*)\)',section))
assert len(images)==12 and len(data)==9,(images,data)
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
print('OK',len(images),'SVG',len(data),'data files. Throughput, CPU and memory medians match CSV.')

