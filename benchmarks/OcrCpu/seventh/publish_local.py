"""Verify and copy only aggregate data and charts into the local documentation tree."""
from pathlib import Path
import csv, re, xml.etree.ElementTree as ET
from charts import OUT
doc=Path('../maomi-docs/docs/zh/maomi_runtime')
path=doc/'04-ocr.md'
if 'ocr-vm-' in path.read_text(encoding='utf-8-sig'):
    raise SystemExit('The OCR page now uses the VM measurements. Keep this report in the benchmark directory.')
header='### 第七轮，检测器提速和侧转文字复核'
previous='### 第六轮，中文街景和弯曲文字的整图速度'
s=path.read_text(encoding='utf-8-sig')
assert s.count(previous)==1
if header in s:
    assert s.count(header)==1 and s.index(header)<s.index(previous)
    s=s[:s.index(header)]+s[s.index(previous):]
article=(OUT.parent/'article.md').read_text(encoding='utf8').strip()
assert article.startswith(header)
assets={}
for file in sorted(OUT.glob('*')):
    if file.suffix not in ('.csv','.svg'): continue
    src='(results/'+file.name+')'
    assert src in article,src
    data=file.read_bytes()
    content=data.decode()
    assert not re.search(r'[A-Za-z]:[\\/](?:workspace|Users|models)|NaN|Infinity|\{\{',content,re.I)
    name='ocr-seven-'+file.name
    if file.suffix=='.svg':
        assert ET.fromstring(content).get('viewBox')
        link='images/'+name
        target=doc/link
    else:
        rows=list(csv.DictReader(content.splitlines()))
        assert rows and all(None not in r and None not in r.values() for r in rows)
        assert not set(rows[0])&{'text','label','output','expected','prediction','path'}
        link='https://docs.whuanle.cn/api/docs/zh/maomi_runtime/data/'+name
        target=doc/'data'/name
    article=article.replace(src,'('+link+')')
    assets[target]=data
assert '(results/' not in article
for target,data in assets.items():
    target.write_bytes(data)
    assert target.read_bytes()==data
path.write_text(s.replace(previous,article+'\n\n'+previous),encoding='utf8')
print('Validated',len(assets),'local assets')
