"""Copy only aggregate CSVs and SVGs to the local documentation checkout. No deployment."""
from pathlib import Path
from report import OUT
import csv,xml.etree.ElementTree as ET,re
root=Path('../maomi-docs/docs/zh/maomi_runtime')
path=root/'04-ocr.md'
if 'ocr-vm-' in path.read_text(encoding='utf-8-sig'):
    raise SystemExit('The OCR page now uses the VM measurements. Keep this report in the benchmark directory.')
charts=['speed','stages','density']
tables=['median','rounds','stages','density','width','detection','quality','verification','probabilities','tuning','extra','profile','http','http-repeated','http-median','routing']
article=(OUT.parent/'article.md').read_text(encoding='utf8').strip()
for name in charts:article=article.replace(f'(results/{name}.svg)',f'(images/ocr-six-{name}.svg)')
for name in tables:article=article.replace(f'(results/{name}.csv)',f'(https://docs.whuanle.cn/api/docs/zh/maomi_runtime/data/ocr-six-{name}.csv)')
assert '{{' not in article
header='### 第五轮，识别网络如何跳过全零通道'
section='### 第六轮，中文街景和弯曲文字的整图速度'
original=path.read_text(encoding='utf-8-sig')
assert original.count(header)==1
if section in original:
    assert original.count(section)==1 and original.index(section)<original.index(header)
    original=original[:original.index(section)]+original[original.index(header):]
files={}
for names,ext,folder in [(tables,'csv','data'),(charts,'svg','images')]:
    for name in names:
        data=(OUT/(name+'.'+ext)).read_bytes()
        txt=data.decode()
        assert not re.search(r'[A-Za-z]:[\\/](?:workspace|Users|models)|NaN|Infinity|\{\{',txt,re.I)
        if ext=='svg':
            tree=ET.fromstring(data)
            assert tree.get('viewBox')
        else:
            rows=list(csv.DictReader(txt.splitlines()))
            assert rows and not set(rows[0]).intersection({'text','label','path','prediction','output','expected'})
            assert all(None not in row and None not in row.values() for row in rows)
        dest=root/folder/f'ocr-six-{name}.{ext}'
        assert dest.name in article,dest
        files[dest]=data
for item in csv.DictReader((OUT/'median.csv').open()):
    if item['task'] in ('page','crop','rec','det'):
        assert int(item['rounds'])==3 and int(item['failed'])==0
        assert f"{float(item['rate']):.2f}" in (OUT/'speed.svg').read_text(encoding='utf8')
assert {p.name for p in files}==set(re.findall(r'ocr-six-[\w-]+\.(?:csv|svg)',article))
for p,data in files.items():
    p.write_bytes(data)
    assert p.read_bytes()==data
path.write_text(original.replace(header,article+'\n\n'+header),encoding='utf8')
print('Validated',len(files),'local assets')
