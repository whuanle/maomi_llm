"""Pinned independent tokenizer edge/fuzz vectors, no native runtime implementation imported."""
import json
from pathlib import Path
import random
from tokenizers import Tokenizer
from freeze_catalog import FAMILIES

random.seed(19092026)
fragments=['hello','WORLD','é','e\u0301','İ','Σςß','中文','日本語','한국어','العربية','हिन्दी','🙂','\U00020000','\t','\n','\r','\0','  ','\u00a0','\u200d','ＡＢＣ','½','①','<s>','</s>','<unk>','<pad>','<mask>','[CLS]','[MASK]','[UNK]','[PAD]','[SEP]',"isn't","we'll",'123.45','!!!','|||EMAIL_ADDRESS|||','[unused2]']
base=['',' ','  ','   hello  ','hello\n\tworld','<mask>  Hello','a <mask> b','hello <pad> world','[MASK]  hello', 'x'*65536, '🙂'*1000]
base += [''.join(random.choices(fragments,k=random.randint(1,20))) for _ in range(256)]
output=Path('artifacts/embedding-community-current-20261209/qualified-final/tokenizers')
output.mkdir(exist_ok=True,parents=True)
for _,family,mid,limit in FAMILIES:
    tokenizer=Tokenizer.from_file(str(Path('G:/models/maomi-bench')/mid/'tokenizer.json'))
    tokenizer.no_padding()
    rows=[]
    for text in base:
        tokenizer.no_truncation();full=tokenizer.encode(text).ids
        tokenizer.enable_truncation(max_length=limit);ids=tokenizer.encode(text).ids
        rows.append(dict(text=text,ids=ids,truncated=len(full)>limit))
    path=output/(mid+'.json')
    if path.exists():raise ValueError('Golden files are immutable')
    path.write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(mid,len(rows),flush=True)
