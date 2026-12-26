from pathlib import Path
import base64
def create():
    def select(group,indices):
        for i in indices:
            line=Path(f'../base-jevembed-qwen3-0.6b-{group}-w4c8-r0.tsv').read_text(encoding='utf8').splitlines()[2+i]
            yield group+'\t'+line
    rows=["warm\thello\t"+base64.b64encode(b'hello').decode(),*select("query",[0,1,2,3,4,5,6,7]),*select("doc",[0,2,3])]
    Path('inputs.tsv').write_text('\n'.join(rows),encoding='utf8')
create()
